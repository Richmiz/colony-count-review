"""Unit tests for Phase 4 Stage 4B/4C controlled 6-arm ablation and exact block ZIP/ZINB math."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agar_phase4_ablation as p4

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class Phase4AblationTests(unittest.TestCase):
    def test_all_six_ablation_arms_have_expected_contrasts(self):
        self.assertEqual(len(p4.ABLATION_ARMS), 6)
        c1 = p4.get_arm_config("p4_fit1_v2obj_v3aug")
        c2 = p4.get_arm_config("p4_fit2_v3obj_v2aug")
        c3 = p4.get_arm_config("p4_fit3_v3_nobg")
        c4 = p4.get_arm_config("p4_fit4_v3_nofocal")
        c5 = p4.get_arm_config("p4_fit5_block_zip")
        c6 = p4.get_arm_config("p4_fit6_block_zinb")

        self.assertEqual((c1["head_type"], c1["aug_profile"]), ("v2_poisson", "v3"))
        self.assertEqual((c2["head_type"], c2["aug_profile"]), ("v3_zip", "v2"))
        self.assertEqual((c3["background_sparsity_weight"], c3["occupancy_loss_weight"]), (0.0, 10.0))
        self.assertEqual((c4["background_sparsity_weight"], c4["occupancy_loss_weight"]), (0.25, 0.0))
        self.assertEqual((c5["head_type"], c5["block_size"]), ("block_zip", 8))
        self.assertEqual((c6["head_type"], c6["block_size"]), ("block_zinb", 8))

    def test_zero_truncated_poisson_moments_match_exact_series(self):
        for lam in (0.05, 0.5, 2.0, 5.0):
            mu, var = p4.zero_truncated_poisson_moments(lam)
            # Exact truncated series sum over y = 1..60
            norm = 1.0 - math.exp(-lam)
            probs = [(math.exp(-lam) * (lam ** y) / math.factorial(y)) / norm for y in range(1, 61)]
            mu_ref = sum(y * pr for y, pr in enumerate(probs, start=1))
            var_ref = sum(((y - mu_ref) ** 2) * pr for y, pr in enumerate(probs, start=1))
            self.assertAlmostEqual(mu, mu_ref, places=6)
            self.assertAlmostEqual(var, var_ref, places=6)

    def test_overdispersion_gate_separates_poisson_from_overdispersed(self):
        rng = random.Random(2026)

        def sample_zt_poisson(lam):
            while True:
                # Knuth Poisson sampler
                L = math.exp(-lam)
                k, p = 0, 1.0
                while p > L:
                    k += 1
                    p *= rng.random()
                if k - 1 >= 1:
                    return k - 1

        # Case 1: True zero-truncated Poisson(lam=2.0) across 80 groups -> should NOT recommend Fit 6
        pois_recs = [
            {"group_id": f"g_{g}", "positive_blocks": [(sample_zt_poisson(2.0), 2.0) for _ in range(5)]}
            for g in range(80)
        ]
        res_pois = p4.assess_block_overdispersion(pois_recs, resamples=400, seed=1)
        self.assertFalse(res_pois["recommend_fit6_zinb"])

        # Case 2: Strongly overdispersed mixture (half y=1, half y=7 around lam=2.0) -> MUST recommend Fit 6
        od_recs = [
            {"group_id": f"g_{g}", "positive_blocks": [(1 if j % 2 == 0 else 7, 2.0) for j in range(6)]}
            for g in range(40)
        ]
        res_od = p4.assess_block_overdispersion(od_recs, resamples=400, seed=1)
        self.assertTrue(res_od["recommend_fit6_zinb"])
        self.assertGreater(res_od["ci95_low"], 0.0)
        self.assertEqual(res_od["groups_with_count_ge2"], 40)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_block_pooling_conserves_exact_counts(self):
        targets = torch.zeros((2, 128, 128))
        targets[0, 3, 5] = 1.0
        targets[0, 4, 6] = 2.0  # same 8x8 block (0, 0)
        targets[0, 127, 127] = 4.0  # block (15, 15)
        targets[1, 64, 64] = 3.0  # block (8, 8)
        pooled = p4.pool_targets_to_blocks(targets, block_size=8)
        self.assertEqual(tuple(pooled.shape), (2, 16, 16))
        self.assertEqual(pooled[0, 0, 0].item(), 3.0)
        self.assertEqual(pooled[0, 15, 15].item(), 4.0)
        self.assertEqual(pooled[1, 8, 8].item(), 3.0)
        self.assertEqual(pooled.sum((1, 2)).tolist(), [7.0, 3.0])

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_exact_block_zip_and_zinb_nll_identities_and_gradients(self):
        # 1. Exact formula check at y=0 and y=3
        occ_logits = torch.tensor([[[0.5, -1.0]]], requires_grad=True)  # p = sigmoid(0.5), sigmoid(-1.0)
        cond_rates = torch.tensor([[[2.0, 1.5]]], requires_grad=True)
        block_targets = torch.tensor([[[0.0, 3.0]]])
        valid = torch.tensor([True])
        counts = torch.tensor([3.0])

        loss_zip, _ = p4.exact_block_zip_loss(occ_logits, cond_rates, block_targets, valid, counts)
        p0 = 1.0 / (1.0 + math.exp(-0.5))
        p1 = 1.0 / (1.0 + math.exp(1.0))
        nll0 = -math.log((1.0 - p0) + p0 * math.exp(-2.0))
        nll1 = -math.log(p1 * (1.5 ** 3) * math.exp(-1.5) / math.factorial(3))
        self.assertAlmostEqual(loss_zip.item(), nll0 + nll1, places=5)

        loss_zip.backward()
        self.assertTrue(torch.isfinite(occ_logits.grad).all())
        self.assertTrue(torch.isfinite(cond_rates.grad).all())

        # 2. Asymptotic identity: ZINB(r -> inf) == ZIP
        occ2 = torch.tensor([[[-3.0, 1.2, 0.0, -20.0]]], requires_grad=True)
        lam2 = torch.tensor([[[0.5, 4.0, 12.0, 0.1]]], requires_grad=True)
        bt2 = torch.tensor([[[0.0, 5.0, 15.0, 0.0]]])
        v2 = torch.tensor([True])
        c2 = torch.tensor([20.0])

        l_zip, _ = p4.exact_block_zip_loss(occ2, lam2, bt2, v2, c2)
        l_zinb_inf, _ = p4.exact_block_zinb_loss(occ2, lam2, torch.tensor(1e5), bt2, v2, c2)
        self.assertAlmostEqual(l_zip.item(), l_zinb_inf.item(), places=2)

        # 3. Finite gradients for ZINB including count-only plate
        r_param = torch.tensor(2.5, requires_grad=True)
        occ3 = torch.randn(2, 4, 4, requires_grad=True)
        lam3 = torch.nn.functional.softplus(torch.randn(2, 4, 4)).detach().requires_grad_(True)
        bt3 = torch.zeros(2, 4, 4)
        bt3[0, 1, 2] = 4.0
        bt3[0, 2, 1] = 1.0
        l_zinb, info = p4.exact_block_zinb_loss(occ3, lam3, r_param, bt3, torch.tensor([True, False]), torch.tensor([5.0, 12.0]))
        self.assertTrue(math.isfinite(l_zinb.item()))
        self.assertAlmostEqual(info["dispersion_r"], 2.5, places=5)
        l_zinb.backward()
        self.assertTrue(torch.isfinite(r_param.grad).all())
        self.assertTrue(torch.isfinite(occ3.grad).all())
        self.assertTrue(torch.isfinite(lam3.grad).all())

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_zip_nll_is_strictly_proper_and_unbiased(self):
        # Expected ZIP NLL under true (p*=0.4, lam*=3.0) must be strictly lower at (p*, lam*)
        # than at biased (p*, 0.7*lam*) or (0.7*p*, lam*).
        p_star, lam_star = 0.4, 3.0
        ys = list(range(0, 25))
        probs = []
        for y in ys:
            if y == 0:
                probs.append((1.0 - p_star) + p_star * math.exp(-lam_star))
            else:
                probs.append(p_star * math.exp(-lam_star) * (lam_star ** y) / math.factorial(y))

        def expected_nll(p, lam):
            z = math.log(p / (1.0 - p))
            occ = torch.full((len(ys), 1, 1), z)
            cr = torch.full((len(ys), 1, 1), lam)
            bt = torch.tensor(ys, dtype=torch.float32).view(-1, 1, 1)
            # Compute per-y NLL weighted by true prob
            nlls = []
            for i in range(len(ys)):
                loss_i, _ = p4.exact_block_zip_loss(occ[i : i + 1], cr[i : i + 1], bt[i : i + 1], torch.tensor([True]), bt[i : i + 1].view(1))
                nlls.append(loss_i.item())
            return sum(pr * nl for pr, nl in zip(probs, nlls))

        e_true = expected_nll(p_star, lam_star)
        self.assertLess(e_true, expected_nll(p_star, 0.7 * lam_star))
        self.assertLess(e_true, expected_nll(p_star, 1.3 * lam_star))
        self.assertLess(e_true, expected_nll(0.7 * p_star, lam_star))
        self.assertLess(e_true, expected_nll(1.3 * p_star, lam_star))


if __name__ == "__main__":
    unittest.main()

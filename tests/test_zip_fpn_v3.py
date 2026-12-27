"""Unit tests for Phase 3 Zero-Inflated Poisson Spatial FPN (ZIP-FPN) loss, uncertainty, and aug."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agar_zip_fpn_v3 as v3

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import torchvision  # noqa: F401
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

try:
    import numpy as np
    from PIL import Image
    HAS_PIL_NP = True
except ImportError:
    HAS_PIL_NP = False


class ZipFpnV3Tests(unittest.TestCase):
    @unittest.skipUnless(HAS_PIL_NP, "Requires numpy and Pillow")
    def test_textured_canvas_produces_valid_rgb_image(self):
        rng = random.Random(2026)
        for _ in range(12):
            img = v3._make_textured_canvas(128, rng)
            self.assertEqual(img.size, (128, 128))
            self.assertEqual(img.mode, "RGB")

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_zip_map_uncertainty_distinguishes_confident_vs_ambiguous_occupancy(self):
        # Case 1: Confident colonies (pi=0.99 on 10 cells, pi=0.001 on background), lambda=1.0
        pi_conf = torch.full((32, 32), 0.001)
        pi_conf[5:15, 5] = 0.99
        lam_conf = torch.full((32, 32), 1.0)
        exp_conf = pi_conf * lam_conf
        u_conf = v3.zip_map_uncertainty(pi_conf, lam_conf, exp_conf)

        # Case 2: Ambiguous occupancy (pi=0.50 on 20 cells, same expected total ~10)
        pi_amb = torch.full((32, 32), 0.001)
        pi_amb[5:25, 5] = 0.50
        lam_amb = torch.full((32, 32), 1.0)
        exp_amb = pi_amb * lam_amb
        u_amb = v3.zip_map_uncertainty(pi_amb, lam_amb, exp_amb)

        self.assertGreater(u_amb["zip_cv"], u_conf["zip_cv"] * 2.0)
        self.assertGreater(u_amb["zip_occ_entropy"], u_conf["zip_occ_entropy"] * 2.0)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_zip_objective_is_finite_and_penalizes_background_leakage(self):
        targets = torch.zeros((2, 16, 16))
        targets[0, 8, 8] = 3.0  # point-supervised plate with 3 colonies at (8,8)
        # plate 1 is an empty plate (count = 0)
        counts = torch.tensor([3.0, 0.0])
        valid = torch.tensor([True, True])

        # Clean prediction: high occupancy at (8,8), near-zero on background
        logits_clean = torch.full((2, 16, 16), -6.0)
        logits_clean[0, 8, 8] = 5.0
        pi_clean = torch.sigmoid(logits_clean)
        lam_clean = torch.full((2, 16, 16), 3.0)
        loss_clean = v3.zip_objective(logits_clean, pi_clean, pi_clean * lam_clean, targets, valid, counts)

        # Leaky prediction: diffuse positive probability everywhere on background
        logits_leaky = torch.full((2, 16, 16), -1.0)
        logits_leaky[0, 8, 8] = 5.0
        pi_leaky = torch.sigmoid(logits_leaky)
        loss_leaky = v3.zip_objective(logits_leaky, pi_leaky, pi_leaky * lam_clean, targets, valid, counts)

        self.assertTrue(math.isfinite(loss_clean.item()))
        self.assertTrue(math.isfinite(loss_leaky.item()))
        self.assertLess(loss_clean.item(), loss_leaky.item())

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_zip_objective_has_finite_gradients_for_point_empty_and_count_only(self):
        occ_logits = torch.full((3, 16, 16), -4.5, requires_grad=True)
        rate_logits = torch.full((3, 16, 16), -1.0, requires_grad=True)
        pi = torch.sigmoid(occ_logits)
        lam = torch.nn.functional.softplus(rate_logits)
        exp = pi * lam

        targets = torch.zeros((3, 16, 16))
        targets[0, 5, 5] = 2.0
        targets[0, 10, 10] = 1.0
        # plate 0: point-supervised (3 colonies); plate 1: empty (0); plate 2: count-only (5)
        counts = torch.tensor([3.0, 0.0, 5.0])
        valid = torch.tensor([True, True, False])

        loss = v3.zip_objective(occ_logits, pi, exp, targets, valid, counts)
        self.assertTrue(math.isfinite(loss.item()))
        loss.backward()
        self.assertTrue(torch.isfinite(occ_logits.grad).all())
        self.assertTrue(torch.isfinite(rate_logits.grad).all())
        self.assertGreater(occ_logits.grad.abs().sum().item(), 0.0)
        self.assertGreater(rate_logits.grad.abs().sum().item(), 0.0)

    @unittest.skipUnless(HAS_TORCH and HAS_TORCHVISION, "Requires PyTorch and torchvision")
    def test_zip_fpn_model_forward_shapes_and_nonnegativity(self):
        model = v3.build_zip_fpn_model(pretrained=False)
        x = torch.randn(2, 3, 128, 128)
        occ_logits, pi, cond_rate, exp_rate = model.zip_components(x)
        self.assertEqual(tuple(occ_logits.shape), (2, 32, 32))
        self.assertEqual(tuple(exp_rate.shape), (2, 32, 32))
        self.assertTrue((pi > 0).all() and (pi < 1).all())
        self.assertTrue((cond_rate > 0).all())
        self.assertTrue((exp_rate >= 0).all())
        out = model(x)
        self.assertEqual(tuple(out.shape), (2,))


if __name__ == "__main__":
    unittest.main()

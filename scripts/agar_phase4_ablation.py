"""Phase 4 (Stage 4B/4C): Controlled 6-arm counter ablation and exact block ZIP/ZINB on frozen AGAR.

Controlled arms on ResNet-34 FPN (matched seed 20261227, 15 epochs, frozen AGAR splits):
  1. p4_fit1_v2obj_v3aug : V2 single-head Poisson+Spatial objective + V3 augmentation package
  2. p4_fit2_v3obj_v2aug : V3 dual-head ZIP+Focal+Bg objective + V2 augmentation package
  3. p4_fit3_v3_nobg     : V3 dual-head + V3 augmentation with background_sparsity_weight = 0.0
  4. p4_fit4_v3_nofocal  : V3 dual-head + V3 augmentation with occupancy_loss_weight = 0.0
  5. p4_fit5_block_zip   : Exact disjoint 8x8 block Zero-Inflated Poisson NLL + V3 augmentation
  6. p4_fit6_block_zinb  : Exact disjoint 8x8 block Zero-Inflated Negative Binomial NLL + V3 aug
                           (run conditionally if Fit 5 shows positive selection overdispersion)
"""

import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from agar_checkpoint import artifact, latest_verified, publish, runs_child, verify_receipt
from agar_fpn_v2 import (
    COCO_SHA,
    GRID,
    SIDE,
    STRIDE,
    _photometric_augment,
    build_fpn_model,
    map_points_letterbox,
    map_points_mosaic,
    map_points_zoom_out,
    normalize_batch,
    photometric_tta_tensors,
    rate_map_uncertainty,
    relative_spread,
    selection_summary_v2,
)
from agar_zip_fpn_v3 import (
    SEEDS_V3,
    _make_textured_canvas,
    build_zip_fpn_model,
    zip_map_uncertainty,
)
from phase4_risk import tolerance as error_tolerance
from stage_agar_development import (
    FROZEN_RECEIPT_SHA,
    ROLE_COUNTS,
    frozen_inputs,
    read_json,
    restricted_runs,
    save_json,
    sha_record,
    verify_remote,
)
from train_agar_baseline import CONFIG, STAGE_RECEIPT_SHA, write_predictions

BLOCK_SIZE = 8
BLOCK_GRID = GRID // BLOCK_SIZE  # 16 x 16 = 256 disjoint blocks

BASE_P4_CONFIG = {
    "study_phase": "phase4_counter_ablation",
    "backbone": "resnet34_fpn",
    "backbone_weights": "ResNet34_Weights.DEFAULT",
    "image_size": SIDE,
    "stride": STRIDE,
    "epochs": 15,
    "batch_size": 16,
    "learning_rate": 3e-4,
    "backbone_lr_scale": 0.25,
    "weight_decay": 1e-4,
    "mosaic_prob": 0.25,
    "role_selection_metric": "MAE of original single-view count on agar_model_selection",
    "annotations_sha256": COCO_SHA,
    "review_fraction": CONFIG["review_fraction"],
    "large_error": dict(CONFIG["large_error"]),
}

AUG_PROFILES = {
    "v2": {
        "aug_profile": "v2",
        "zoom_out_prob": 0.40,
        "zoom_out_min_scale": 0.60,
        "textured_bg_prob": 0.0,
        "photometric_aug": "color_jitter+grayscale+channel_perm+blur+vignette",
    },
    "v3": {
        "aug_profile": "v3",
        "zoom_out_prob": 0.50,
        "zoom_out_min_scale": 0.55,
        "textured_bg_prob": 0.65,
        "photometric_aug": "color_jitter+grayscale+channel_perm+blur+vignette+scanner_border",
    },
}

ABLATION_ARMS = {
    "p4_fit1_v2obj_v3aug": {
        "arm_index": 1,
        "head_type": "v2_poisson",
        "aug_profile": "v3",
        "objective": "V2_Poisson_Spatial",
        "occupancy_loss_weight": 0.0,
        "background_sparsity_weight": 0.0,
        "block_size": 1,
    },
    "p4_fit2_v3obj_v2aug": {
        "arm_index": 2,
        "head_type": "v3_zip",
        "aug_profile": "v2",
        "objective": "V3_ZIP_Focal_Bg",
        "occupancy_dilation_kernel": 3,
        "occupancy_focal_alpha": 0.75,
        "occupancy_focal_gamma": 2.0,
        "occupancy_loss_weight": 10.0,
        "background_sparsity_weight": 0.25,
        "block_size": 1,
    },
    "p4_fit3_v3_nobg": {
        "arm_index": 3,
        "head_type": "v3_zip",
        "aug_profile": "v3",
        "objective": "V3_ZIP_Focal_NoBg",
        "occupancy_dilation_kernel": 3,
        "occupancy_focal_alpha": 0.75,
        "occupancy_focal_gamma": 2.0,
        "occupancy_loss_weight": 10.0,
        "background_sparsity_weight": 0.0,
        "block_size": 1,
    },
    "p4_fit4_v3_nofocal": {
        "arm_index": 4,
        "head_type": "v3_zip",
        "aug_profile": "v3",
        "objective": "V3_ZIP_Bg_NoFocal",
        "occupancy_dilation_kernel": 3,
        "occupancy_focal_alpha": 0.75,
        "occupancy_focal_gamma": 2.0,
        "occupancy_loss_weight": 0.0,
        "background_sparsity_weight": 0.25,
        "block_size": 1,
    },
    "p4_fit5_block_zip": {
        "arm_index": 5,
        "head_type": "block_zip",
        "aug_profile": "v3",
        "objective": "Exact_Block_8x8_ZIP_NLL + CountOnly_Poisson",
        "occupancy_loss_weight": 0.0,
        "background_sparsity_weight": 0.0,
        "block_size": BLOCK_SIZE,
    },
    "p4_fit6_block_zinb": {
        "arm_index": 6,
        "head_type": "block_zinb",
        "aug_profile": "v3",
        "objective": "Exact_Block_8x8_ZINB_NLL + CountOnly_Poisson",
        "occupancy_loss_weight": 0.0,
        "background_sparsity_weight": 0.0,
        "block_size": BLOCK_SIZE,
        "init_dispersion_r": 5.0,
    },
}


GRID_PILOTS = {f"p4_grid_v1_{g}": g for g in (16, 32, 64, 128)}


def pilot_subset(records, n):
    """Fixed proportional sample within reference bands, no calibration data."""
    bands = defaultdict(list)
    for row in records:
        y = int(row["reference_count"])
        bands[0 if y == 0 else 1 if y <= 20 else 2 if y < 100 else 3].append(row)
    result = []
    seen = 0
    for band in sorted(bands):
        pool = bands[band]
        seen += len(pool)
        size = round(n * seen / len(records)) - len(result)
        result.extend(sorted(pool, key=lambda r: hashlib.sha256(
            ("grid-v1:" + r["filename"]).encode()).digest())[:size])
    if len(result) != n:
        raise ValueError("Insufficient pilot images")
    return sorted(result, key=lambda r: r["filename"])


FULL_GRID = "p4_grid128_full"


def get_arm_config(arm_name):
    if arm_name == FULL_GRID:
        cfg = get_arm_config("p4_grid_v1_128")
        cfg.pop("pilot_grid")
        return dict(cfg, arm_name=arm_name, full_grid=128, epochs=15,
                    study_phase="phase4_grid128_full_v1",
                    train_size=ROLE_COUNTS["agar_train"],
                    selection_size=ROLE_COUNTS["agar_model_selection"])
    if arm_name in GRID_PILOTS:
        g = GRID_PILOTS[arm_name]
        return dict(get_arm_config("p4_fit5_block_zip"), arm_name=arm_name,
                    pilot_grid=g, block_size=GRID//g, epochs=3,
                    objective="Exact_Block_ZIP_NLL + CountOnly_Poisson",
                    study_phase="exploratory_grid_pilot_v1",
                    train_size=512, selection_size=256,
                    initial_bias=-math.log((1+math.exp(2.5))*(g/16)**2-1))
    if arm_name not in ABLATION_ARMS:
        raise ValueError(f"Unknown Phase 4 ablation arm: {arm_name}")
    arm = ABLATION_ARMS[arm_name]
    aug = AUG_PROFILES[arm["aug_profile"]]
    return {**BASE_P4_CONFIG, **aug, **arm, "arm_name": arm_name}


def pool_targets_to_blocks(targets, block_size=BLOCK_SIZE):
    """Sum annotated centers inside disjoint block_size x block_size cells on the grid."""
    b, h, w = targets.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"Grid ({h}, {w}) is not divisible by block_size={block_size}.")
    return targets.view(b, h // block_size, block_size, w // block_size, block_size).sum(dim=(2, 4))


def build_block_zip_fpn_model(use_nb=False, block_size=BLOCK_SIZE, init_r=5.0, pretrained=True):
    """ResNet-34 FPN outputting exact disjoint block_size x block_size ZIP or ZINB parameters."""
    import torch
    from torch import nn
    import torchvision

    class BlockZeroInflatedFPN(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_nb = bool(use_nb)
            self.block_size = int(block_size)
            weights = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
            backbone = torchvision.models.resnet34(weights=weights)
            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4

            self.lat4 = nn.Conv2d(512, 128, 1)
            self.lat3 = nn.Conv2d(256, 128, 1)
            self.lat2 = nn.Conv2d(128, 128, 1)
            self.lat1 = nn.Conv2d(64, 128, 1)

            self.smooth = nn.Sequential(
                nn.Conv2d(128, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.block_pool = nn.AvgPool2d(kernel_size=self.block_size, stride=self.block_size)
            self.block_refine = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.occ_head = nn.Conv2d(32, 1, 1)
            nn.init.constant_(self.occ_head.bias, -2.5)
            self.rate_head = nn.Conv2d(32, 1, 1)
            nn.init.constant_(self.rate_head.bias, -0.5)

            if self.use_nb:
                # softplus(raw_r) + 1e-3 ~= init_r
                raw_init = math.log(math.expm1(max(1e-2, float(init_r) - 1e-3)))
                self.raw_r = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
            else:
                self.register_parameter("raw_r", None)

        def dispersion_r(self):
            if self.raw_r is None:
                return None
            return nn.functional.softplus(self.raw_r) + 1e-3

        def zip_components(self, x):
            """Return (occ_logits, pi, cond_rate, expected_rate) on the block grid [B, H/k, W/k]."""
            c1 = self.layer1(self.stem(x))
            c2 = self.layer2(c1)
            c3 = self.layer3(c2)
            c4 = self.layer4(c3)

            p4 = self.lat4(c4)
            p3 = self.lat3(c3) + nn.functional.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
            p2 = self.lat2(c2) + nn.functional.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
            p1 = self.lat1(c1) + nn.functional.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)

            bf = self.block_refine(self.block_pool(self.smooth(p1)))
            occ_logits = self.occ_head(bf).squeeze(1)
            pi = torch.sigmoid(occ_logits)
            cond_rate = nn.functional.softplus(self.rate_head(bf).squeeze(1))
            expected_rate = pi * cond_rate
            return occ_logits, pi, cond_rate, expected_rate

        def rates(self, x):
            return self.zip_components(x)[3]

        def forward(self, x):
            return self.rates(x).sum((1, 2)).log1p()

    return BlockZeroInflatedFPN()


def build_arm_model(arm_cfg, pretrained=True):
    ht = arm_cfg["head_type"]
    if ht == "v2_poisson":
        return build_fpn_model(pretrained=pretrained)
    if ht == "v3_zip":
        return build_zip_fpn_model(pretrained=pretrained)
    if ht == "block_zip":
        model = build_block_zip_fpn_model(use_nb=False, block_size=arm_cfg["block_size"], pretrained=pretrained)
        if "initial_bias" in arm_cfg:
            import torch
            torch.nn.init.constant_(model.occ_head.bias, arm_cfg["initial_bias"])
        return model
    if ht == "block_zinb":
        return build_block_zip_fpn_model(
            use_nb=True,
            block_size=arm_cfg["block_size"],
            init_r=arm_cfg.get("init_dispersion_r", 5.0),
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported head_type: {ht}")


def exact_block_zip_loss(occ_logits, cond_rates, block_targets, valid, counts):
    """Exact log-sum-exp Zero-Inflated Poisson NLL on disjoint blocks + count-only Poisson fallback."""
    import torch
    import torch.nn.functional as F

    lam = cond_rates.clamp_min(1e-6)
    log_1mp = -F.softplus(occ_logits)
    log_p = -F.softplus(-occ_logits)
    is_zero = block_targets <= 0.5

    log_prob_zero = torch.logaddexp(log_1mp, log_p - lam)
    log_prob_pos = log_p + block_targets * lam.log() - lam - torch.lgamma(block_targets + 1.0)
    block_nll = -torch.where(is_zero, log_prob_zero, log_prob_pos).sum((1, 2))

    mu_total = (torch.sigmoid(occ_logits) * lam).sum((1, 2))
    count_only_nll = mu_total - counts * mu_total.clamp_min(1e-12).log() + torch.lgamma(counts + 1.0)

    # Known spatial blocks for point-supervised plates AND verified empty plates (counts == 0)
    has_blocks = valid | (counts <= 0.5)
    loss_per_plate = torch.where(has_blocks, block_nll, count_only_nll)
    return loss_per_plate.mean(), {
        "block_nll": float(block_nll[has_blocks].mean().item()) if has_blocks.any() else 0.0,
        "count_only_nll": float(count_only_nll[~has_blocks].mean().item()) if (~has_blocks).any() else 0.0,
    }


def exact_block_zinb_loss(occ_logits, cond_rates, dispersion_r, block_targets, valid, counts):
    """Exact float64 log-sum-exp Zero-Inflated Negative Binomial NLL (Var = lam + lam^2/r)."""
    import torch
    import torch.nn.functional as F

    # Use float64 internally to avoid lgamma(y + r) - lgamma(r) cancellation at large r.
    z = occ_logits.double()
    lam = cond_rates.double().clamp_min(1e-6)
    y = block_targets.double()
    c = counts.double()
    r = dispersion_r.double().clamp_min(1e-3)

    log_1mp = -F.softplus(z)
    log_p = -F.softplus(-z)
    is_zero = y <= 0.5

    log_r_over = -torch.log1p(lam / r)
    log_lam_over = torch.log(lam) - torch.log(r + lam)

    log_nb_zero = r * log_r_over
    log_nb_pos = (
        torch.lgamma(y + r)
        - torch.lgamma(r)
        - torch.lgamma(y + 1.0)
        + r * log_r_over
        + y * log_lam_over
    )
    log_prob_zero = torch.logaddexp(log_1mp, log_p + log_nb_zero)
    log_prob_pos = log_p + log_nb_pos
    block_nll = -torch.where(is_zero, log_prob_zero, log_prob_pos).sum((1, 2))

    mu_total = (torch.sigmoid(z) * lam).sum((1, 2))
    count_only_nll = mu_total - c * mu_total.clamp_min(1e-12).log() + torch.lgamma(c + 1.0)

    has_blocks = valid | (c <= 0.5)
    loss_per_plate = torch.where(has_blocks, block_nll, count_only_nll)
    return loss_per_plate.mean().to(occ_logits.dtype), {
        "block_nll": float(block_nll[has_blocks].mean().item()) if has_blocks.any() else 0.0,
        "count_only_nll": float(count_only_nll[~has_blocks].mean().item()) if (~has_blocks).any() else 0.0,
        "dispersion_r": float(r.detach().item()),
    }


def compute_arm_loss(model, arm_cfg, images, targets, valid, counts, device):
    """Compute loss and decomposed diagnostic metrics for any of the 6 controlled arms."""
    import torch
    import torch.nn.functional as F

    x = normalize_batch(images, device)
    targets_d = targets.to(device=device, non_blocking=True)
    valid_d = valid.to(device=device, non_blocking=True)
    counts_d = counts.float().to(device=device, non_blocking=True)
    ht = arm_cfg["head_type"]

    if ht == "v2_poisson":
        rates = model.rates(x)
        total = rates.sum((1, 2))
        log_total = total.clamp_min(1e-12).log()
        count_loss = total - counts_d * log_total
        spatial = counts_d * log_total - (targets_d * rates.clamp_min(1e-12).log()).sum((1, 2))
        spatial_masked = torch.where(valid_d, spatial, torch.zeros_like(spatial))
        loss = (count_loss + spatial_masked).mean()
        return loss, {
            "count_loss": float(count_loss.mean().item()),
            "spatial_loss": float(spatial_masked.mean().item()),
            "gate_loss": 0.0,
            "bg_loss": 0.0,
        }

    if ht == "v3_zip":
        occ_logits, pi, _, exp_rates = model.zip_components(x)
        total = exp_rates.sum((1, 2))
        log_total = total.clamp_min(1e-12).log()
        count_loss = total - counts_d * log_total
        spatial = counts_d * log_total - (targets_d * exp_rates.clamp_min(1e-12).log()).sum((1, 2))
        spatial_masked = torch.where(valid_d, spatial, torch.zeros_like(spatial))

        mask_known = valid_d | (counts_d <= 0.5)
        k_dil = int(arm_cfg["occupancy_dilation_kernel"])
        occ_mask = (F.max_pool2d(targets_d.unsqueeze(1), kernel_size=k_dil, stride=1, padding=k_dil // 2).squeeze(1) > 0).float()

        bce = F.binary_cross_entropy_with_logits(occ_logits, occ_mask, reduction="none")
        pt = torch.where(occ_mask > 0.5, pi, 1.0 - pi).clamp(1e-6, 1.0)
        alpha_t = torch.where(occ_mask > 0.5, float(arm_cfg["occupancy_focal_alpha"]), 1.0 - float(arm_cfg["occupancy_focal_alpha"]))
        focal = (alpha_t * ((1.0 - pt) ** float(arm_cfg["occupancy_focal_gamma"])) * bce).mean((1, 2))
        bg_mass = ((1.0 - occ_mask) * exp_rates).sum((1, 2))

        w_occ = float(arm_cfg["occupancy_loss_weight"])
        w_bg = float(arm_cfg["background_sparsity_weight"])
        gate_term = torch.where(mask_known, w_occ * focal, torch.zeros_like(focal))
        bg_term = torch.where(mask_known, w_bg * bg_mass, torch.zeros_like(bg_mass))
        loss = (count_loss + spatial_masked + gate_term + bg_term).mean()
        return loss, {
            "count_loss": float(count_loss.mean().item()),
            "spatial_loss": float(spatial_masked.mean().item()),
            "gate_loss": float(gate_term.mean().item()),
            "bg_loss": float(bg_term.mean().item()),
        }

    if ht in ("block_zip", "block_zinb"):
        occ_logits, _, cond_rates, _ = model.zip_components(x)
        block_targets = pool_targets_to_blocks(targets_d, block_size=arm_cfg["block_size"])
        if ht == "block_zip":
            loss, info = exact_block_zip_loss(occ_logits, cond_rates, block_targets, valid_d, counts_d)
        else:
            loss, info = exact_block_zinb_loss(
                occ_logits, cond_rates, model.dispersion_r(), block_targets, valid_d, counts_d
            )
        return loss, {
            "count_loss": info["count_only_nll"],
            "spatial_loss": info["block_nll"],
            "gate_loss": 0.0,
            "bg_loss": 0.0,
            **({"dispersion_r": info["dispersion_r"]} if "dispersion_r" in info else {}),
        }

    raise ValueError(f"Unsupported head_type: {ht}")


def _grad_l2_norm(params):
    import torch
    # One device-to-host synchronization per group instead of per parameter.
    terms = [p.grad.detach().square().sum() for p in params if p.grad is not None]
    return math.sqrt(torch.stack(terms).double().sum().item()) if terms else 0.0


def zero_truncated_poisson_moments(lam):
    """Exact conditional mean and variance of Poisson(lam) | Y >= 1."""
    lam = max(1e-6, float(lam))
    if lam < 1e-4:
        return 1.0 + 0.5 * lam, 0.5 * lam
    denom = -math.expm1(-lam)  # 1 - exp(-lam)
    mu_pos = lam / denom
    var_pos = mu_pos * (1.0 + lam - mu_pos)
    return mu_pos, max(0.0, var_pos)


def assess_block_overdispersion(plate_block_records, *, resamples=2000, seed=20261227):
    """Fit 5 gating test: group-resampled 95% CI for positive-block excess variance.

    Each record is dict(group_id=..., positive_blocks=[(y_obs, lam_pred), ...]).
    Computes mean((y_obs - mu_+(lam))^2 - var_+(lam)) across positive blocks.
    Recommends Fit 6 (ZINB) only if lower 95% CI > 0 and >= 10 independent groups have blocks with y >= 2.
    """
    by_group = defaultdict(list)
    groups_ge2 = set()
    all_excess = []
    for rec in plate_block_records:
        gid = rec["group_id"]
        for y_obs, lam in rec["positive_blocks"]:
            if y_obs < 1:
                continue
            if y_obs >= 2:
                groups_ge2.add(gid)
            mu_p, var_p = zero_truncated_poisson_moments(lam)
            d = (y_obs - mu_p) ** 2 - var_p
            by_group[gid].append(d)
            all_excess.append(d)

    if not all_excess:
        return {
            "positive_blocks": 0,
            "groups_with_positive_blocks": 0,
            "groups_with_count_ge2": 0,
            "mean_excess_variance": None,
            "ci95_low": None,
            "ci95_high": None,
            "recommend_fit6_zinb": False,
        }

    group_keys = sorted(by_group)
    group_sums = [(sum(by_group[g]), len(by_group[g])) for g in group_keys]
    k = len(group_sums)
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        tot_d = 0.0
        tot_n = 0
        for _ in range(k):
            s_d, s_n = group_sums[rng.randrange(k)]
            tot_d += s_d
            tot_n += s_n
        if tot_n > 0:
            boot.append(tot_d / tot_n)
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))]
    hi = boot[int(0.975 * (len(boot) - 1))]
    point = sum(all_excess) / len(all_excess)
    return {
        "positive_blocks": len(all_excess),
        "groups_with_positive_blocks": k,
        "groups_with_count_ge2": len(groups_ge2),
        "mean_excess_variance": point,
        "ci95_low": lo,
        "ci95_high": hi,
        "recommend_fit6_zinb": bool(lo > 0.0 and len(groups_ge2) >= 10),
    }


def _index_selection_points(sel_records):
    """Read-only AGAR COCO center lookup for agar_model_selection (Fit 5 overdispersion check only)."""
    from audit_dataset_metadata import AGAR_BASE, annotation_counts, download

    raw, _ = download(AGAR_BASE + "coco_annotations.json")
    if hashlib.sha256(raw).hexdigest() != COCO_SHA:
        raise ValueError("Pinned AGAR annotations changed.")
    coco = json.loads(raw)
    microbes = {c["id"] for c in coco["categories"] if c["supercategory"] == "microbes"}
    images, counts, _ = annotation_counts(coco, lambda c: c["id"] in microbes)
    points = {}
    for row in sel_records:
        name = row["filename"]
        key = int(name.removesuffix(".jpg"))
        image = images[key]
        if image["file_name"] != name or counts[key] != int(row["reference_count"]):
            raise ValueError(f"Selection annotation mismatch: {name}")
        points[name] = ((image["width"], image["height"]), [])
    invalid = set()
    for box in coco["annotations"]:
        name = images[box["image_id"]]["file_name"]
        if name not in points or box["category_id"] not in microbes:
            continue
        (width, height), centers = points[name]
        x, y, w, h = box["bbox"]
        cx, cy = x + w / 2, y + h / 2
        if w <= 0 or h <= 0 or not (0 <= cx < width and 0 <= cy < height) or box.get("ignore") or box.get("iscrowd"):
            invalid.add(name)
        else:
            centers.append((cx, cy))
    for name in invalid:
        points[name] = (points[name][0], None)
    return points


def build_datasets_p4(inputs, stage, arm_cfg, base_seed):
    """Build frozen AGAR train and selection datasets with exact v2 or v3 augmentation profile."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from torch.utils.data import Dataset

    selected, _, plan = frozen_inputs(inputs)
    receipt_path = stage / "complete.json"
    if sha_record(receipt_path)["sha256"] != STAGE_RECEIPT_SHA:
        raise ValueError("The verified AGAR staging receipt is missing or differs from the frozen input.")
    receipt = read_json(receipt_path)
    if (
        receipt["status"] != "staged_verified"
        or receipt["manifest"] != plan["manifest"]
        or receipt["staged_images"] != len(selected)
        or len(receipt["shard_receipts"]) != 71
    ):
        raise ValueError("The staged inventory and frozen manifest disagree.")

    with (inputs / "split-manifest.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    train_records = sorted((r for r in rows if r["role"] == "agar_train"), key=lambda r: r["filename"])
    sel_records = sorted((r for r in rows if r["role"] == "agar_model_selection"), key=lambda r: r["filename"])
    if len(train_records) != ROLE_COUNTS["agar_train"] or len(sel_records) != ROLE_COUNTS["agar_model_selection"]:
        raise ValueError("Unexpected AGAR split sizes.")

    from agar_location import training_points

    pilot = "pilot_grid" in arm_cfg
    if pilot:
        train_records = pilot_subset(train_records, arm_cfg["train_size"])
        sel_records = pilot_subset(sel_records, arm_cfg["selection_size"])
    points = training_points(train_records)
    valid_train_indices = [i for i, r in enumerate(train_records) if points[r["filename"]][1] is not None]
    count_only = sorted(r["filename"] for r in train_records if points[r["filename"]][1] is None)

    cache_dir = Path("/tmp/agar-development-v1-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    prepared = {}

    def read_letterboxed(row, verify_hash=True, supplied=None):
        if arm_cfg.get("full_grid") and row["filename"] in prepared:
            path, xy, digest = prepared[row["filename"]]
            pixels = path.read_bytes()
            if hashlib.sha256(pixels).digest() != digest:
                raise OSError("Resized cache checksum mismatch")
            return Image.frombytes("RGB", (SIDE, SIDE), pixels), None if xy is None else list(xy)
        if row["filename"] in prepared:
            im, xy = prepared[row["filename"]]
            return im.copy(), None if xy is None else list(xy)
        name = row["filename"]
        cached = cache_dir / f"agar-{name}"
        if supplied is not None:
            raw = supplied
            if hashlib.sha256(raw).hexdigest() != selected[name]:
                raise OSError(f"Frozen image mismatch: {name}")
        elif cached.is_file():
            raw = cached.read_bytes()
            if verify_hash and hashlib.sha256(raw).hexdigest() != selected[name]:
                cached.unlink(missing_ok=True)
                raw = None
        else:
            raw = None
        if raw is None:
            raw = (stage / "images" / f"agar-{name}").read_bytes()
            if hashlib.sha256(raw).hexdigest() != selected[name]:
                raise ValueError(f"Staged image failed checksum verification: {name}")
            tmp_file = cache_dir / f".agar-{name}-{uuid4().hex}"
            try:
                tmp_file.write_bytes(raw)
                tmp_file.replace(cached)
            except OSError:
                tmp_file.unlink(missing_ok=True)
        with Image.open(io.BytesIO(raw)) as original:
            if name in points:
                expected_size, centers = points[name]
                if original.size != expected_size or original.getexif().get(274, 1) != 1:
                    raise ValueError(f"EXIF or dimension mismatch for {name}")
                mapped = (
                    map_points_letterbox(centers, expected_size[0], expected_size[1], SIDE)
                    if centers is not None
                    else None
                )
            else:
                mapped = None
            image = ImageOps.exif_transpose(original).convert("RGB")
            image = ImageOps.pad(image, (SIDE, SIDE), Image.Resampling.BILINEAR, color=(128, 128, 128))
        return image, mapped

    mosaic_prob = float(arm_cfg["mosaic_prob"])
    zoom_prob = float(arm_cfg["zoom_out_prob"])
    zoom_min = float(arm_cfg["zoom_out_min_scale"])
    tex_prob = float(arm_cfg["textured_bg_prob"])

    class TrainPlatesP4(Dataset):
        def __init__(self, records, seed_val):
            self.records = records
            self.base_seed = seed_val
            self.epoch = 1
            self.verify_epoch = 1
            self.count_only = count_only

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            rng = random.Random(self.base_seed * 100003 + self.epoch * 10007 + index)
            row = self.records[index]
            img, centers = read_letterboxed(row, verify_hash=(self.epoch == self.verify_epoch))
            count = float(row["reference_count"])

            if centers is not None and rng.random() < mosaic_prob:
                others = [self.records[rng.choice(valid_train_indices)] for _ in range(3)]
                tiles = [img]
                quad_pts = [centers]
                total_c = count
                for other_row in others:
                    o_img, o_pts = read_letterboxed(other_row, verify_hash=False)
                    tiles.append(o_img)
                    quad_pts.append(o_pts)
                    total_c += float(other_row["reference_count"])
                half = SIDE // 2
                canvas = Image.new("RGB", (SIDE, SIDE), (128, 128, 128))
                for (ox, oy), tile in zip(((0, 0), (half, 0), (0, half), (half, half)), tiles):
                    canvas.paste(tile.resize((half, half), Image.Resampling.BILINEAR), (ox, oy))
                img = canvas
                centers = map_points_mosaic(quad_pts, SIDE)
                count = total_c
            elif centers is not None and rng.random() < zoom_prob:
                scale = rng.uniform(zoom_min, 0.96 if tex_prob > 0 else 0.98)
                new_side = max(32, round(SIDE * scale))
                actual_scale = new_side / SIDE
                ox = rng.randint(0, SIDE - new_side)
                oy = rng.randint(0, SIDE - new_side)
                if tex_prob > 0 and rng.random() < tex_prob:
                    canvas = _make_textured_canvas(SIDE, rng)
                else:
                    lo, hi = (40, 220) if tex_prob > 0 else (60, 200)
                    bg = (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))
                    canvas = Image.new("RGB", (SIDE, SIDE), bg)
                canvas.paste(img.resize((new_side, new_side), Image.Resampling.BILINEAR), (ox, oy))
                img = canvas
                centers = map_points_zoom_out(centers, actual_scale, ox, oy)

            img = _photometric_augment(img, rng)
            target = torch.zeros((GRID, GRID), dtype=torch.float32)
            valid = centers is not None
            if valid:
                for x, y in centers:
                    col = min(GRID - 1, max(0, int(x / STRIDE)))
                    row_i = min(GRID - 1, max(0, int(y / STRIDE)))
                    target[row_i, col] += 1.0

            arr = np.asarray(img).copy()
            tensor = torch.from_numpy(arr).permute(2, 0, 1)

            if rng.random() < 0.5:
                tensor = tensor.flip((-1,))
                target = target.flip((-1,))
            if rng.random() < 0.5:
                tensor = tensor.flip((-2,))
                target = target.flip((-2,))
            rot = rng.randint(0, 3)
            if rot:
                tensor = torch.rot90(tensor, k=rot, dims=(1, 2)).contiguous()
                target = torch.rot90(target, k=rot, dims=(0, 1)).contiguous()
            return tensor, count, row["filename"], target, valid

    class EvalPlatesP4(Dataset):
        def __init__(self, records):
            self.records = records

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            row = self.records[index]
            img, _ = read_letterboxed(row, verify_hash=True)
            arr = np.asarray(img).copy()
            return torch.from_numpy(arr).permute(2, 0, 1), float(row["reference_count"]), row["filename"]

    def prepare():
        start = time.perf_counter()
        for j, row in enumerate(train_records + sel_records, 1):
            prepared[row["filename"]] = read_letterboxed(row, verify_hash=True)
            if j % 128 == 0:
                print(f"Grid pilot cache {j}/768 ({time.perf_counter()-start:.1f}s)", flush=True)
        return time.perf_counter()-start

    def store_resized(row, raw):
        image, xy = read_letterboxed(row, supplied=raw)
        pixels = image.tobytes()
        path = stage / ("rgb-" + row["filename"])
        path.write_bytes(pixels)
        prepared[row["filename"]] = (path, xy, hashlib.sha256(pixels).digest())

    train = TrainPlatesP4(train_records, base_seed)
    if arm_cfg.get("full_grid"):
        train.store_resized = store_resized
    if pilot:
        train.prepare = prepare
    return train, EvalPlatesP4(sel_records)


def evaluate_selection_p4(model, arm_cfg, batches, device, *, collect_block_lams=False):
    """Evaluate single-view count, tolerance-adjusted uncertainty, and 6-view photometric TTA."""
    import torch

    model.eval()
    rows = []
    block_lams = {}
    has_zip = arm_cfg["head_type"] in ("v3_zip", "block_zip", "block_zinb")
    with torch.inference_mode():
        for images, truth, names in batches:
            views = photometric_tta_tensors(images, device)
            if has_zip:
                _, pi0, lam0, exp0 = model.zip_components(views[0])
                pi0_cpu = pi0.detach().cpu()
                lam0_cpu = lam0.detach().cpu()
                exp0_cpu = exp0.detach().cpu()
            else:
                exp0 = model.rates(views[0])
                exp0_cpu = exp0.detach().cpu()
                pi0_cpu = lam0_cpu = None

            orig_counts = exp0.sum((1, 2)).clamp(min=0)
            other_counts = [model.rates(v).sum((1, 2)).clamp(min=0) for v in views[1:]]
            stacked = torch.stack([orig_counts, *other_counts])
            if not torch.isfinite(stacked).all():
                raise ValueError("Nonfinite prediction during Phase 4 ablation evaluation.")

            orig_list = orig_counts.cpu().tolist()
            stacked_cpu = stacked.cpu().tolist()
            for i, (name, target, orig) in enumerate(zip(names, truth.tolist(), orig_list)):
                vals = [stacked_cpu[v][i] for v in range(len(views))]
                tta_mean, tta_std, tta_cv = relative_spread(vals, orig)
                if has_zip:
                    u = zip_map_uncertainty(pi0_cpu[i], lam0_cpu[i], exp0_cpu[i])
                    raw_occ_u = u["zip_occ_entropy"] * (max(0.0, orig) + 1.0)
                    tol_ent = raw_occ_u / error_tolerance(max(0.0, orig))
                    zip_cv = u["zip_cv"]
                    zip_occ_ent = u["zip_occ_entropy"]
                    sp_ent = u["spatial_entropy"]
                    diffuse = u["diffuse_fraction"]
                    if collect_block_lams:
                        block_lams[name] = lam0_cpu[i].tolist()
                else:
                    sp_ent, diffuse = rate_map_uncertainty(exp0_cpu[i])
                    zip_cv = zip_occ_ent = tol_ent = 0.0
                rows.append(
                    {
                        "filename": name,
                        "reference_count": int(target),
                        "predicted_count": orig,
                        "tta_mean": tta_mean,
                        "tta_std": tta_std,
                        "tta_cv": tta_cv,
                        "zip_cv": zip_cv,
                        "zip_occ_entropy": zip_occ_ent,
                        "tolerance_entropy": tol_ent,
                        "spatial_entropy": sp_ent,
                        "diffuse_fraction": diffuse,
                    }
                )
    return (rows, block_lams) if collect_block_lams else rows


def train_epoch_p4(model, arm_cfg, optimizer, batches, device):
    import torch

    model.train()
    backbone_params = [p for n, p in model.named_parameters() if n.startswith(("stem.", "layer"))]
    occ_params = [p for n, p in model.named_parameters() if "occ_head" in n]
    rate_params = [p for n, p in model.named_parameters() if "rate_head" in n or n.startswith("head.")]

    total = 0.0
    comp_sums = defaultdict(float)
    grad_sums = defaultdict(float)
    n_steps = 0

    for images, counts, _, targets, valid in batches:
        optimizer.zero_grad(set_to_none=True)
        loss, comps = compute_arm_loss(model, arm_cfg, images, targets, valid, counts, device)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Nonfinite Phase 4 training loss in {arm_cfg['arm_name']}.")
        loss.backward()
        grad_sums["backbone_grad_norm"] += _grad_l2_norm(backbone_params)
        grad_sums["occ_grad_norm"] += _grad_l2_norm(occ_params)
        grad_sums["rate_grad_norm"] += _grad_l2_norm(rate_params)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        bs = len(counts)
        total += loss.item() * bs
        for k, v in comps.items():
            comp_sums[k] += float(v) * bs
        n_steps += 1

    n_samples = len(batches.dataset)
    diag = {k: v / n_samples for k, v in comp_sums.items()}
    for k, v in grad_sums.items():
        diag[k] = v / max(1, n_steps)
    return total / n_samples, diag


def shared_grid_runs(api):
    """Check a private project URL directly under the current Colab credentials."""
    import re
    project_digest = "a66e493de7961fdcd761f78700f27e0a8292b536d6e7b02909c322cce9da281d"
    user = api.about().get(fields="user(emailAddress)").execute().get("user", {})
    email = user.get("emailAddress", "")
    local, _, domain = email.partition("@")
    hint = f"{local[:2]}***{local[-2:]}@{domain}" if domain else "unavailable"
    print(f"Authorized Drive account: {hint}", flush=True)
    value = os.environ.get("COLONY_PROJECT_FOLDER", "").strip()
    match = re.fullmatch(r"(?:https://drive[.]google[.]com/(?:drive/(?:u/\d+/)?)?folders/)?([a-zA-Z0-9_-]+)/?(?:[?#].*)?", value)
    if not match or hashlib.sha256(match[1].encode()).hexdigest() != project_digest:
        raise ValueError("Paste the original colony-count-review folder URL or ID from the run instructions.")
    project = match[1]
    try:
        folder = api.files().get(fileId=project, fields="id,mimeType,trashed",
                                 supportsAllDrives=True).execute()
    except Exception as exc:
        status = getattr(getattr(exc, "resp", None), "status", None)
        if status in (403, 404):
            raise PermissionError(
                f"Direct Drive access failed ({status}) for {hint}. Check that the original project "
                "opens in this account and that Colab was granted Drive access. No training started."
            ) from None
        raise
    if folder.get("trashed") or folder.get("mimeType") != "application/vnd.google-apps.folder":
        raise ValueError("The pinned project is not an active Drive folder.")
    print("Direct project access verified.", flush=True)

    def child(parent, name):
        item = runs_child(api, parent, name)
        if not item:
            raise FileNotFoundError(f"Project found, but the authorized account cannot see {name}.")
        return item

    split = child(project, "frozen-split-v1")
    receipt = child(split["id"], "split-receipt.json")
    data = api.files().get_media(fileId=receipt["id"]).execute()
    if hashlib.sha256(data).hexdigest() != FROZEN_RECEIPT_SHA:
        raise ValueError("Project split receipt checksum mismatch. No training started.")
    runs = child(project, "colab-runs")
    for folder in (project, split["id"], runs["id"]):
        access = api.permissions().list(fileId=folder, fields="nextPageToken,permissions(type,view)").execute()
        if access.get("nextPageToken") or any(
                p["type"] in ("anyone", "domain") and p.get("view") != "metadata"
                for p in access["permissions"]):
            raise PermissionError("Project, split and run folders must have restricted access.")
    if not runs.get("capabilities", {}).get("canAddChildren"):
        raise PermissionError("Project found. The authorized account needs write access to colab-runs.")
    print("Shared project, frozen receipt and checkpoint folder access verified.", flush=True)
    return runs["id"]


def resolve_mount(my_drive, api, runs_id):
    """Find a mounted, verified project even under renamed or nested shortcuts."""

    def info(fid):
        return api.files().get(fileId=fid, fields="id,name,parents").execute()

    project, = info(runs_id)["parents"]
    drive_root = info("root")["id"]

    def mounted(item):
        parts = []
        seen = set()
        while item["id"] != drive_root:
            name = item["name"]
            if (item["id"] in seen or name in ("", ".", "..") or "/" in name
                    or len(item.get("parents", [])) != 1):
                return None
            seen.add(item["id"])
            parts.append(name)
            parent = item["parents"][0]
            item = info(parent) if parent != drive_root else {"id":drive_root}
        return my_drive.joinpath(*reversed(parts))

    candidates = [mounted(info(project))]
    token = None
    while True:
        page = api.files().list(
            q="trashed = false and mimeType = 'application/vnd.google-apps.shortcut'",
            fields="nextPageToken,files(id,name,parents,shortcutDetails(targetId))",
            pageToken=token, pageSize=1000).execute()
        for item in page.get("files", []):
            if item.get("shortcutDetails", {}).get("targetId") == project:
                candidates.append(mounted(item))
        token = page.get("nextPageToken")
        if not token:
            break
    candidates.extend([my_drive / "colony-count-review", my_drive / "Research/colony-count-review",
                       my_drive.parent / ".shortcut-targets-by-id" / project])
    candidates = list(dict.fromkeys(path for path in candidates if path is not None))
    mismatch = False
    for attempt in range(4):
        for path in candidates:
            receipt = path / "frozen-split-v1/split-receipt.json"
            try:
                if receipt.is_file():
                    if sha_record(receipt)["sha256"] == FROZEN_RECEIPT_SHA:
                        if (path / "colab-runs").is_dir():
                            print("Verified frozen split and mounted colab-runs.", flush=True)
                            return path
                    else:
                        mismatch = True
            except OSError:
                continue
        if attempt < 3:
            time.sleep(3)
    if mismatch:
        raise ValueError("Mounted split receipt differs from the frozen checksum. No training started.")
    raise FileNotFoundError(
        "Drive API sees the project but the Colab mount cannot read its frozen split and colab-runs. "
        "Use the same Google account for both prompts. If shared, add a My Drive shortcut to "
        f"https://drive.google.com/drive/folders/{project} and rerun.")


def api_upload(api, parent, path):
    from googleapiclient.http import MediaFileUpload
    expected = sha_record(path)
    remote = api.files().create(
        body={"name": path.name, "parents": [parent]},
        media_body=MediaFileUpload(str(path), mimetype="application/octet-stream",
                                   chunksize=16*1024**2, resumable=True),
        fields="id,size,sha256Checksum").execute()
    if (int(remote.get("size", -1)) != expected["bytes"]
            or remote.get("sha256Checksum") != expected["sha256"]):
        raise OSError(f"Drive upload verification failed for {path.name}")
    return dict(expected, drive_id=remote["id"])


def api_publish(api, parent, run, label, identity, writers, completed_epochs):
    from agar_checkpoint import remote_hash_matches
    attempt = uuid4().hex
    artifacts = {}
    for suffix, writer in writers.items():
        path = run / f"{label}-{attempt}-{suffix}"
        writer(path)
        artifacts[path.name] = api_upload(api, parent, path)
        remote_hash_matches(api, parent, path, artifacts[path.name])
    receipt = run / f"{label}-{attempt}-receipt.json"
    save_json(receipt, dict(identity=identity, completed_epochs=completed_epochs, artifacts=artifacts))
    api_upload(api, parent, receipt)
    verify_remote(api, parent, receipt)
    return verify_receipt(api, parent, run, receipt, identity)


def api_fetch(api, item, path):
    if not item or not item.get("sha256Checksum"):
        raise FileNotFoundError(f"Missing verified Drive file: {path.name}")
    if path.is_file() and sha_record(path)["sha256"] == item["sha256Checksum"]:
        return
    data = api.files().get_media(fileId=item["id"]).execute()
    if hashlib.sha256(data).hexdigest() != item["sha256Checksum"]:
        raise OSError(f"Drive download verification failed for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def prepare_full_grid(api, images, records, store_resized):
    """Stream only verified train/selection images into a lossless local RGB cache."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from stage_agar_development import drive_files
    start = time.perf_counter()
    print(f"Indexing {len(records)} training and selection images on Drive...", flush=True)
    index = {}
    for item in drive_files(api, f"'{images}' in parents"):
        if item["name"] in index:
            raise OSError("Duplicate staged image name")
        index[item["name"]] = item
    for row in records:
        item = index.get("agar-" + row["filename"])
        if not item or item.get("sha256Checksum") != row["sha256"]:
            raise OSError(f"Staged image absent or changed: {row['filename']}")
    clients = threading.local()

    def prepare_one(row):
        name = "agar-" + row["filename"]
        existing = Path("/tmp/agar-development-v1-cache") / name
        if existing.is_file() and sha_record(existing)["sha256"] == row["sha256"]:
            raw = existing.read_bytes()
        else:
            if not hasattr(clients, "drive"):
                import google.auth
                from googleapiclient.discovery import build
                creds, _ = google.auth.default()
                clients.drive = build("drive", "v3", credentials=creds, cache_discovery=False)
            raw = clients.drive.files().get_media(fileId=index[name]["id"]).execute(num_retries=3)
        store_resized(row, raw)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(records), 128):
            batch = records[offset:offset+128]
            list(pool.map(prepare_one, batch))
            print(f"Verified RGB cache {offset+len(batch)}/{len(records)} "
                  f"({time.perf_counter()-start:.1f}s)", flush=True)
    return time.perf_counter()-start


def api_inputs(api, runs_id, root):
    from stage_agar_development import drive_files
    project, = api.files().get(fileId=runs_id, fields="parents").execute()["parents"]
    split = runs_child(api, project, "frozen-split-v1")["id"]
    for name in ("split-receipt.json", "split-manifest.csv", "split-summary.json", "agar_tree.json"):
        api_fetch(api, runs_child(api, split, name), root/"frozen-split-v1"/name)
    stage = runs_child(api, runs_id, "agar-development-v1")["id"]
    api_fetch(api, runs_child(api, stage, "complete.json"), root/"colab-runs"/"agar-development-v1"/"complete.json")
    images = runs_child(api, stage, "images")["id"]

    def fetch_images(records):
        print("Checking pilot image cache and Drive hashes...", flush=True)
        todo = {}
        for row in records:
            name = "agar-" + row["filename"]
            dest = Path("/tmp/agar-development-v1-cache") / name
            if not dest.is_file() or sha_record(dest)["sha256"] != row["sha256"]:
                todo[name] = (dest, row["sha256"])
        names = sorted(todo)
        for start in range(0, len(names), 32):
            batch = names[start:start+32]
            query = " or ".join(f"name = '{n}'" for n in batch)
            files = drive_files(api, f"'{images}' in parents and ({query})")
            by_name = {f["name"]: f for f in files}
            if len(files) != len(batch) or set(by_name) != set(batch):
                raise OSError("Missing or duplicate staged pilot image in Drive.")
            for name in batch:
                path, digest = todo[name]
                if by_name[name].get("sha256Checksum") != digest:
                    raise OSError(f"Frozen image mismatch: {name}")
                api_fetch(api, by_name[name], path)
            print(f"Verified pilot image downloads {start+len(batch)}/{len(names)}", flush=True)
    return fetch_images, images


def api_restore(api, parent, job, identity):
    from stage_agar_development import drive_files
    files = drive_files(api, f"'{parent}' in parents")
    index = {f["name"]: f for f in files}
    if len(index) != len(files):
        raise OSError("Duplicate checkpoint files in Drive.")
    for name, item in index.items():
        if not name.endswith("-receipt.json"):
            continue
        if Path(name).name != name:
            raise ValueError("Invalid receipt name")
        api_fetch(api, item, job/name)
        receipt = read_json(job/name)
        if receipt["identity"] != identity:
            raise ValueError("Existing grid identity differs. Restore matching GPU and environment.")
        for key, rec in receipt["artifacts"].items():
            if (Path(key).name != key or index.get(key, {}).get("id") != rec["drive_id"]
                    or index[key]["sha256Checksum"] != rec["sha256"]):
                raise OSError("Missing or changed checkpoint artifact")
            api_fetch(api, index[key], job/key)


def run_colab(my_drive, source_hashes, *, arm_name, seed_index=0):
    if seed_index not in (0, 1, 2):
        raise ValueError("seed_index must be 0, 1, or 2.")
    if arm_name == "p4_grid_pilot":
        import gc
        results = []
        for job in GRID_PILOTS:
            print(f"Exploratory grid pilot: {job}", flush=True)
            result = run_colab(my_drive, source_hashes, arm_name=job, seed_index=seed_index)
            metric = result["selection"]["overall"]
            dense = result["selection"]["by_reference_count"]["100+"]
            results.append((GRID_PILOTS[job], result["best_epoch"], round(metric["mae"],3),
                            metric["large_errors"], dense["large_errors"], dense["n"]))
            gc.collect()
        print("Grid | Epoch | MAE | Large errors | Dense errors | Dense plates")
        for row in results:
            print(" | ".join(map(str, row)), flush=True)
        return
    arm_cfg = get_arm_config(arm_name)

    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import PIL
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime (T4, L4, or A100) in Colab.")

    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs_id = shared_grid_runs(api) if arm_name == FULL_GRID else restricted_runs(api)
    import tempfile
    full = arm_name == FULL_GRID
    direct = full or "pilot_grid" in arm_cfg
    save_checkpoint = api_publish if direct else publish
    if direct:
        print("Using private Drive API directly.", flush=True)
        if full:
            import shutil
            if shutil.disk_usage(tempfile.gettempdir()).free < 18 * 1024**3:
                raise OSError("Need 18 GiB free runtime disk for RGB cache and checkpoints.")
        root = Path(tempfile.mkdtemp(prefix="zip-grid-"))
        (root / "colab-runs").mkdir()
    else:
        root = resolve_mount(my_drive, api, runs_id)
    inputs = root / "frozen-split-v1"
    runs = root / "colab-runs"
    probe = runs / f"p4-ablation-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "p4-ablation-write-probe", "arm": arm_name, "nonce": uuid4().hex})
    if direct:
        api_upload(api, runs_id, probe)
    verify_remote(api, runs_id, probe)
    quota = api.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]

    seed = SEEDS_V3[seed_index]
    if direct:
        if not quota.get("limit") or "usage" not in quota:
            raise OSError("Cannot verify free Drive space for grid job")
        if int(quota["limit"])-int(quota["usage"]) < 2*1024**3:
            raise OSError("Grid job needs 2 GiB free headroom before an arm")
        fetch_images, images_id = api_inputs(api, runs_id, root)
    train_ds, sel_ds = build_datasets_p4(inputs, runs / "agar-development-v1", arm_cfg, seed)

    config = {
        **arm_cfg,
        "seed_index": seed_index,
        "seed": seed,
        "count_only": train_ds.count_only,
    }
    identity = {
        "config": config,
        "sources": source_hashes,
        "split_receipt": FROZEN_RECEIPT_SHA,
        "staging_receipt": STAGE_RECEIPT_SHA,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "torchvision": str(torchvision.__version__),
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }

    if direct:
        config["train_ids"] = [r["filename"] for r in train_ds.records]
        config["selection_ids"] = [r["filename"] for r in sel_ds.records]
        config["script_sha256"] = sha_record(Path(__file__))["sha256"]
    job_name = f"agar-{arm_name.replace('_', '-')}-seed{seed_index}"
    job = runs / job_name
    job.mkdir(exist_ok=True)
    if direct and not runs_child(api, runs_id, job.name):
        api.files().create(body={"name": job.name, "parents": [runs_id],
                                 "mimeType": "application/vnd.google-apps.folder"}, fields="id").execute()
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError(f"The Phase 4 ablation folder {job_name} did not appear in Drive.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The training directory must have restricted access.")

    if direct:
        api_restore(api, target["id"], job, identity)
    for path in sorted(job.glob("complete-*-receipt.json")):
        verified = verify_receipt(api, target["id"], job, path, identity)
        if direct:
            summary = read_json(artifact(job, verified, "summary.json"))
            print(f"Verified existing run {job_name}", summary["selection"], flush=True)
            return summary
        print(f"p4_ablation_verified: {job.name}. Existing artifacts passed read-back.")
        return

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_arm_model(arm_cfg, pretrained=True).to(device)
    backbone_params = [p for n, p in model.named_parameters() if n.startswith(("stem.", "layer"))]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("stem.", "layer"))]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": arm_cfg["learning_rate"] * arm_cfg["backbone_lr_scale"]},
            {"params": head_params, "lr": arm_cfg["learning_rate"]},
        ],
        weight_decay=arm_cfg["weight_decay"],
    )
    epochs = int(arm_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    current = latest_verified(api, target["id"], job, identity)
    history = []
    if direct and not current and any(job.glob("epoch-*-receipt.json")):
        raise RuntimeError("Grid checkpoint identity mismatch. Restore the matching runtime and code.")
    if current:
        state = torch.load(artifact(job, current, "state.pt"), map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] != current["completed_epochs"] or state["epoch"] > epochs:
            raise ValueError("Recovered checkpoint does not match this Phase 4 ablation protocol.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        history = state["history"]
        print(f"Resumed {job_name} from verified epoch {len(history)}/{epochs}.", flush=True)

    if quota.get("limit"):
        available = int(quota["limit"]) - int(quota["usage"])
        model_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
        required = (epochs - len(history)) * (3 * model_bytes + 4 * 1024**2) + model_bytes + 16 * 1024**2
        if available < required:
            raise OSError("Insufficient Drive space for remaining immutable Phase 4 checkpoints.")

    sel_loader = torch.utils.data.DataLoader(
        sel_ds, batch_size=arm_cfg["batch_size"], shuffle=False, num_workers=2, pin_memory=True,
    )

    pilot = "pilot_grid" in arm_cfg
    if pilot:
        fetch_images(train_ds.records + sel_ds.records)
    prep_seconds = train_ds.prepare() if pilot else 0
    if full:
        records = sel_ds.records if len(history) == epochs else train_ds.records + sel_ds.records
        prep_seconds = prepare_full_grid(api, images_id, records,
                                         train_ds.store_resized)
    train_ds.verify_epoch = len(history) + 1
    for epoch in range(len(history) + 1, epochs + 1):
        t0 = time.perf_counter()
        train_ds.epoch = epoch
        gen = torch.Generator().manual_seed(seed + epoch)
        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=arm_cfg["batch_size"],
            shuffle=True,
            generator=gen,
            num_workers=2,
            pin_memory=True,
        )
        print(f"[{job_name}] Training epoch {epoch}/{epochs} on {identity['gpu']}...", flush=True)
        loss, diag = train_epoch_p4(model, arm_cfg, optimizer, train_loader, device)
        train_end = time.perf_counter()
        if direct:
            selected = []
            model.eval()
            with torch.inference_mode():
                for imgs, truth, names in sel_loader:
                    pred = model.rates(normalize_batch(imgs, device)).sum((1, 2)).cpu().tolist()
                    if not all(map(math.isfinite, pred)):
                        raise ValueError("Nonfinite grid predictions")
                    selected.extend(dict(filename=n, reference_count=int(y), predicted_count=c)
                                    for n,y,c in zip(names, truth.tolist(), pred))
        else:
            selected = evaluate_selection_p4(model, arm_cfg, sel_loader, device)
        mae = mean(abs(r["predicted_count"] - r["reference_count"]) for r in selected)
        large = sum(abs(r["predicted_count"] - r["reference_count"]) >= max(5.0, 0.20 * r["reference_count"]) for r in selected)
        elapsed = time.perf_counter() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                "selection_mae": mae,
                "large_errors": large,
                "seconds": elapsed,
                **diag,
            }
        )
        if direct:
            history[-1].update(train_s=train_end-t0, validation_s=elapsed-(train_end-t0),
                               prepare_s=prep_seconds if epoch==train_ds.verify_epoch else 0)
        best = min(history, key=lambda item: (item["selection_mae"], item["epoch"]))["epoch"]
        scheduler.step()

        state = {
            "identity": identity,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "history": history,
            "best_epoch": best,
        }
        save_start = time.perf_counter()
        current = save_checkpoint(
            api,
            target["id"],
            job,
            f"epoch-{epoch:03d}",
            identity,
            {
                "state.pt": lambda p: torch.save(state, p),
                "selection.csv": lambda p: write_predictions(p, selected),
            },
            epoch,
        )
        if direct:
            print(f"Train {train_end-t0:.1f}s | validation {elapsed-(train_end-t0):.1f}s | verified save {time.perf_counter()-save_start:.1f}s", flush=True)
        extra_str = f", r={diag['dispersion_r']:.2f}" if "dispersion_r" in diag else ""
        print(
            f"[{job_name}] Epoch {epoch}/{epochs} verified ({elapsed:.1f}s). "
            f"MAE {mae:.2f}, large {large}/{len(selected)} (best {best}){extra_str}.",
            flush=True,
        )

    state = torch.load(artifact(job, current, "state.pt"), map_location="cpu", weights_only=True)
    best_epoch = state["best_epoch"]
    best = None
    for path in sorted(job.glob(f"epoch-{best_epoch:03d}-*-receipt.json")):
        try:
            best = verify_receipt(api, target["id"], job, path, identity)
            break
        except OSError:
            continue
    if best is None:
        raise OSError(f"Selected Phase 4 checkpoint could not be verified for {job_name}.")

    selected_state = torch.load(artifact(job, best, "state.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(selected_state["model"])

    overdispersion_report = None
    if arm_cfg["head_type"] == "block_zip" and not direct:
        selected, block_lams = evaluate_selection_p4(model, arm_cfg, sel_loader, device, collect_block_lams=True)
        sel_points = _index_selection_points(sel_ds.records)
        bs = int(arm_cfg["block_size"])
        plate_block_records = []
        for row in sel_ds.records:
            name = row["filename"]
            size_xy, centers = sel_points[name]
            if centers is None:
                continue
            mapped = map_points_letterbox(centers, size_xy[0], size_xy[1], SIDE)
            bgrid = [[0] * BLOCK_GRID for _ in range(BLOCK_GRID)]
            for x, y in mapped:
                col = min(GRID - 1, max(0, int(x / STRIDE))) // bs
                row_i = min(GRID - 1, max(0, int(y / STRIDE))) // bs
                bgrid[row_i][col] += 1
            lams = block_lams[name]
            pos_pairs = [
                (bgrid[r_i][c_i], lams[r_i][c_i])
                for r_i in range(BLOCK_GRID)
                for c_i in range(BLOCK_GRID)
                if bgrid[r_i][c_i] >= 1
            ]
            if pos_pairs:
                plate_block_records.append({"group_id": row["group_id"], "positive_blocks": pos_pairs})
        overdispersion_report = assess_block_overdispersion(plate_block_records)
    else:
        selected = evaluate_selection_p4(model, arm_cfg, sel_loader, device)

    report = selection_summary_v2(selected, train_ds.records)
    summary_payload = {
        "arm_name": arm_name,
        "best_epoch": best_epoch,
        "history": history,
        "protocol": identity,
        "selection": report,
        "recovery": current,
        "selected": best,
    }
    if overdispersion_report is not None:
        summary_payload["fit5_selection_overdispersion"] = overdispersion_report
    if hasattr(model, "dispersion_r") and model.dispersion_r() is not None:
        summary_payload["learned_dispersion_r"] = float(model.dispersion_r().detach().cpu().item())

    save_checkpoint(
        api,
        target["id"],
        job,
        "complete",
        identity,
        {
            "counter.pt": lambda p: torch.save(selected_state["model"], p),
            "selection.csv": lambda p: write_predictions(p, selected),
            "summary.json": lambda p: save_json(p, summary_payload),
        },
        epochs,
    )
    if pilot:
        print(f"Verified pilot {job_name}", flush=True)
        return summary_payload
    print(json.dumps({"selection": report, "overdispersion": overdispersion_report}, indent=2), flush=True)
    print(f"p4_ablation_verified: {job.name}. Stage 4B/4C arm complete.", flush=True)

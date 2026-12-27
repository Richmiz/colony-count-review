"""Phase 3 (v0.3.0): Zero-Inflated Poisson Spatial FPN (ZIP-FPN) on frozen AGAR.

Addresses two methodological gaps identified in Phase 2:
1. Cross-scanner / cross-lab overcounting caused by strictly positive softplus density
   leakage across 16,384 empty cells -> replaced by a Zero-Inflated Poisson (ZIP)
   spatial head: expected count mu_ij = pi_ij * lambda_ij, trained with Poisson+spatial
   likelihood, dilated-colony binary focal occupancy loss, explicit background-mass
   sparsity regularization, and source-only textured/scanner-border negative synthesis.
2. Principled single-pass uncertainty decomposition from the ZIP Law of Total Variance:
       Var(Y_ij) = pi_ij * lambda_ij + pi_ij * (1 - pi_ij) * lambda_ij^2
   yielding zero-overhead `zip_cv` and `zip_occ_entropy` alongside `diffuse_fraction`
   and 6-view photometric TTA (`tta_cv`).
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
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from agar_checkpoint import artifact, latest_verified, publish, runs_child, verify_receipt
from agar_fpn_v2 import (
    COCO_SHA,
    GRID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIDE,
    STRIDE,
    _photometric_augment,
    map_points_letterbox,
    map_points_mosaic,
    map_points_zoom_out,
    normalize_batch,
    photometric_tta_tensors,
    rate_map_uncertainty,
    relative_spread,
    selection_summary_v2,
)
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

SEEDS_V3 = (20261227, 20261228, 20261229)

V3_CONFIG = {
    "study_phase": "phase3_zip_fpn",
    "architecture": "zip_resnet34_fpn_v3",
    "backbone_weights": "ResNet34_Weights.DEFAULT",
    "image_size": SIDE,
    "stride": STRIDE,
    "epochs": 15,
    "batch_size": 16,
    "learning_rate": 3e-4,
    "backbone_lr_scale": 0.25,
    "weight_decay": 1e-4,
    "mosaic_prob": 0.25,
    "zoom_out_prob": 0.50,
    "zoom_out_min_scale": 0.55,
    "textured_bg_prob": 0.65,
    "photometric_aug": "color_jitter+grayscale+channel_perm+blur+vignette+scanner_border",
    "objective": "ZIP_Poisson_Spatial + focal_occupancy + background_sparsity",
    "occupancy_dilation_kernel": 3,
    "occupancy_focal_alpha": 0.75,
    "occupancy_focal_gamma": 2.0,
    "occupancy_loss_weight": 10.0,
    "background_sparsity_weight": 0.25,
    "role_selection_metric": "MAE of original single-view count on agar_model_selection",
    "annotations_sha256": COCO_SHA,
    "review_fraction": CONFIG["review_fraction"],
    "large_error": dict(CONFIG["large_error"]),
}


def build_zip_fpn_model(pretrained=True):
    """ImageNet-pretrained ResNet-34 FPN with Zero-Inflated Poisson (ZIP) dual head."""
    import torch
    from torch import nn
    import torchvision

    class ZeroInflatedPoissonFPN(nn.Module):
        def __init__(self):
            super().__init__()
            weights = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
            backbone = torchvision.models.resnet34(weights=weights)
            self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1  # stride 4, 64 ch
            self.layer2 = backbone.layer2  # stride 8, 128 ch
            self.layer3 = backbone.layer3  # stride 16, 256 ch
            self.layer4 = backbone.layer4  # stride 32, 512 ch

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
            # Decoupled Zero-Inflated Poisson heads:
            # 1) Occupancy logit z_ij -> pi_ij = sigmoid(z_ij) in (0, 1)
            self.occ_head = nn.Conv2d(32, 1, 1)
            nn.init.constant_(self.occ_head.bias, -4.5)  # sparse prior pi ~ 0.011
            # 2) Conditional intensity h_ij -> lambda_ij = softplus(h_ij) > 0
            self.rate_head = nn.Conv2d(32, 1, 1)
            nn.init.constant_(self.rate_head.bias, -1.0)  # conditional intensity ~ 0.31

        def zip_components(self, x):
            """Return (occ_logits, pi, cond_rate, expected_rate) each of shape [B, H, W]."""
            c1 = self.layer1(self.stem(x))
            c2 = self.layer2(c1)
            c3 = self.layer3(c2)
            c4 = self.layer4(c3)

            p4 = self.lat4(c4)
            p3 = self.lat3(c3) + nn.functional.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
            p2 = self.lat2(c2) + nn.functional.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
            p1 = self.lat1(c1) + nn.functional.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
            feat = self.smooth(p1)

            occ_logits = self.occ_head(feat).squeeze(1)
            pi = torch.sigmoid(occ_logits)
            cond_rate = nn.functional.softplus(self.rate_head(feat).squeeze(1))
            expected_rate = pi * cond_rate
            return occ_logits, pi, cond_rate, expected_rate

        def rates(self, x):
            return self.zip_components(x)[3]

        def forward(self, x):
            return self.rates(x).sum((1, 2)).log1p()

    return ZeroInflatedPoissonFPN()


def zip_objective(
    occ_logits,
    pi,
    expected_rates,
    targets,
    valid,
    counts,
    *,
    dilation_kernel=3,
    focal_alpha=0.75,
    focal_gamma=2.0,
    occ_weight=10.0,
    bg_weight=0.25,
):
    """Composite Zero-Inflated Poisson spatial loss.

    Combines:
      1. Poisson total-count NLL + conditional multinomial spatial NLL (on expected_rates).
      2. Binary focal occupancy loss against 3x3-dilated colony masks (on valid or empty plates).
      3. Background-mass sparsity penalty suppressing expected_rates strictly outside dilated masks.
    """
    import torch
    import torch.nn.functional as F

    # 1. Poisson count + conditional spatial likelihood (matches Phase 1/2 count calibration)
    total = expected_rates.sum((1, 2))
    log_total = total.clamp_min(1e-12).log()
    count_loss = total - counts * log_total
    spatial = counts * log_total - (targets * expected_rates.clamp_min(1e-12).log()).sum((1, 2))
    base_loss = count_loss + torch.where(valid, spatial, torch.zeros_like(spatial))

    # Masks are known for point-supervised plates AND verified empty plates (counts == 0)
    mask_known = valid | (counts <= 0.5)
    pad = dilation_kernel // 2
    occ_mask = (F.max_pool2d(targets.unsqueeze(1), kernel_size=dilation_kernel, stride=1, padding=pad).squeeze(1) > 0).float()

    # 2. Binary focal loss on occupancy logits
    bce = F.binary_cross_entropy_with_logits(occ_logits, occ_mask, reduction="none")
    pt = torch.where(occ_mask > 0.5, pi, 1.0 - pi).clamp(1e-6, 1.0)
    alpha_t = torch.where(occ_mask > 0.5, focal_alpha, 1.0 - focal_alpha)
    focal = (alpha_t * ((1.0 - pt) ** focal_gamma) * bce).mean((1, 2))

    # 3. Explicit background-mass sparsity penalty outside colony neighborhoods
    bg_mass = ((1.0 - occ_mask) * expected_rates).sum((1, 2))

    extra = torch.where(mask_known, occ_weight * focal + bg_weight * bg_mass, torch.zeros_like(focal))
    return (base_loss + extra).mean()


def zip_map_uncertainty(pi_map, cond_rate_map, expected_rate_map):
    """Analytical single-pass ZIP uncertainty decomposition for one 2D grid.

    Returns dict with:
      - zip_cv: sqrt(sum(pi * (1 - pi) * lambda^2)) / (total + 1.0)
                (zero-inflation excess std normalized by predicted count)
      - zip_occ_entropy: sum(H_b(pi) * lambda) / (total + 1.0)
      - spatial_entropy: Shannon entropy of normalized expected rate map
      - diffuse_fraction: share of expected count in cells with expected_rate < 0.05
    """
    import torch

    total = float(expected_rate_map.sum().item())
    spatial_ent, diffuse = rate_map_uncertainty(expected_rate_map)
    if total <= 1e-12:
        return {
            "zip_cv": 0.0,
            "zip_occ_entropy": 0.0,
            "spatial_entropy": spatial_ent,
            "diffuse_fraction": diffuse,
        }

    p = pi_map.clamp(1e-6, 1.0 - 1e-6)
    lam = cond_rate_map.clamp_min(0.0)
    # Zero-inflation excess variance: sum_{i,j} pi_ij * (1 - pi_ij) * lambda_ij^2
    zi_var = float((p * (1.0 - p) * (lam * lam)).sum().item())
    zip_cv = math.sqrt(max(0.0, zi_var)) / (total + 1.0)

    # Intensity-weighted Bernoulli occupancy entropy
    hb = -(p * p.log() + (1.0 - p) * (1.0 - p).log())
    zip_occ_ent = float((hb * lam).sum().item()) / (total + 1.0)

    return {
        "zip_cv": zip_cv,
        "zip_occ_entropy": zip_occ_ent,
        "spatial_entropy": spatial_ent,
        "diffuse_fraction": diffuse,
    }


def _make_textured_canvas(side, rng):
    """Synthesize non-colony background textures (scanner bed, bench grain, speckle dust).

    Strictly source-only augmentation used outside zoomed-out AGAR plates where the
    ground-truth occupancy mask is 0, teaching ZIP-FPN to suppress scanner/border haze.
    """
    import numpy as np
    from PIL import Image

    mode = rng.choice(("gradient", "grain", "speckle_scanner", "framed_border"))
    base_rgb = np.array(
        [rng.randint(25, 235), rng.randint(25, 235), rng.randint(25, 235)],
        dtype=np.float32,
    )
    arr = np.broadcast_to(base_rgb, (side, side, 3)).copy()

    if mode == "gradient":
        yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
        xx = (xx / max(1, side - 1)) * 2.0 - 1.0
        yy = (yy / max(1, side - 1)) * 2.0 - 1.0
        slope_x = rng.uniform(-45.0, 45.0)
        slope_y = rng.uniform(-45.0, 45.0)
        arr += (slope_x * xx + slope_y * yy)[:, :, None]
    elif mode == "grain":
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0.0, rng.uniform(6.0, 22.0), size=(side, side, 3)).astype(np.float32)
        arr += noise
    elif mode == "speckle_scanner":
        # Flatbed scanner bed: bright or dark neutral background with fine dust/glare speckles
        tone = rng.choice((rng.uniform(210, 250), rng.uniform(10, 45)))
        arr[:, :, :] = tone
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        n_specks = rng.randint(40, 220)
        ys = np_rng.integers(0, side, size=n_specks)
        xs = np_rng.integers(0, side, size=n_specks)
        delta = rng.uniform(-90.0, -25.0) if tone > 128 else rng.uniform(25.0, 90.0)
        arr[ys, xs, :] += delta
    else:  # framed_border
        border_w = rng.randint(12, 48)
        border_rgb = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        arr[:border_w, :, :] = border_rgb
        arr[-border_w:, :, :] = border_rgb
        arr[:, :border_w, :] = border_rgb
        arr[:, -border_w:, :] = border_rgb

    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")


def build_datasets_v3(inputs, stage):
    """Build frozen AGAR train (with textured-bg + domain aug) and model-selection datasets."""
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

    points = training_points(train_records)
    valid_train_indices = [i for i, r in enumerate(train_records) if points[r["filename"]][1] is not None]
    count_only = sorted(r["filename"] for r in train_records if points[r["filename"]][1] is None)

    cache_dir = Path("/tmp/agar-development-v1-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def read_letterboxed(row, verify_hash=True):
        name = row["filename"]
        cached = cache_dir / f"agar-{name}"
        if cached.is_file():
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

    class TrainPlatesV3(Dataset):
        def __init__(self, records, base_seed):
            self.records = records
            self.base_seed = base_seed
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

            if centers is not None and rng.random() < V3_CONFIG["mosaic_prob"]:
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
            elif centers is not None and rng.random() < V3_CONFIG["zoom_out_prob"]:
                scale = rng.uniform(V3_CONFIG["zoom_out_min_scale"], 0.96)
                new_side = max(32, round(SIDE * scale))
                actual_scale = new_side / SIDE
                ox = rng.randint(0, SIDE - new_side)
                oy = rng.randint(0, SIDE - new_side)
                if rng.random() < V3_CONFIG["textured_bg_prob"]:
                    canvas = _make_textured_canvas(SIDE, rng)
                else:
                    bg = (rng.randint(40, 220), rng.randint(40, 220), rng.randint(40, 220))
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

    class EvalPlatesV3(Dataset):
        def __init__(self, records):
            self.records = records

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            row = self.records[index]
            img, _ = read_letterboxed(row, verify_hash=True)
            arr = np.asarray(img).copy()
            return torch.from_numpy(arr).permute(2, 0, 1), float(row["reference_count"]), row["filename"]

    return TrainPlatesV3(train_records, SEEDS_V3[0]), EvalPlatesV3(sel_records)


def evaluate_selection_v3(model, batches, device):
    """Evaluate single-view count, ZIP single-pass uncertainty, and 6-view photometric TTA."""
    import torch

    model.eval()
    rows = []
    with torch.inference_mode():
        for images, truth, names in batches:
            views = photometric_tta_tensors(images, device)
            _, pi0, lam0, exp0 = model.zip_components(views[0])
            orig_counts = exp0.sum((1, 2)).clamp(min=0)
            other_counts = [model.rates(v).sum((1, 2)).clamp(min=0) for v in views[1:]]
            stacked = torch.stack([orig_counts, *other_counts])
            if not torch.isfinite(stacked).all():
                raise ValueError("Nonfinite prediction during Phase 3 ZIP-FPN selection evaluation.")

            orig_list = orig_counts.cpu().tolist()
            stacked_cpu = stacked.cpu().tolist()
            pi0_cpu = pi0.detach().cpu()
            lam0_cpu = lam0.detach().cpu()
            exp0_cpu = exp0.detach().cpu()
            for i, (name, target, orig) in enumerate(zip(names, truth.tolist(), orig_list)):
                vals = [stacked_cpu[v][i] for v in range(len(views))]
                tta_mean, tta_std, tta_cv = relative_spread(vals, orig)
                u = zip_map_uncertainty(pi0_cpu[i], lam0_cpu[i], exp0_cpu[i])
                rows.append(
                    {
                        "filename": name,
                        "reference_count": int(target),
                        "predicted_count": orig,
                        "tta_mean": tta_mean,
                        "tta_std": tta_std,
                        "tta_cv": tta_cv,
                        "zip_cv": u["zip_cv"],
                        "zip_occ_entropy": u["zip_occ_entropy"],
                        "spatial_entropy": u["spatial_entropy"],
                        "diffuse_fraction": u["diffuse_fraction"],
                    }
                )
    return rows


def train_epoch_v3(model, optimizer, batches, device):
    import torch

    model.train()
    total = 0.0
    for images, counts, _, targets, valid in batches:
        optimizer.zero_grad(set_to_none=True)
        occ_logits, pi, _, exp_rates = model.zip_components(normalize_batch(images, device))
        loss = zip_objective(
            occ_logits,
            pi,
            exp_rates,
            targets.to(device=device, non_blocking=True),
            valid.to(device=device, non_blocking=True),
            counts.float().to(device=device, non_blocking=True),
            dilation_kernel=V3_CONFIG["occupancy_dilation_kernel"],
            focal_alpha=V3_CONFIG["occupancy_focal_alpha"],
            focal_gamma=V3_CONFIG["occupancy_focal_gamma"],
            occ_weight=V3_CONFIG["occupancy_loss_weight"],
            bg_weight=V3_CONFIG["background_sparsity_weight"],
        )
        if not math.isfinite(loss.item()):
            raise RuntimeError("Nonfinite Phase 3 ZIP-FPN training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        total += loss.item() * len(counts)
    return total / len(batches.dataset)


def run_colab(my_drive, source_hashes, *, seed_index=0):
    if seed_index not in (0, 1, 2):
        raise ValueError("seed_index must be 0, 1, or 2.")
    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import PIL
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime (T4, L4, or A100) in Colab.")

    for root in (my_drive / "colony-count-review", my_drive / "Research" / "colony-count-review"):
        inputs = root / "frozen-split-v1"
        if (inputs / "split-receipt.json").is_file() and sha_record(inputs / "split-receipt.json")["sha256"] == FROZEN_RECEIPT_SHA:
            break
    else:
        raise FileNotFoundError("Add the restricted project folder as a shortcut to My Drive.")

    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs_id = restricted_runs(api)
    runs = root / "colab-runs"
    probe = runs / f"zip-fpn-v3-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "zip-fpn-v3-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)
    quota = api.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]

    seed = SEEDS_V3[seed_index]
    train_ds, sel_ds = build_datasets_v3(inputs, runs / "agar-development-v1")
    train_ds.base_seed = seed

    config = {
        **V3_CONFIG,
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

    job_name = f"agar-zip-fpn-v3-seed{seed_index}"
    job = runs / job_name
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The Phase 3 ZIP-FPN training folder did not appear in Drive.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The training directory must have restricted access.")

    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"zip_fpn_v3_verified: {job.name}. Existing artifacts passed read-back.")
        return

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_zip_fpn_model(pretrained=True).to(device)
    backbone_params = [p for n, p in model.named_parameters() if n.startswith(("stem.", "layer"))]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("stem.", "layer"))]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": V3_CONFIG["learning_rate"] * V3_CONFIG["backbone_lr_scale"]},
            {"params": head_params, "lr": V3_CONFIG["learning_rate"]},
        ],
        weight_decay=V3_CONFIG["weight_decay"],
    )
    epochs = V3_CONFIG["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    current = latest_verified(api, target["id"], job, identity)
    history = []
    if current:
        state = torch.load(artifact(job, current, "state.pt"), map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] != current["completed_epochs"] or state["epoch"] > epochs:
            raise ValueError("Recovered checkpoint does not match this Phase 3 protocol.")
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
            raise OSError("Insufficient Drive space for remaining immutable Phase 3 checkpoints.")

    sel_loader = torch.utils.data.DataLoader(
        sel_ds, batch_size=V3_CONFIG["batch_size"], shuffle=False, num_workers=2, pin_memory=True,
    )

    train_ds.verify_epoch = len(history) + 1
    for epoch in range(len(history) + 1, epochs + 1):
        t0 = time.perf_counter()
        train_ds.epoch = epoch
        gen = torch.Generator().manual_seed(seed + epoch)
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=V3_CONFIG["batch_size"], shuffle=True,
            generator=gen, num_workers=2, pin_memory=True,
        )
        print(f"[{job_name}] Training epoch {epoch}/{epochs} on {identity['gpu']}...", flush=True)
        loss = train_epoch_v3(model, optimizer, train_loader, device)
        selected = evaluate_selection_v3(model, sel_loader, device)
        mae = mean(abs(r["predicted_count"] - r["reference_count"]) for r in selected)
        large = sum(abs(r["predicted_count"] - r["reference_count"]) >= max(5.0, 0.20 * r["reference_count"]) for r in selected)
        elapsed = time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": loss, "selection_mae": mae, "large_errors": large, "seconds": elapsed})
        best = min(history, key=lambda item: (item["selection_mae"], item["epoch"]))["epoch"]
        scheduler.step()

        state = {
            "identity": identity, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(), "history": history, "best_epoch": best,
        }
        current = publish(api, target["id"], job, f"epoch-{epoch:03d}", identity, {
            "state.pt": lambda p: torch.save(state, p),
            "selection.csv": lambda p: write_predictions(p, selected),
        }, epoch)
        print(
            f"[{job_name}] Epoch {epoch}/{epochs} verified ({elapsed:.1f}s). "
            f"Selection MAE {mae:.2f}, large errors {large}/{len(selected)} (best epoch {best}).",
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
        raise OSError("Selected Phase 3 ZIP-FPN checkpoint could not be verified.")

    selected_state = torch.load(artifact(job, best, "state.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(selected_state["model"])
    selected = evaluate_selection_v3(model, sel_loader, device)
    report = selection_summary_v2(selected, train_ds.records)

    publish(api, target["id"], job, "complete", identity, {
        "counter.pt": lambda p: torch.save(selected_state["model"], p),
        "selection.csv": lambda p: write_predictions(p, selected),
        "summary.json": lambda p: save_json(p, {
            "best_epoch": best_epoch, "history": history, "protocol": identity,
            "selection": report, "recovery": current, "selected": best,
        }),
    }, epochs)
    print(json.dumps(report, indent=2), flush=True)
    print(f"zip_fpn_v3_verified: {job.name}. Ready for Phase 3 calibration & U-CQR evaluation.", flush=True)

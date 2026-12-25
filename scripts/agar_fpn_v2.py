"""Phase 2 (v0.2.0): Domain-generalizing ResNet-34 FPN colony counter on frozen AGAR."""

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
from stage_agar_development import (
    FROZEN_RECEIPT_SHA, ROLE_COUNTS, frozen_inputs, read_json, restricted_runs,
    save_json, sha_record, verify_remote,
)
from train_agar_baseline import CONFIG, STAGE_RECEIPT_SHA, write_predictions

COCO_SHA = "85b356edf9e7e78f258bdca0859bf6d04ed6e3590e9fffcd43215c7b88035b0a"

SIDE = 512
STRIDE = 4
GRID = SIDE // STRIDE  # 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEEDS = (20261225, 20261226, 20261227)

V2_CONFIG = {
    "study_phase": "phase2_domain_generalization",
    "architecture": "resnet34_fpn_v2",
    "backbone_weights": "ResNet34_Weights.DEFAULT",
    "image_size": SIDE,
    "stride": STRIDE,
    "epochs": 15,
    "batch_size": 16,
    "learning_rate": 3e-4,
    "backbone_lr_scale": 0.25,
    "weight_decay": 1e-4,
    "mosaic_prob": 0.25,
    "zoom_out_prob": 0.40,
    "zoom_out_min_scale": 0.60,
    "photometric_aug": "color_jitter+grayscale+channel_perm+blur+vignette",
    "objective": "Poisson total and conditional multinomial locations",
    "role_selection_metric": "MAE of original single-view count on agar_model_selection",
    "annotations_sha256": COCO_SHA,
    "review_fraction": CONFIG["review_fraction"],
    "large_error": dict(CONFIG["large_error"]),
}


def letterbox_geometry(width, height, side=SIDE):
    """Return (scaled_w, scaled_h, dx, dy) matching Pillow ImageOps.pad centered layout."""
    ratio = width / height
    if ratio > 1:
        w, h = side, round(height / width * side)
    else:
        w, h = round(ratio * side), side
    dx, dy = round((side - w) / 2), round((side - h) / 2)
    return w, h, dx, dy


def map_points_letterbox(centers, width, height, side=SIDE):
    """Map raw image pixel centers (cx, cy) into letterboxed side x side coordinates."""
    w, h, dx, dy = letterbox_geometry(width, height, side)
    return [(cx * w / width + dx, cy * h / height + dy) for cx, cy in centers]


def map_points_zoom_out(centers, scale, ox, oy):
    """Transform side x side centers under zoom-out by scale placed at (ox, oy)."""
    return [(x * scale + ox, y * scale + oy) for x, y in centers]


def map_points_mosaic(quadrant_centers, side=SIDE):
    """Combine 4 lists of side x side centers into a 2x2 mosaic of size side x side."""
    half = side / 2.0
    offsets = ((0.0, 0.0), (half, 0.0), (0.0, half), (half, half))
    combined = []
    for (ox, oy), centers in zip(offsets, quadrant_centers):
        for x, y in centers:
            combined.append((x * 0.5 + ox, y * 0.5 + oy))
    return combined


def points_to_grid_list(centers, side=SIDE, stride=STRIDE):
    """Pure-Python point-to-grid accumulator for deterministic testing and reference."""
    g = side // stride
    grid = [[0.0] * g for _ in range(g)]
    for x, y in centers:
        col = min(g - 1, max(0, int(x / stride)))
        row = min(g - 1, max(0, int(y / stride)))
        grid[row][col] += 1.0
    return grid


def rate_map_uncertainty(rate_map):
    """Return (spatial_entropy, diffuse_fraction) from a 2D nonnegative rate map.

    diffuse_fraction measures the share of predicted count coming from low-mass
    cells (< 0.05 per cell), capturing diffuse uncertainty haze without extra passes.
    """
    total = float(rate_map.sum())
    if total <= 1e-12:
        return 0.0, 0.0
    probs = rate_map / total
    positive = probs[probs > 1e-12]
    entropy = float(-(positive * positive.log()).sum().item()) if hasattr(positive, "log") else float(
        -sum(p * math.log(p) for p in positive)
    )
    diffuse = float(rate_map[rate_map < 0.05].sum().item()) / total if hasattr(rate_map, "sum") else 0.0
    return entropy, diffuse


def relative_spread(values, anchor_count):
    """Compute (mean, std, cv) where cv = std / (anchor_count + 1.0)."""
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / len(values)
    sd = math.sqrt(max(0.0, var))
    return m, sd, sd / (max(0.0, float(anchor_count)) + 1.0)


def _photometric_augment(pil_image, rng):
    """Strong source-only photometric & camera-shift augmentation (PIL RGB -> PIL RGB)."""
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    img = pil_image
    # Brightness, contrast, saturation jitter.
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.55, 1.45))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.55, 1.45))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.40, 1.60))

    # Hue shift via HSV space.
    if rng.random() < 0.75:
        arr = np.asarray(img.convert("HSV"), dtype=np.uint8).copy()
        shift = rng.randint(-64, 64)  # ~ +/- 90 degrees of hue
        arr[:, :, 0] = ((arr[:, :, 0].astype(np.int16) + shift) % 256).astype(np.uint8)
        img = Image.fromarray(arr, mode="HSV").convert("RGB")

    # Random channel permutation to break dependence on AGAR agar hues.
    if rng.random() < 0.15:
        arr = np.asarray(img)
        order = [0, 1, 2]
        rng.shuffle(order)
        img = Image.fromarray(arr[:, :, order], mode="RGB")

    # Random grayscale.
    if rng.random() < 0.20:
        img = ImageOps.grayscale(img).convert("RGB")

    # Random autocontrast.
    if rng.random() < 0.15:
        img = ImageOps.autocontrast(img, cutoff=rng.uniform(0, 2))

    # Random Gaussian blur simulating camera focus / resolution shift.
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.6)))

    # Random illumination gradient / vignette.
    if rng.random() < 0.30:
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(1, w - 1)) * 2.0 - 1.0
        yy = (yy / max(1, h - 1)) * 2.0 - 1.0
        gx = rng.uniform(-0.25, 0.25)
        gy = rng.uniform(-0.25, 0.25)
        vig = rng.uniform(-0.20, 0.10)
        gain = 1.0 + gx * xx + gy * yy + vig * (xx * xx + yy * yy)
        arr = np.clip(arr * gain[:, :, None], 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    return img


def build_fpn_model(pretrained=True):
    """ImageNet-pretrained ResNet-34 with top-down FPN decoder to stride-4 rate map."""
    import torch
    from torch import nn
    import torchvision

    class LocationFPN(nn.Module):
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
            self.head = nn.Conv2d(32, 1, 1)
            nn.init.constant_(self.head.bias, -6.0)

        def rates(self, x):
            c1 = self.layer1(self.stem(x))
            c2 = self.layer2(c1)
            c3 = self.layer3(c2)
            c4 = self.layer4(c3)

            p4 = self.lat4(c4)
            p3 = self.lat3(c3) + nn.functional.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
            p2 = self.lat2(c2) + nn.functional.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
            p1 = self.lat1(c1) + nn.functional.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
            return nn.functional.softplus(self.head(self.smooth(p1)).squeeze(1))

        def forward(self, x):
            return self.rates(x).sum((1, 2)).log1p()

    return LocationFPN()


def normalize_batch(images, device):
    """Convert uint8 BCHW tensor in [0, 255] to ImageNet-normalized float32 on device."""
    import torch
    x = images.to(device=device, dtype=torch.float32, non_blocking=True).div_(255.0)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


def photometric_tta_tensors(images, device):
    """Build 6 deterministic whole-plate-preserving views (flips + brightness/contrast)."""
    import torch
    base = images.to(device=device, dtype=torch.float32, non_blocking=True).div_(255.0)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def norm(t):
        return (t.clamp(0.0, 1.0) - mean_t) / std_t

    per_img_mean = base.mean(dim=(2, 3), keepdim=True)
    return [
        norm(base),                                           # original
        norm(base.flip((-1,))),                               # hflip
        norm(base.flip((-2,))),                               # vflip
        norm(base * 0.80),                                    # dimmer
        norm(base * 1.20),                                    # brighter
        norm((base - per_img_mean) * 0.75 + per_img_mean),    # lower contrast
    ]


def build_datasets_v2(inputs, stage):
    """Build frozen AGAR train (with domain aug) and model-selection datasets."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from torch.utils.data import Dataset

    selected, _, plan = frozen_inputs(inputs)
    receipt_path = stage / "complete.json"
    if sha_record(receipt_path)["sha256"] != STAGE_RECEIPT_SHA:
        raise ValueError("The verified AGAR staging receipt is missing or differs from the frozen input.")
    receipt = read_json(receipt_path)
    if (receipt["status"] != "staged_verified" or receipt["manifest"] != plan["manifest"]
            or receipt["staged_images"] != len(selected) or len(receipt["shard_receipts"]) != 71):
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
                mapped = map_points_letterbox(centers, expected_size[0], expected_size[1], SIDE) if centers is not None else None
            else:
                mapped = None
            image = ImageOps.exif_transpose(original).convert("RGB")
            image = ImageOps.pad(image, (SIDE, SIDE), Image.Resampling.BILINEAR, color=(128, 128, 128))
        return image, mapped

    class TrainPlatesV2(Dataset):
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

            # 2x2 mosaic augmentation on point-supervised training plates for tiny dense colonies.
            if centers is not None and rng.random() < V2_CONFIG["mosaic_prob"]:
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
            elif centers is not None and rng.random() < V2_CONFIG["zoom_out_prob"]:
                scale = rng.uniform(V2_CONFIG["zoom_out_min_scale"], 0.98)
                new_side = max(32, round(SIDE * scale))
                actual_scale = new_side / SIDE
                ox = rng.randint(0, SIDE - new_side)
                oy = rng.randint(0, SIDE - new_side)
                bg = (rng.randint(60, 200), rng.randint(60, 200), rng.randint(60, 200))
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

            # Exact paired flips + 90-degree rotations on image and target grid.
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

    class EvalPlatesV2(Dataset):
        def __init__(self, records):
            self.records = records

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            row = self.records[index]
            img, _ = read_letterboxed(row, verify_hash=True)
            arr = np.asarray(img).copy()
            return torch.from_numpy(arr).permute(2, 0, 1), float(row["reference_count"]), row["filename"]

    return TrainPlatesV2(train_records, SEEDS[0]), EvalPlatesV2(sel_records)


def evaluate_selection_v2(model, batches, device):
    """Evaluate single-view count, photometric TTA spread/CV, and internal map uncertainty."""
    import torch

    model.eval()
    rows = []
    with torch.inference_mode():
        for images, truth, names in batches:
            views = photometric_tta_tensors(images, device)
            rates0 = model.rates(views[0])
            orig_counts = rates0.sum((1, 2)).clamp(min=0)
            other_counts = [model.rates(v).sum((1, 2)).clamp(min=0) for v in views[1:]]
            stacked = torch.stack([orig_counts, *other_counts])  # [6, B]
            if not torch.isfinite(stacked).all():
                raise ValueError("Nonfinite prediction during Phase 2 selection evaluation.")

            orig_list = orig_counts.cpu().tolist()
            stacked_cpu = stacked.cpu().tolist()
            for i, (name, target, orig) in enumerate(zip(names, truth.tolist(), orig_list)):
                vals = [stacked_cpu[v][i] for v in range(len(views))]
                tta_mean, tta_std, tta_cv = relative_spread(vals, orig)
                ent, diffuse = rate_map_uncertainty(rates0[i].detach().cpu())
                rows.append({
                    "filename": name,
                    "reference_count": int(target),
                    "predicted_count": orig,
                    "tta_mean": tta_mean,
                    "tta_std": tta_std,
                    "tta_cv": tta_cv,
                    "spatial_entropy": ent,
                    "diffuse_fraction": diffuse,
                })
    return rows


def selection_summary_v2(rows, train_records):
    med_baseline = median(int(r["reference_count"]) for r in train_records)

    def stats(group):
        if not group:
            return {"n": 0}
        errs = [abs(r["predicted_count"] - r["reference_count"]) for r in group]
        large = sum(e >= max(5.0, 0.20 * r["reference_count"]) for e, r in zip(errs, group))
        return {
            "n": len(group),
            "mae": mean(errs),
            "large_errors": large,
            "large_error_rate": large / len(group),
            "median_baseline_mae": mean(abs(r["reference_count"] - med_baseline) for r in group),
        }

    overall = stats(rows)
    return {
        "training_median": med_baseline,
        "overall": overall,
        "by_reference_count": {
            name: stats([r for r in rows if lo <= r["reference_count"] < hi])
            for name, lo, hi in [("empty", 0, 1), ("1-20", 1, 21), ("21-99", 21, 100), ("100+", 100, float("inf"))]
        },
    }


def train_epoch_v2(model, optimizer, batches, device):
    import torch
    from agar_location import objective

    model.train()
    total = 0.0
    for images, counts, _, targets, valid in batches:
        optimizer.zero_grad(set_to_none=True)
        rates = model.rates(normalize_batch(images, device))
        loss = objective(
            rates,
            targets.to(device=device, non_blocking=True),
            valid.to(device=device, non_blocking=True),
            counts.float().to(device=device, non_blocking=True),
        )
        if not math.isfinite(loss.item()):
            raise RuntimeError("Nonfinite Phase 2 training loss.")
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
    probe = runs / f"fpn-v2-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "fpn-v2-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)
    quota = api.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]

    seed = SEEDS[seed_index]
    train_ds, sel_ds = build_datasets_v2(inputs, runs / "agar-development-v1")
    train_ds.base_seed = seed

    config = {
        **V2_CONFIG,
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

    job_name = f"agar-fpn-v2-seed{seed_index}"
    job = runs / job_name
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The Phase 2 training folder did not appear in Drive.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The training directory must have restricted access.")

    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"fpn_v2_verified: {job.name}. Existing artifacts passed read-back.")
        return

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_fpn_model(pretrained=True).to(device)
    backbone_params = [p for n, p in model.named_parameters() if n.startswith(("stem.", "layer"))]
    head_params = [p for n, p in model.named_parameters() if not n.startswith(("stem.", "layer"))]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": V2_CONFIG["learning_rate"] * V2_CONFIG["backbone_lr_scale"]},
            {"params": head_params, "lr": V2_CONFIG["learning_rate"]},
        ],
        weight_decay=V2_CONFIG["weight_decay"],
    )
    epochs = V2_CONFIG["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    current = latest_verified(api, target["id"], job, identity)
    history = []
    if current:
        state = torch.load(artifact(job, current, "state.pt"), map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] != current["completed_epochs"] or state["epoch"] > epochs:
            raise ValueError("Recovered checkpoint does not match this Phase 2 protocol.")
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
            raise OSError("Insufficient Drive space for remaining immutable Phase 2 checkpoints.")

    sel_loader = torch.utils.data.DataLoader(
        sel_ds, batch_size=V2_CONFIG["batch_size"], shuffle=False, num_workers=2, pin_memory=True,
    )

    train_ds.verify_epoch = len(history) + 1
    for epoch in range(len(history) + 1, epochs + 1):
        t0 = time.perf_counter()
        train_ds.epoch = epoch
        gen = torch.Generator().manual_seed(seed + epoch)
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=V2_CONFIG["batch_size"], shuffle=True,
            generator=gen, num_workers=2, pin_memory=True,
        )
        print(f"[{job_name}] Training epoch {epoch}/{epochs} on {identity['gpu']}...", flush=True)
        loss = train_epoch_v2(model, optimizer, train_loader, device)
        selected = evaluate_selection_v2(model, sel_loader, device)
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
        raise OSError("Selected Phase 2 checkpoint could not be verified.")

    selected_state = torch.load(artifact(job, best, "state.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(selected_state["model"])
    selected = evaluate_selection_v2(model, sel_loader, device)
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
    print(f"fpn_v2_verified: {job.name}. Ready for Phase 2 calibration & ensemble check.", flush=True)

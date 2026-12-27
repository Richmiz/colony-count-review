"""Phase 3 (v0.3.0): Calibrate ZIP-FPN single-pass, TTA, and hybrid review rules on frozen AGAR calibration."""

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
from statistics import mean
from uuid import uuid4

from agar_checkpoint import publish, runs_child, verify_receipt
from agar_fpn_v2 import SIDE, photometric_tta_tensors, relative_spread
from agar_zip_fpn_v3 import V3_CONFIG, build_zip_fpn_model, zip_map_uncertainty
from calibrate_agar_review import (
    _count_band_stats,
    _standardize,
    evaluate_rule,
    fit_logistic_l2,
    group_folds,
    is_large_error,
    plate_quality_features,
    predict_logistic_scores,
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
from ucqr import aurc, binary_auroc, unlabeled_cdf_fuse

ZIP_V3_RUN_DIR = "agar-zip-fpn-v3-seed0"
ZIP_V3_COUNTER_FILE = "complete-4f0c25cd250f44ec88bbea4a89153e4e-counter.pt"
ZIP_V3_COUNTER_SHA = "52e63cfe0e3118993d7667bc9b9863fc382a1cd52e02e07b7eeb5c8166a93c77"

CALIBRATION_V3_CONFIG = {
    "stage": "phase3_calibration",
    "role": "agar_calibration",
    "expected_images": ROLE_COUNTS["agar_calibration"],
    "counter_architecture": "zip_resnet34_fpn_v3",
    "counter_file": ZIP_V3_COUNTER_FILE,
    "counter_sha256": ZIP_V3_COUNTER_SHA,
    "primary_count": "original_single_view",
    "image_size": SIDE,
    "batch_size": V3_CONFIG["batch_size"],
    "tta_views": ["orig", "hflip", "vflip", "dim_0.80", "bright_1.20", "low_contrast_0.75"],
    "review_fraction": CONFIG["review_fraction"],
    "curve_fractions": [0.05, 0.10, 0.15, 0.20, 0.30],
    "large_error": dict(CONFIG["large_error"]),
    "tie_breaker": "ascending filename",
    "calibration_features": ["log1p_original_count", "log1p_tta_cv"],
    "calibration_penalty": CONFIG["calibration_penalty"],
    "cv_folds": 5,
    "seed": 20261227,
}

# Cheap image/count comparators (non-ZIP, non-TTA external baselines for main cheap selection)
CHEAP_COMPARATORS_V3 = (
    "predicted_count",
    "image_blur",
    "image_exposure",
    "image_quality",
    "spatial_entropy",
)

# Primary Phase 3 methodology candidates (single-pass ZIP, photometric TTA, and CDF-fused hybrids)
PRIMARY_CANDIDATES_V3 = (
    "zip_cv",
    "zip_occ_entropy",
    "diffuse_fraction",
    "tta_cv",
    "tta_std",
    "tta_scaled",
    "zip_tta_fused",
    "diffuse_tta_fused",
)


def calibrate_rules_v3(raw_rows, *, penalty=None, cv_folds=None, seed=None):
    """Compare Phase 3 ZIP single-pass, TTA, hybrid, and cheap rules on AGAR calibration."""
    penalty = CALIBRATION_V3_CONFIG["calibration_penalty"] if penalty is None else penalty
    cv_folds = CALIBRATION_V3_CONFIG["cv_folds"] if cv_folds is None else cv_folds
    seed = CALIBRATION_V3_CONFIG["seed"] if seed is None else seed
    primary_fraction = CALIBRATION_V3_CONFIG["review_fraction"]
    curve_fractions = CALIBRATION_V3_CONFIG["curve_fractions"]

    rows = []
    for r in sorted(raw_rows, key=lambda item: item["filename"]):
        entry = dict(r)
        entry["reference_count"] = int(entry["reference_count"])
        entry["original_count"] = float(entry["original_count"])
        entry["tta_mean"] = float(entry["tta_mean"])
        entry["tta_std"] = float(entry["tta_std"])
        entry["tta_cv"] = float(entry["tta_cv"])
        entry["zip_cv"] = float(entry["zip_cv"])
        entry["zip_occ_entropy"] = float(entry["zip_occ_entropy"])
        entry["laplacian_var"] = float(entry["laplacian_var"])
        entry["exposure_clipped"] = float(entry["exposure_clipped"])
        entry["spatial_entropy"] = float(entry["spatial_entropy"])
        entry["diffuse_fraction"] = float(entry["diffuse_fraction"])
        entry["abs_error"] = abs(entry["original_count"] - entry["reference_count"])
        entry["is_large_error"] = is_large_error(entry["original_count"], entry["reference_count"])
        rows.append(entry)

    n = len(rows)
    if n == 0:
        raise ValueError("Phase 3 calibration requires at least one plate.")

    x_tta = [[math.log1p(max(0.0, r["original_count"])), math.log1p(max(0.0, r["tta_cv"]))] for r in rows]
    y_large = [r["is_large_error"] for r in rows]
    blur_scores = [-math.log1p(max(0.0, r["laplacian_var"])) for r in rows]
    exposure_scores = [r["exposure_clipped"] for r in rows]
    x_qual = [[b, e] for b, e in zip(blur_scores, exposure_scores)]

    raw_zip_cv = [r["zip_cv"] for r in rows]
    raw_tta_cv = [r["tta_cv"] for r in rows]
    raw_diffuse = [r["diffuse_fraction"] for r in rows]

    folds = group_folds(rows, k=cv_folds)
    unique_folds = sorted(set(folds))
    oof_tta_scaled = [0.0] * n
    oof_image_quality = [0.0] * n
    oof_zip_tta_fused = [0.0] * n
    oof_diffuse_tta_fused = [0.0] * n

    for fold in unique_folds:
        train_idx = [i for i, f in enumerate(folds) if f != fold]
        val_idx = [i for i, f in enumerate(folds) if f == fold]
        if not train_idx:
            train_idx = val_idx

        fold_model = fit_logistic_l2([x_tta[i] for i in train_idx], [y_large[i] for i in train_idx], penalty=penalty)
        for idx, val in zip(val_idx, predict_logistic_scores([x_tta[i] for i in val_idx], fold_model)):
            oof_tta_scaled[idx] = val

        _, q_stats = _standardize([x_qual[i] for i in train_idx])
        q_val, _ = _standardize([x_qual[i] for i in val_idx], q_stats)
        for idx, zpair in zip(val_idx, q_val):
            oof_image_quality[idx] = zpair[0] + zpair[1]

        _, zt_val = unlabeled_cdf_fuse(
            {"zip_cv": [raw_zip_cv[i] for i in train_idx], "tta_cv": [raw_tta_cv[i] for i in train_idx]},
            {"zip_cv": [raw_zip_cv[i] for i in val_idx], "tta_cv": [raw_tta_cv[i] for i in val_idx]},
            ["zip_cv", "tta_cv"],
        )
        for idx, val in zip(val_idx, zt_val):
            oof_zip_tta_fused[idx] = val

        _, dt_val = unlabeled_cdf_fuse(
            {"diffuse_fraction": [raw_diffuse[i] for i in train_idx], "tta_cv": [raw_tta_cv[i] for i in train_idx]},
            {"diffuse_fraction": [raw_diffuse[i] for i in val_idx], "tta_cv": [raw_tta_cv[i] for i in val_idx]},
            ["diffuse_fraction", "tta_cv"],
        )
        for idx, val in zip(val_idx, dt_val):
            oof_diffuse_tta_fused[idx] = val

    frozen_tta_model = fit_logistic_l2(x_tta, y_large, penalty=penalty)
    full_tta_scaled = predict_logistic_scores(x_tta, frozen_tta_model)
    full_q_scaled, frozen_quality_stats = _standardize(x_qual)
    full_image_quality = [z[0] + z[1] for z in full_q_scaled]
    full_zip_tta_fused, _ = unlabeled_cdf_fuse(
        {"zip_cv": raw_zip_cv, "tta_cv": raw_tta_cv},
        {"zip_cv": raw_zip_cv, "tta_cv": raw_tta_cv},
        ["zip_cv", "tta_cv"],
    )
    full_diffuse_tta_fused, _ = unlabeled_cdf_fuse(
        {"diffuse_fraction": raw_diffuse, "tta_cv": raw_tta_cv},
        {"diffuse_fraction": raw_diffuse, "tta_cv": raw_tta_cv},
        ["diffuse_fraction", "tta_cv"],
    )

    rng = random.Random(seed)
    random_scores = [rng.random() for _ in range(n)]

    eval_scores = {
        "zip_cv": raw_zip_cv,
        "zip_occ_entropy": [r["zip_occ_entropy"] for r in rows],
        "diffuse_fraction": raw_diffuse,
        "tta_cv": raw_tta_cv,
        "tta_std": [math.log1p(max(0.0, r["tta_std"])) for r in rows],
        "tta_scaled": oof_tta_scaled,
        "zip_tta_fused": oof_zip_tta_fused,
        "diffuse_tta_fused": oof_diffuse_tta_fused,
        "predicted_count": [math.log1p(max(0.0, r["original_count"])) for r in rows],
        "image_blur": blur_scores,
        "image_exposure": exposure_scores,
        "image_quality": oof_image_quality,
        "spatial_entropy": [r["spatial_entropy"] for r in rows],
        "random_review": random_scores,
    }
    transfer_scores = dict(eval_scores)
    transfer_scores["tta_scaled"] = full_tta_scaled
    transfer_scores["image_quality"] = full_image_quality
    transfer_scores["zip_tta_fused"] = full_zip_tta_fused
    transfer_scores["diffuse_tta_fused"] = full_diffuse_tta_fused

    for i, row in enumerate(rows):
        for name, vals in eval_scores.items():
            row[f"score_{name}"] = vals[i]

    filenames = [r["filename"] for r in rows]
    oof_rules = {"tta_scaled", "image_quality", "zip_tta_fused", "diffuse_tta_fused"}
    rules_report = {}
    frozen_thresholds = {}
    for name, vals in eval_scores.items():
        primary = evaluate_rule(rows, vals, primary_fraction)
        curve = {f"{int(round(f * 100))}%": evaluate_rule(rows, vals, f) for f in curve_fractions}
        transfer = evaluate_rule(rows, transfer_scores[name], primary_fraction)
        rules_report[name] = {
            "primary": primary,
            "curve": curve,
            "auroc": binary_auroc(vals, y_large),
            "aurc": aurc(vals, y_large, filenames=filenames),
            "evaluation_mode": "group_oof_cv" if name in oof_rules else "direct",
        }
        frozen_thresholds[name] = {
            "threshold": transfer["cutoff_threshold"],
            "calibration_referred_count": transfer["cutoff_referred_count"],
            "calibration_referred_fraction": transfer["cutoff_referred_fraction"],
        }

    total_large = sum(1 for r in rows if r["is_large_error"])
    rules_report["no_review"] = {
        "primary": {
            "n": n,
            "review_fraction": 0.0,
            "budget": 0,
            "accepted_n": n,
            "total_large_errors": total_large,
            "referred_large_errors": 0,
            "accepted_large_errors": total_large,
            "accepted_large_error_rate": total_large / n,
            "large_error_recall": 0.0 if total_large else None,
        },
        "auroc": None,
        "aurc": total_large / n,
        "evaluation_mode": "reference",
    }

    main_cheap = min(
        CHEAP_COMPARATORS_V3,
        key=lambda name: (
            rules_report[name]["primary"]["accepted_large_error_rate"],
            -(rules_report[name]["primary"]["large_error_recall"] or 0.0),
            name,
        ),
    )

    bundle = {
        "config": CALIBRATION_V3_CONFIG,
        "overall": {
            "n": n,
            "unique_groups": len({r["group_id"] for r in rows}),
            "original_count_mae": mean(r["abs_error"] for r in rows),
            "tta_mean_mae": mean(abs(r["tta_mean"] - r["reference_count"]) for r in rows),
            "large_errors": total_large,
            "large_error_rate": total_large / n,
            "by_reference_count": _count_band_stats(rows, "original_count"),
            "by_reference_count_tta_mean": _count_band_stats(rows, "tta_mean"),
        },
        "selected_main_cheap_comparator": main_cheap,
        "rules": rules_report,
        "frozen_parameters": {
            "tta_scaled_logistic": frozen_tta_model,
            "image_quality_standardization": frozen_quality_stats,
            "source_thresholds_at_primary_fraction": frozen_thresholds,
        },
    }
    return bundle, rows


def score_calibration_v3(model, records, stage_dir, selected_hashes, device):
    """Run single-view ZIP uncertainty + 6-view photometric TTA + quality features on AGAR calibration."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    model.eval()
    rows = []
    single_seconds = 0.0
    six_view_seconds = 0.0
    quality_seconds = 0.0

    batch_size = CALIBRATION_V3_CONFIG["batch_size"]
    size = (SIDE, SIDE)
    cache_dir = Path("/tmp/agar-development-v1-cache")

    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            batch = records[offset : offset + batch_size]
            rgb_list = []
            for row in batch:
                name = row["filename"]
                cached = cache_dir / f"agar-{name}"
                raw = cached.read_bytes() if cached.is_file() else None
                if raw is None or hashlib.sha256(raw).hexdigest() != selected_hashes[name]:
                    raw = (stage_dir / "images" / f"agar-{name}").read_bytes()
                    if hashlib.sha256(raw).hexdigest() != selected_hashes[name]:
                        raise ValueError(f"Staged image failed checksum verification: {name}")
                with Image.open(io.BytesIO(raw)) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                    image = ImageOps.pad(image, size, Image.Resampling.BILINEAR, color=(128, 128, 128))
                    rgb_list.append(np.asarray(image).copy())

            t0 = time.perf_counter()
            qual = [plate_quality_features(rgb) for rgb in rgb_list]
            quality_seconds += time.perf_counter() - t0

            stacked = np.stack(rgb_list, axis=0)
            uint8_tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2)
            views = photometric_tta_tensors(uint8_tensor, device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            _, pi0, lam0, exp0 = model.zip_components(views[0])
            orig_counts = exp0.sum((1, 2)).clamp(min=0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            single_seconds += time.perf_counter() - t1

            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            other_counts = [model.rates(v).sum((1, 2)).clamp(min=0) for v in views[1:]]
            all_views = torch.stack([orig_counts, *other_counts])
            if device.type == "cuda":
                torch.cuda.synchronize()
            six_view_seconds += (time.perf_counter() - t2) + (t2 - t1)

            if not torch.isfinite(all_views).all():
                raise ValueError("The Phase 3 ZIP-FPN counter produced a nonfinite calibration estimate.")

            orig_list = orig_counts.cpu().tolist()
            all_cpu = all_views.cpu().tolist()
            pi0_cpu = pi0.detach().cpu()
            lam0_cpu = lam0.detach().cpu()
            exp0_cpu = exp0.detach().cpu()
            for i, (row, orig, (lap_v, exp_c)) in enumerate(zip(batch, orig_list, qual)):
                vals = [all_cpu[v][i] for v in range(len(views))]
                tta_mean, tta_std, tta_cv = relative_spread(vals, orig)
                u = zip_map_uncertainty(pi0_cpu[i], lam0_cpu[i], exp0_cpu[i])
                rows.append(
                    {
                        "filename": row["filename"],
                        "group_id": row["group_id"],
                        "capture_group": row["capture_group"],
                        "reference_count": int(row["reference_count"]),
                        "original_count": orig,
                        "tta_mean": tta_mean,
                        "tta_std": tta_std,
                        "tta_cv": tta_cv,
                        "zip_cv": u["zip_cv"],
                        "zip_occ_entropy": u["zip_occ_entropy"],
                        "laplacian_var": lap_v,
                        "exposure_clipped": exp_c,
                        "spatial_entropy": u["spatial_entropy"],
                        "diffuse_fraction": u["diffuse_fraction"],
                    }
                )

    timings = {
        "plates": len(rows),
        "single_view_seconds": single_seconds,
        "six_view_seconds": six_view_seconds,
        "quality_feature_seconds": quality_seconds,
        "extra_tta_seconds": max(0.0, six_view_seconds - single_seconds),
        "single_view_ms_per_plate": 1000.0 * single_seconds / len(rows),
        "six_view_ms_per_plate": 1000.0 * six_view_seconds / len(rows),
    }
    return rows, timings


def run_colab(my_drive, source_hashes):
    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import PIL
    import torch
    import torchvision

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
    probe = runs / f"calibration-v3-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "calibration-v3-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)

    selected, _, plan = frozen_inputs(inputs)
    stage = runs / "agar-development-v1"
    stage_receipt = stage / "complete.json"
    if sha_record(stage_receipt)["sha256"] != STAGE_RECEIPT_SHA:
        raise ValueError("The verified AGAR staging receipt is missing or differs from the frozen input.")
    receipt = read_json(stage_receipt)
    if (
        receipt["status"] != "staged_verified"
        or receipt["manifest"] != plan["manifest"]
        or receipt["staged_images"] != len(selected)
    ):
        raise ValueError("The staged inventory and frozen manifest disagree.")

    counter_path = runs / ZIP_V3_RUN_DIR / ZIP_V3_COUNTER_FILE
    if not counter_path.is_file() or sha_record(counter_path)["sha256"] != ZIP_V3_COUNTER_SHA:
        raise ValueError("Pinned zip_resnet34_fpn_v3 checkpoint is missing or failed SHA-256 verification.")

    with (inputs / "split-manifest.csv").open(encoding="utf-8", newline="") as source:
        cal_records = sorted(
            (row for row in csv.DictReader(source) if row["role"] == "agar_calibration"),
            key=lambda row: row["filename"],
        )
    if len(cal_records) != ROLE_COUNTS["agar_calibration"]:
        raise ValueError(f"Expected {ROLE_COUNTS['agar_calibration']} calibration plates, found {len(cal_records)}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    identity = {
        "config": CALIBRATION_V3_CONFIG,
        "sources": source_hashes,
        "split_receipt": FROZEN_RECEIPT_SHA,
        "staging_receipt": STAGE_RECEIPT_SHA,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }

    job = runs / "agar-calibration-v3"
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The Phase 3 calibration folder did not appear in Drive.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The calibration directory must have restricted access.")

    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"calibration_v3_verified: {job.name}. Existing artifacts passed read-back.")
        return

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    model = build_zip_fpn_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(counter_path, map_location=device, weights_only=True))

    print(f"Scoring {len(cal_records)} AGAR calibration plates with zip_resnet34_fpn_v3 on {identity['device']}...", flush=True)
    raw_rows, timings = score_calibration_v3(model, cal_records, stage, selected, device)
    bundle, enriched_rows = calibrate_rules_v3(raw_rows)
    bundle["protocol"] = identity
    bundle["timings"] = timings

    publish(
        api,
        target["id"],
        job,
        "complete",
        identity,
        {
            "calibration.csv": lambda p: write_predictions(p, enriched_rows),
            "bundle.json": lambda p: save_json(p, bundle),
        },
        1,
    )
    summary = {
        "overall": bundle["overall"],
        "selected_main_cheap_comparator": bundle["selected_main_cheap_comparator"],
        "primary_10pct_accepted_large_error_rate": {
            name: round(info["primary"]["accepted_large_error_rate"], 4)
            for name, info in bundle["rules"].items()
        },
        "primary_10pct_large_error_recall": {
            name: (
                round(info["primary"]["large_error_recall"], 4)
                if info["primary"]["large_error_recall"] is not None
                else None
            )
            for name, info in bundle["rules"].items()
        },
        "auroc": {
            name: (round(info["auroc"], 4) if info["auroc"] is not None else None)
            for name, info in bundle["rules"].items()
        },
        "timings": timings,
    }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"calibration_v3_verified: {job.name}. Review bundle before locking v0.3.0-protocol.", flush=True)

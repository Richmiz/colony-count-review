"""Calibrate review-ranking rules and freeze source thresholds on AGAR calibration."""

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
from statistics import mean
from uuid import uuid4

from agar_checkpoint import publish, runs_child, verify_receipt
from stage_agar_development import (
    FROZEN_RECEIPT_SHA, ROLE_COUNTS, frozen_inputs, read_json, restricted_runs,
    save_json, sha_record, verify_remote,
)
from train_agar_baseline import CONFIG, STAGE_RECEIPT_SHA, write_predictions

LOCATION_RUN_DIR = "agar-location-v1"
LOCATION_COUNTER_FILE = "complete-5bd03f793fbe424dbe6f13a3d3c0515a-counter.pt"
LOCATION_COUNTER_SHA = "0088e78e89fce546c0be6d1643338f262a6263609a0c9d7656c09fcec4c09a08"

CALIBRATION_CONFIG = {
    "stage": "stage4c_calibration",
    "role": "agar_calibration",
    "expected_images": ROLE_COUNTS["agar_calibration"],
    "counter_architecture": "location_cnn_v1",
    "counter_file": LOCATION_COUNTER_FILE,
    "counter_sha256": LOCATION_COUNTER_SHA,
    "primary_count": "original_single_view",
    "image_size": CONFIG["image_size"],
    "batch_size": CONFIG["batch_size"],
    "review_fraction": CONFIG["review_fraction"],
    "curve_fractions": [0.05, 0.10, 0.15, 0.20, 0.30],
    "large_error": dict(CONFIG["large_error"]),
    "tie_breaker": "ascending filename",
    "calibration_features": ["log1p_original_count", "log1p_view_std"],
    "calibration_penalty": CONFIG["calibration_penalty"],
    "cv_folds": 5,
    "seed": CONFIG["seed"],
}

CHEAP_COMPARATORS = (
    "predicted_count",
    "image_blur",
    "image_exposure",
    "image_quality",
    "spatial_entropy",
)


def is_large_error(predicted, reference):
    minimum = max(
        float(CALIBRATION_CONFIG["large_error"]["minimum_absolute"]),
        float(CALIBRATION_CONFIG["large_error"]["minimum_fraction"]) * float(reference),
    )
    return abs(float(predicted) - float(reference)) >= minimum


def plate_quality_features(rgb):
    """Compute central-ellipse blur (Laplacian variance) and exposure clipping."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    inside = ((x - (w - 1) / 2) / (0.46 * w)) ** 2 + ((y - (h - 1) / 2) / (0.46 * h)) ** 2 <= 1
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = gray[inside]
    lap_var = float(lap[inside].var()) if vals.size else 0.0
    clipped = float(((vals <= 5) | (vals >= 250)).mean()) if vals.size else 0.0
    return lap_var, clipped


def spatial_map_entropy(rate_map):
    """Shannon entropy of the normalized spatial rate distribution."""
    total = float(rate_map.sum())
    if total <= 1e-12:
        return 0.0
    probs = rate_map / total
    positive = probs[probs > 1e-12]
    return float(-(positive * positive.log()).sum().item()) if hasattr(positive, "log") else float(
        -sum(p * math.log(p) for p in positive)
    )


def _standardize(rows_x, stats=None):
    n = len(rows_x)
    d = len(rows_x[0])
    if stats is None:
        means = [sum(r[j] for r in rows_x) / n for j in range(d)]
        stds = []
        for j in range(d):
            var = sum((r[j] - means[j]) ** 2 for r in rows_x) / n
            stds.append(math.sqrt(var) if var > 1e-16 else 1.0)
        stats = {"mean": means, "std": stds}
    means, stds = stats["mean"], stats["std"]
    scaled = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in rows_x]
    return scaled, stats


def _sigmoid(z):
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _solve_linear(a, b):
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        denom = m[col][col]
        if abs(denom) < 1e-12:
            raise ValueError("Singular linear system during logistic calibration.")
        for r in range(col + 1, n):
            factor = m[r][col] / denom
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def fit_logistic_l2(rows_x, labels, penalty=0.01, max_iter=50):
    """Fit L2-regularized logistic regression (intercept unpenalized) via Newton-Raphson."""
    if not rows_x or len(rows_x) != len(labels):
        raise ValueError("Feature matrix and labels must have the same nonzero length.")
    scaled, stats = _standardize(rows_x)
    n = len(scaled)
    d = len(scaled[0])
    y = [1.0 if v else 0.0 for v in labels]
    pos = sum(y)
    if pos == 0 or pos == n:
        intercept = 10.0 if pos == n else -10.0
        return {"mean": stats["mean"], "std": stats["std"], "weights": [0.0] * d, "intercept": intercept}
    # Parameter vector: [intercept, w_0, ..., w_{d-1}]
    beta = [math.log(pos / (n - pos))] + [0.0] * d
    for _ in range(max_iter):
        grad = [0.0] * (d + 1)
        hess = [[0.0] * (d + 1) for _ in range(d + 1)]
        for xi, yi in zip(scaled, y):
            feats = [1.0] + xi
            p = _sigmoid(sum(b * f for b, f in zip(beta, feats)))
            w = max(p * (1.0 - p), 1e-9)
            diff = p - yi
            for j in range(d + 1):
                grad[j] += diff * feats[j]
                for k in range(d + 1):
                    hess[j][k] += w * feats[j] * feats[k]
        for j in range(1, d + 1):
            grad[j] += penalty * beta[j]
            hess[j][j] += penalty
        hess[0][0] += 1e-9
        step = _solve_linear(hess, grad)
        beta = [b - s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return {"mean": stats["mean"], "std": stats["std"], "weights": beta[1:], "intercept": beta[0]}


def predict_logistic_scores(rows_x, model):
    """Return calibrated probabilities for each row."""
    scaled, _ = _standardize(rows_x, {"mean": model["mean"], "std": model["std"]})
    weights, intercept = model["weights"], model["intercept"]
    return [_sigmoid(intercept + sum(w * f for w, f in zip(weights, xi))) for xi in scaled]


def group_folds(rows, k=5):
    """Assign rows to k deterministic group-disjoint folds."""
    by_group = defaultdict(list)
    for idx, row in enumerate(rows):
        by_group[row["group_id"]].append(idx)
    ordered = sorted(by_group.items(), key=lambda item: (-len(item[1]), item[0]))
    folds = [[] for _ in range(min(k, len(ordered)))]
    for _, indices in ordered:
        target = min(range(len(folds)), key=lambda f: (len(folds[f]), f))
        folds[target].extend(indices)
    assignment = [0] * len(rows)
    for fold_idx, indices in enumerate(folds):
        for idx in indices:
            assignment[idx] = fold_idx
    return assignment


def evaluate_rule(rows, scores, fraction):
    """Rank plates by (-score, ascending filename) and evaluate accepted large-error rate."""
    n = len(rows)
    budget = int(n * fraction)
    order = sorted(range(n), key=lambda i: (-float(scores[i]), rows[i]["filename"]))
    referred_idx = set(order[:budget])
    total_large = sum(1 for r in rows if r["is_large_error"])
    referred_large = sum(1 for i in referred_idx if rows[i]["is_large_error"])
    accepted_n = n - budget
    accepted_large = total_large - referred_large
    cutoff = float(scores[order[budget - 1]]) if budget > 0 else None
    cutoff_referred = sum(1 for s in scores if cutoff is not None and float(s) >= cutoff)
    return {
        "n": n,
        "review_fraction": fraction,
        "budget": budget,
        "accepted_n": accepted_n,
        "total_large_errors": total_large,
        "referred_large_errors": referred_large,
        "accepted_large_errors": accepted_large,
        "accepted_large_error_rate": (accepted_large / accepted_n) if accepted_n else 0.0,
        "large_error_recall": (referred_large / total_large) if total_large else None,
        "cutoff_threshold": cutoff,
        "cutoff_referred_count": cutoff_referred,
        "cutoff_referred_fraction": cutoff_referred / n if n else 0.0,
    }


def _count_band_stats(rows, count_key):
    bands = [("empty", 0, 1), ("1-20", 1, 21), ("21-99", 21, 100), ("100+", 100, float("inf"))]
    out = {}
    for name, lo, hi in bands:
        group = [r for r in rows if lo <= r["reference_count"] < hi]
        if not group:
            out[name] = {"n": 0}
            continue
        errors = [abs(r[count_key] - r["reference_count"]) for r in group]
        large = sum(1 for r in group if is_large_error(r[count_key], r["reference_count"]))
        out[name] = {"n": len(group), "mae": mean(errors), "large_errors": large,
                     "large_error_rate": large / len(group)}
    return out


def calibrate_rules(raw_rows, *, penalty=None, cv_folds=None, seed=None):
    """Compare review rules on AGAR calibration, select main cheap comparator, and freeze cutoffs."""
    penalty = CALIBRATION_CONFIG["calibration_penalty"] if penalty is None else penalty
    cv_folds = CALIBRATION_CONFIG["cv_folds"] if cv_folds is None else cv_folds
    seed = CALIBRATION_CONFIG["seed"] if seed is None else seed
    primary_fraction = CALIBRATION_CONFIG["review_fraction"]
    curve_fractions = CALIBRATION_CONFIG["curve_fractions"]

    rows = []
    for r in sorted(raw_rows, key=lambda item: item["filename"]):
        entry = dict(r)
        entry["reference_count"] = int(entry["reference_count"])
        entry["original_count"] = float(entry["original_count"])
        entry["four_view_mean"] = float(entry["four_view_mean"])
        entry["view_std"] = float(entry["view_std"])
        entry["laplacian_var"] = float(entry["laplacian_var"])
        entry["exposure_clipped"] = float(entry["exposure_clipped"])
        entry["spatial_entropy"] = float(entry["spatial_entropy"])
        entry["abs_error"] = abs(entry["original_count"] - entry["reference_count"])
        entry["is_large_error"] = is_large_error(entry["original_count"], entry["reference_count"])
        rows.append(entry)

    n = len(rows)
    if n == 0:
        raise ValueError("Calibration requires at least one plate.")

    x_stab = [[math.log1p(max(0.0, r["original_count"])), math.log1p(max(0.0, r["view_std"]))] for r in rows]
    y_large = [r["is_large_error"] for r in rows]
    blur_scores = [-math.log1p(max(0.0, r["laplacian_var"])) for r in rows]
    exposure_scores = [r["exposure_clipped"] for r in rows]
    x_qual = [[b, e] for b, e in zip(blur_scores, exposure_scores)]

    # Group-aware out-of-fold evaluation for fitted/standardized rules to avoid in-sample optimism.
    folds = group_folds(rows, k=cv_folds)
    unique_folds = sorted(set(folds))
    oof_stability_scaled = [0.0] * n
    oof_image_quality = [0.0] * n
    for fold in unique_folds:
        train_idx = [i for i, f in enumerate(folds) if f != fold]
        val_idx = [i for i, f in enumerate(folds) if f == fold]
        if not train_idx:
            train_idx = val_idx
        fold_model = fit_logistic_l2([x_stab[i] for i in train_idx], [y_large[i] for i in train_idx], penalty=penalty)
        fold_preds = predict_logistic_scores([x_stab[i] for i in val_idx], fold_model)
        for idx, val in zip(val_idx, fold_preds):
            oof_stability_scaled[idx] = val
        _, q_stats = _standardize([x_qual[i] for i in train_idx])
        q_val, _ = _standardize([x_qual[i] for i in val_idx], q_stats)
        for idx, zpair in zip(val_idx, q_val):
            oof_image_quality[idx] = zpair[0] + zpair[1]

    # Full-calibration frozen parameters for external transfer (Stage 5).
    frozen_stability_model = fit_logistic_l2(x_stab, y_large, penalty=penalty)
    full_stability_scaled = predict_logistic_scores(x_stab, frozen_stability_model)
    full_q_scaled, frozen_quality_stats = _standardize(x_qual)
    full_image_quality = [z[0] + z[1] for z in full_q_scaled]

    rng = random.Random(seed)
    random_scores = [rng.random() for _ in range(n)]

    eval_scores = {
        "stability_raw": [math.log1p(max(0.0, r["view_std"])) for r in rows],
        "stability_scaled": oof_stability_scaled,
        "predicted_count": [math.log1p(max(0.0, r["original_count"])) for r in rows],
        "image_blur": blur_scores,
        "image_exposure": exposure_scores,
        "image_quality": oof_image_quality,
        "spatial_entropy": [r["spatial_entropy"] for r in rows],
        "random_review": random_scores,
    }
    transfer_scores = dict(eval_scores)
    transfer_scores["stability_scaled"] = full_stability_scaled
    transfer_scores["image_quality"] = full_image_quality

    for i, row in enumerate(rows):
        for name, vals in eval_scores.items():
            row[f"score_{name}"] = vals[i]

    rules_report = {}
    frozen_thresholds = {}
    for name, vals in eval_scores.items():
        primary = evaluate_rule(rows, vals, primary_fraction)
        curve = {f"{int(round(f * 100))}%": evaluate_rule(rows, vals, f) for f in curve_fractions}
        transfer = evaluate_rule(rows, transfer_scores[name], primary_fraction)
        rules_report[name] = {
            "primary": primary,
            "curve": curve,
            "evaluation_mode": "group_oof_cv" if name in {"stability_scaled", "image_quality"} else "direct",
        }
        frozen_thresholds[name] = {
            "threshold": transfer["cutoff_threshold"],
            "calibration_referred_count": transfer["cutoff_referred_count"],
            "calibration_referred_fraction": transfer["cutoff_referred_fraction"],
        }

    total_large = sum(1 for r in rows if r["is_large_error"])
    rules_report["no_review"] = {
        "primary": {
            "n": n, "review_fraction": 0.0, "budget": 0, "accepted_n": n,
            "total_large_errors": total_large, "referred_large_errors": 0,
            "accepted_large_errors": total_large,
            "accepted_large_error_rate": total_large / n,
            "large_error_recall": 0.0 if total_large else None,
        },
        "evaluation_mode": "reference",
    }

    main_cheap = min(
        CHEAP_COMPARATORS,
        key=lambda name: (
            rules_report[name]["primary"]["accepted_large_error_rate"],
            -(rules_report[name]["primary"]["large_error_recall"] or 0.0),
            name,
        ),
    )

    bundle = {
        "config": CALIBRATION_CONFIG,
        "overall": {
            "n": n,
            "unique_groups": len({r["group_id"] for r in rows}),
            "original_count_mae": mean(r["abs_error"] for r in rows),
            "four_view_mean_mae": mean(abs(r["four_view_mean"] - r["reference_count"]) for r in rows),
            "large_errors": total_large,
            "large_error_rate": total_large / n,
            "by_reference_count": _count_band_stats(rows, "original_count"),
            "by_reference_count_four_view": _count_band_stats(rows, "four_view_mean"),
        },
        "selected_main_cheap_comparator": main_cheap,
        "rules": rules_report,
        "frozen_parameters": {
            "stability_scaled_logistic": frozen_stability_model,
            "image_quality_standardization": frozen_quality_stats,
            "source_thresholds_at_primary_fraction": frozen_thresholds,
        },
    }
    return bundle, rows


def score_calibration_split(model, records, stage_dir, selected_hashes, device):
    """Run single-view and four-view inference + image quality features on AGAR calibration."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    model.eval()
    rows = []
    single_seconds = 0.0
    four_view_seconds = 0.0
    quality_seconds = 0.0

    batch_size = CALIBRATION_CONFIG["batch_size"]
    size = (CALIBRATION_CONFIG["image_size"],) * 2

    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            batch = records[offset:offset + batch_size]
            rgb_list = []
            for row in batch:
                name = row["filename"]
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
            x = torch.from_numpy(stacked).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
            x = x.div_(127.5).sub_(1.0)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            rates0 = model.rates(x)
            orig_counts = rates0.sum((1, 2))
            if device.type == "cuda":
                torch.cuda.synchronize()
            single_seconds += time.perf_counter() - t1

            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            flips = [
                model(view).flatten().expm1().clamp(min=0)
                for view in (x.flip((-1,)), x.flip((-2,)), x.flip((-1, -2)))
            ]
            all_views = torch.stack([orig_counts.clamp(min=0), *flips])
            if device.type == "cuda":
                torch.cuda.synchronize()
            four_view_seconds += (time.perf_counter() - t2) + (t2 - t1)

            if not torch.isfinite(all_views).all():
                raise ValueError("The counter produced a nonfinite calibration estimate.")

            orig_list = orig_counts.clamp(min=0).cpu().tolist()
            mean_list = all_views.mean(0).cpu().tolist()
            std_list = all_views.std(0, unbiased=False).cpu().tolist()
            ent_list = [spatial_map_entropy(rates0[i].detach().cpu()) for i in range(len(batch))]

            for row, orig, mean_c, std_c, (lap_v, exp_c), ent in zip(
                batch, orig_list, mean_list, std_list, qual, ent_list
            ):
                rows.append({
                    "filename": row["filename"],
                    "group_id": row["group_id"],
                    "capture_group": row["capture_group"],
                    "reference_count": int(row["reference_count"]),
                    "original_count": orig,
                    "four_view_mean": mean_c,
                    "view_std": std_c,
                    "laplacian_var": lap_v,
                    "exposure_clipped": exp_c,
                    "spatial_entropy": ent,
                })

    timings = {
        "plates": len(rows),
        "single_view_seconds": single_seconds,
        "four_view_seconds": four_view_seconds,
        "quality_feature_seconds": quality_seconds,
        "extra_stability_seconds": max(0.0, four_view_seconds - single_seconds),
        "single_view_ms_per_plate": 1000.0 * single_seconds / len(rows),
        "four_view_ms_per_plate": 1000.0 * four_view_seconds / len(rows),
    }
    return rows, timings


def run_colab(my_drive, source_hashes):
    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import PIL
    import torch
    import agar_location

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
    probe = runs / f"calibration-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "calibration-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)

    selected, _, plan = frozen_inputs(inputs)
    stage = runs / "agar-development-v1"
    stage_receipt = stage / "complete.json"
    if sha_record(stage_receipt)["sha256"] != STAGE_RECEIPT_SHA:
        raise ValueError("The verified AGAR staging receipt is missing or differs from the frozen input.")
    receipt = read_json(stage_receipt)
    if (receipt["status"] != "staged_verified" or receipt["manifest"] != plan["manifest"]
            or receipt["staged_images"] != len(selected)):
        raise ValueError("The staged inventory and frozen manifest disagree.")

    counter_path = runs / LOCATION_RUN_DIR / LOCATION_COUNTER_FILE
    if not counter_path.is_file() or sha_record(counter_path)["sha256"] != LOCATION_COUNTER_SHA:
        raise ValueError("Pinned location_cnn_v1 counter checkpoint is missing or failed SHA-256 verification.")

    with (inputs / "split-manifest.csv").open(encoding="utf-8", newline="") as source:
        cal_records = sorted(
            (row for row in csv.DictReader(source) if row["role"] == "agar_calibration"),
            key=lambda row: row["filename"],
        )
    if len(cal_records) != ROLE_COUNTS["agar_calibration"]:
        raise ValueError(f"Expected {ROLE_COUNTS['agar_calibration']} calibration plates, found {len(cal_records)}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    identity = {
        "config": CALIBRATION_CONFIG,
        "sources": source_hashes,
        "split_receipt": FROZEN_RECEIPT_SHA,
        "staging_receipt": STAGE_RECEIPT_SHA,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }

    job = runs / "agar-calibration-v1"
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The calibration folder did not appear in the verified Drive destination.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The calibration directory must have restricted access.")

    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"calibration_verified: {job.name}. Existing artifacts passed read-back.")
        return

    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    model = agar_location.LocationCounter().to(device)
    model.load_state_dict(torch.load(counter_path, map_location=device, weights_only=True))

    print(f"Scoring {len(cal_records)} AGAR calibration plates on {identity['device']}...", flush=True)
    raw_rows, timings = score_calibration_split(model, cal_records, stage, selected, device)
    bundle, enriched_rows = calibrate_rules(raw_rows)
    bundle["protocol"] = identity
    bundle["timings"] = timings

    publish(api, target["id"], job, "complete", identity, {
        "calibration.csv": lambda p: write_predictions(p, enriched_rows),
        "bundle.json": lambda p: save_json(p, bundle),
    }, 1)
    summary = {
        "overall": bundle["overall"],
        "selected_main_cheap_comparator": bundle["selected_main_cheap_comparator"],
        "primary_10pct_accepted_large_error_rate": {
            name: round(info["primary"]["accepted_large_error_rate"], 4)
            for name, info in bundle["rules"].items()
        },
        "primary_10pct_large_error_recall": {
            name: (round(info["primary"]["large_error_recall"], 4)
                   if info["primary"]["large_error_recall"] is not None else None)
            for name, info in bundle["rules"].items()
        },
        "timings": timings,
    }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"calibration_verified: {job.name}. Review bundle before locking v0.1.0-protocol.", flush=True)

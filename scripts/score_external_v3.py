"""Phase 3 (v0.3.0): Score ADBC, Du, petiteFinder yeast, and sealed Rodrigues (n=913) under v0.3.0-protocol.

Evaluates Zero-Inflated Poisson Spatial FPN (zip_resnet34_fpn_v3), analytical single-pass
ZIP uncertainty (zip_occ_entropy, zip_cv, diffuse_fraction), 6-view photometric TTA,
unlabeled empirical-CDF rank fusion, and Unlabeled Conformal Quantile Recalibration (U-CQR).
"""

import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from agar_checkpoint import artifact, publish, runs_child, verify_receipt
from agar_fpn_v2 import SIDE, photometric_tta_tensors, relative_spread
from agar_zip_fpn_v3 import build_zip_fpn_model, zip_map_uncertainty
from audit_dataset_images import DU_FILES, IMAGE_TYPES, fetch_large
from audit_dataset_metadata import FIGSHARE, download
from calibrate_agar_review import (
    evaluate_rule,
    is_large_error,
    plate_quality_features,
    predict_logistic_scores,
)
from calibrate_agar_v3 import ZIP_V3_RUN_DIR
from score_external_cohorts import _band_breakdown, _percentile_ci, evaluate_frozen_threshold
from stage_agar_development import (
    read_json,
    restricted_runs,
    save_json,
    sha_record,
    verify_remote,
)
from train_agar_baseline import write_predictions
from ucqr import aurc, binary_auroc, evaluate_ucqr_cohort, unlabeled_cdf_fuse

CALIBRATION_V3_RUN_DIR = "agar-calibration-v3"
EXTERNAL_V3_RUN_DIR = "external-eval-v0.3.0"
PROTOCOL_V3_REL_PATH = Path("configs") / "protocol-v0.3.0.json"

RULE_ORDER_V3 = (
    "zip_occ_entropy",
    "zip_cv",
    "diffuse_fraction",
    "tta_cv",
    "tta_std",
    "tta_scaled",
    "zip_tta_fused",
    "diffuse_tta_fused",
    "image_exposure",
    "spatial_entropy",
    "predicted_count",
    "image_blur",
    "image_quality",
    "random_review",
)


def csv_manifest_sha256_matches(path, expected_sha256):
    """Verify a git-tracked RFC-4180 CSV manifest across Windows (CRLF) and Linux (LF) checkouts."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected_sha256:
        return True
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(crlf).hexdigest() == expected_sha256


def load_protocol_v3(protocol_path=None):
    if protocol_path is None:
        protocol_path = Path(__file__).resolve().parents[1] / PROTOCOL_V3_REL_PATH
    protocol = read_json(protocol_path)
    if protocol.get("protocol_version") != "v0.3.0-protocol":
        raise ValueError("Unexpected Phase 3 protocol version.")
    return protocol, sha_record(protocol_path)


def verify_bundle_matches_protocol_v3(protocol, bundle):
    """Ensure the verified Drive calibration v3 bundle matches configs/protocol-v0.3.0.json."""
    if bundle.get("selected_main_cheap_comparator") != protocol["evaluation"]["selected_main_cheap_comparator"]:
        raise ValueError("Calibration v3 bundle main cheap comparator disagrees with locked protocol.")
    b_fp = bundle["frozen_parameters"]
    p_fp = protocol["frozen_parameters"]
    for key in ("mean", "std", "weights", "intercept"):
        if b_fp["tta_scaled_logistic"][key] != p_fp["tta_scaled_logistic"][key]:
            raise ValueError(f"Phase 3 logistic parameter mismatch for {key}.")
    for key in ("mean", "std"):
        if b_fp["image_quality_standardization"][key] != p_fp["image_quality_standardization"][key]:
            raise ValueError(f"Phase 3 image quality standardization mismatch for {key}.")
    for rule, expected in p_fp["source_thresholds_at_primary_fraction"].items():
        actual = b_fp["source_thresholds_at_primary_fraction"][rule]["threshold"]
        if actual != expected:
            raise ValueError(f"Phase 3 frozen threshold mismatch for {rule}.")


def load_source_calibration_reference(cal_csv_path):
    """Extract frozen AGAR calibration score distributions for zero-leakage source CDF fusion."""
    with Path(cal_csv_path).open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    if not rows:
        raise ValueError("Calibration CSV is empty.")
    return {
        "zip_cv": [float(r["zip_cv"]) for r in rows],
        "zip_occ_entropy": [float(r["zip_occ_entropy"]) for r in rows],
        "diffuse_fraction": [float(r["diffuse_fraction"]) for r in rows],
        "tta_cv": [float(r["tta_cv"]) for r in rows],
    }


def compute_frozen_scores_v3(raw_rows, protocol, source_cal_ref):
    """Apply frozen AGAR v3 calibration parameters to external plates without refitting."""
    fp = protocol["frozen_parameters"]
    seed = int(protocol["evaluation"]["random_review_seed"])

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
        entry["signed_error"] = entry["original_count"] - entry["reference_count"]
        entry["abs_error"] = abs(entry["signed_error"])
        entry["is_large_error"] = is_large_error(entry["original_count"], entry["reference_count"])
        rows.append(entry)

    n = len(rows)
    if n == 0:
        raise ValueError("External cohort has zero plates.")

    x_tta = [[math.log1p(max(0.0, r["original_count"])), math.log1p(max(0.0, r["tta_cv"]))] for r in rows]
    blur_scores = [-math.log1p(max(0.0, r["laplacian_var"])) for r in rows]
    exposure_scores = [r["exposure_clipped"] for r in rows]
    q_mean = fp["image_quality_standardization"]["mean"]
    q_std = fp["image_quality_standardization"]["std"]
    quality_scores = [
        (b - q_mean[0]) / q_std[0] + (e - q_mean[1]) / q_std[1]
        for b, e in zip(blur_scores, exposure_scores)
    ]

    raw_zip_cv = [r["zip_cv"] for r in rows]
    raw_zip_occ = [r["zip_occ_entropy"] for r in rows]
    raw_diffuse = [r["diffuse_fraction"] for r in rows]
    raw_tta_cv = [r["tta_cv"] for r in rows]

    # Source-frozen empirical CDF fusion (strictly zero target information)
    _, zip_tta_fused = unlabeled_cdf_fuse(
        source_cal_ref,
        {"zip_cv": raw_zip_cv, "tta_cv": raw_tta_cv},
        ["zip_cv", "tta_cv"],
    )
    _, diffuse_tta_fused = unlabeled_cdf_fuse(
        source_cal_ref,
        {"diffuse_fraction": raw_diffuse, "tta_cv": raw_tta_cv},
        ["diffuse_fraction", "tta_cv"],
    )

    rng = random.Random(seed)
    random_scores = [rng.random() for _ in range(n)]

    scores = {
        "zip_occ_entropy": raw_zip_occ,
        "zip_cv": raw_zip_cv,
        "diffuse_fraction": raw_diffuse,
        "tta_cv": raw_tta_cv,
        "tta_std": [math.log1p(max(0.0, r["tta_std"])) for r in rows],
        "tta_scaled": predict_logistic_scores(x_tta, fp["tta_scaled_logistic"]),
        "zip_tta_fused": zip_tta_fused,
        "diffuse_tta_fused": diffuse_tta_fused,
        "predicted_count": [math.log1p(max(0.0, r["original_count"])) for r in rows],
        "image_blur": blur_scores,
        "image_exposure": exposure_scores,
        "image_quality": quality_scores,
        "spatial_entropy": [r["spatial_entropy"] for r in rows],
        "random_review": random_scores,
    }
    return rows, scores


def cluster_bootstrap_v3(rows, scores, protocol, *, resamples=None, seed=None):
    """Paired cluster bootstrap over group_id for Phase 3 matched-10% and frozen-threshold metrics."""
    eval_cfg = protocol["evaluation"]
    resamples = int(eval_cfg["bootstrap_resamples"] if resamples is None else resamples)
    seed = int(eval_cfg["bootstrap_seed"] if seed is None else seed)
    fraction = float(eval_cfg["review_fraction"])
    main_cheap = eval_cfg["selected_main_cheap_comparator"]
    thresholds = protocol["frozen_parameters"]["source_thresholds_at_primary_fraction"]

    by_group = defaultdict(list)
    for idx, row in enumerate(rows):
        by_group[row["group_id"]].append(idx)
    clusters = [by_group[gid] for gid in sorted(by_group)]
    k = len(clusters)

    filenames = [r["filename"] for r in rows]
    is_large = [bool(r["is_large_error"]) for r in rows]
    neg_scores = {rule: [-float(s) for s in scores[rule]] for rule in RULE_ORDER_V3}
    raw_scores = {rule: [float(s) for s in scores[rule]] for rule in RULE_ORDER_V3}

    matched_rate = {rule: [] for rule in RULE_ORDER_V3}
    matched_recall = {rule: [] for rule in RULE_ORDER_V3}
    diff_rate_vs_cheap = {rule: [] for rule in RULE_ORDER_V3 if rule != main_cheap}
    diff_recall_vs_cheap = {rule: [] for rule in RULE_ORDER_V3 if rule != main_cheap}
    frozen_frac = {rule: [] for rule in RULE_ORDER_V3}
    frozen_rate = {rule: [] for rule in RULE_ORDER_V3}
    frozen_recall = {rule: [] for rule in RULE_ORDER_V3}

    rng = random.Random(seed)
    for _ in range(resamples):
        sample = []
        for _ in range(k):
            sample.extend(clusters[rng.randrange(k)])
        m = len(sample)
        budget = int(m * fraction)
        acc_n = m - budget
        tot_large = sum(1 for i in sample if is_large[i])

        cur_rate = {}
        cur_recall = {}
        for rule in RULE_ORDER_V3:
            ns = neg_scores[rule]
            ranked = sorted(range(m), key=lambda pos: (ns[sample[pos]], filenames[sample[pos]], pos))
            ref_large = sum(1 for pos in ranked[:budget] if is_large[sample[pos]])
            acc_large = tot_large - ref_large
            rate = (acc_large / acc_n) if acc_n > 0 else None
            rec = (ref_large / tot_large) if tot_large > 0 else None
            cur_rate[rule] = rate
            cur_recall[rule] = rec
            matched_rate[rule].append(rate)
            matched_recall[rule].append(rec)

            th = float(thresholds[rule])
            rs = raw_scores[rule]
            f_ref = 0
            f_ref_large = 0
            for idx in sample:
                if rs[idx] >= th:
                    f_ref += 1
                    if is_large[idx]:
                        f_ref_large += 1
            f_acc = m - f_ref
            frozen_frac[rule].append(f_ref / m)
            frozen_rate[rule].append(((tot_large - f_ref_large) / f_acc) if f_acc > 0 else None)
            frozen_recall[rule].append((f_ref_large / tot_large) if tot_large > 0 else None)

        base_rate = cur_rate[main_cheap]
        base_rec = cur_recall[main_cheap]
        for rule in RULE_ORDER_V3:
            if rule == main_cheap:
                continue
            diff_rate_vs_cheap[rule].append(
                (cur_rate[rule] - base_rate) if (cur_rate[rule] is not None and base_rate is not None) else None
            )
            diff_recall_vs_cheap[rule].append(
                (cur_recall[rule] - base_rec) if (cur_recall[rule] is not None and base_rec is not None) else None
            )

    return {
        "resamples": resamples,
        "seed": seed,
        "clusters": k,
        "matched_primary_rate_ci95": {r: _percentile_ci(matched_rate[r]) for r in RULE_ORDER_V3},
        "matched_primary_recall_ci95": {r: _percentile_ci(matched_recall[r]) for r in RULE_ORDER_V3},
        "paired_diff_rate_vs_main_cheap_ci95": {r: _percentile_ci(diff_rate_vs_cheap[r]) for r in diff_rate_vs_cheap},
        "paired_diff_recall_vs_main_cheap_ci95": {r: _percentile_ci(diff_recall_vs_cheap[r]) for r in diff_recall_vs_cheap},
        "frozen_review_fraction_ci95": {r: _percentile_ci(frozen_frac[r]) for r in RULE_ORDER_V3},
        "frozen_accepted_rate_ci95": {r: _percentile_ci(frozen_rate[r]) for r in RULE_ORDER_V3},
        "frozen_recall_ci95": {r: _percentile_ci(frozen_recall[r]) for r in RULE_ORDER_V3},
    }


def evaluate_cohort_v3(cohort_name, raw_rows, protocol, source_cal_ref, *, bootstrap_resamples=None, ucqr_trials=None):
    """Run complete Phase 3 matched-fraction, AUROC/AURC, frozen transfer, U-CQR, and bootstrap evaluation."""
    eval_cfg = protocol["evaluation"]
    primary_fraction = float(eval_cfg["review_fraction"])
    curve_fractions = [float(f) for f in eval_cfg["curve_fractions"]]
    main_cheap = eval_cfg["selected_main_cheap_comparator"]
    thresholds = protocol["frozen_parameters"]["source_thresholds_at_primary_fraction"]

    rows, scores = compute_frozen_scores_v3(raw_rows, protocol, source_cal_ref)
    n = len(rows)
    y_large = [bool(r["is_large_error"]) for r in rows]
    filenames = [r["filename"] for r in rows]
    total_large = sum(1 for y in y_large if y)
    abs_errors = [r["abs_error"] for r in rows]
    signed_errors = [r["signed_error"] for r in rows]

    matched_rules = {}
    frozen_rules = {}
    referred_10_sets = {}
    for rule in RULE_ORDER_V3:
        s = scores[rule]
        primary = evaluate_rule(rows, s, primary_fraction)
        curve = {f"{int(round(f * 100))}%": evaluate_rule(rows, s, f) for f in curve_fractions}
        matched_rules[rule] = {
            "primary": primary,
            "curve": curve,
            "auroc": binary_auroc(s, y_large),
            "aurc": aurc(s, y_large, filenames=filenames),
        }
        frozen_rules[rule] = evaluate_frozen_threshold(rows, s, thresholds[rule])

        budget = int(n * primary_fraction)
        order = sorted(range(n), key=lambda i: (-float(s[i]), rows[i]["filename"]))
        referred_10_sets[rule] = set(order[:budget])

    matched_rules["no_review"] = {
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
    }

    cheap_primary = matched_rules[main_cheap]["primary"]
    paired_vs_main_cheap = {}
    for rule in RULE_ORDER_V3:
        if rule == main_cheap:
            continue
        p = matched_rules[rule]["primary"]
        rate_diff = p["accepted_large_error_rate"] - cheap_primary["accepted_large_error_rate"]
        rec_diff = (
            (p["large_error_recall"] - cheap_primary["large_error_recall"])
            if (p["large_error_recall"] is not None and cheap_primary["large_error_recall"] is not None)
            else None
        )
        rel_rec_gain = (
            ((p["large_error_recall"] - cheap_primary["large_error_recall"]) / cheap_primary["large_error_recall"])
            if (p["large_error_recall"] is not None and cheap_primary["large_error_recall"] not in (None, 0.0))
            else None
        )
        paired_vs_main_cheap[rule] = {
            "accepted_large_error_rate_diff": rate_diff,
            "accepted_large_error_rate_reduction_pp": -100.0 * rate_diff,
            "large_error_recall_diff": rec_diff,
            "relative_recall_gain": rel_rec_gain,
        }

    undercounts = sum(1 for r in rows if r["is_large_error"] and r["signed_error"] < 0)
    overcounts = sum(1 for r in rows if r["is_large_error"] and r["signed_error"] > 0)
    boot = cluster_bootstrap_v3(rows, scores, protocol, resamples=bootstrap_resamples)

    ucqr_cfg = eval_cfg["ucqr"]
    ucqr_report = evaluate_ucqr_cohort(
        rows,
        scores,
        alpha=float(ucqr_cfg["alpha"]),
        cal_sizes=tuple(int(m) for m in ucqr_cfg["cal_sizes"]),
        trials=int(ucqr_cfg["trials"] if ucqr_trials is None else ucqr_trials),
        seed=int(ucqr_cfg["seed"]),
        fusion_specs=ucqr_cfg["fusion_specs"],
    )

    for i, row in enumerate(rows):
        for rule in RULE_ORDER_V3:
            row[f"score_{rule}"] = scores[rule][i]
            row[f"referred_10pct_{rule}"] = i in referred_10_sets[rule]
            row[f"referred_frozen_{rule}"] = float(scores[rule][i]) >= float(thresholds[rule])

    cohort_info = protocol["external_cohorts"][cohort_name]
    report = {
        "cohort": cohort_name,
        "source_release": cohort_info["source_release"],
        "group_unit": cohort_info["group_unit"],
        "exposure_history": cohort_info["exposure_history"],
        "overall": {
            "n": n,
            "unique_groups": len({r["group_id"] for r in rows}),
            "original_count_mae": mean(abs_errors),
            "tta_mean_mae": mean(abs(r["tta_mean"] - r["reference_count"]) for r in rows),
            "median_abs_error": median(abs_errors),
            "signed_bias": mean(signed_errors),
            "large_errors": total_large,
            "large_error_rate": total_large / n,
            "large_error_undercounts": undercounts,
            "large_error_overcounts": overcounts,
            "by_reference_count": _band_breakdown(rows, "original_count"),
            "by_reference_count_tta_mean": _band_breakdown(rows, "tta_mean"),
        },
        "selected_main_cheap_comparator": main_cheap,
        "matched_review": matched_rules,
        "paired_vs_main_cheap_at_10pct": paired_vs_main_cheap,
        "frozen_threshold_transfer": frozen_rules,
        "ucqr_transfer": ucqr_report,
        "cluster_bootstrap": boot,
    }
    return report, rows


def evaluate_advancement_v3(cohort_reports, protocol):
    """Apply the locked Phase 3 advancement rule across all cohorts, highlighting sealed Rodrigues."""
    adv = protocol["evaluation"]["advancement_rule"]
    min_pp = float(adv["min_absolute_rate_reduction_pp"])
    min_rel = float(adv["or_min_relative_recall_gain"])
    candidates = protocol["evaluation"]["primary_candidates"]
    main_cheap = protocol["evaluation"]["selected_main_cheap_comparator"]

    verdicts = {}
    for cand in candidates:
        per_cohort = {}
        meets_all_four = True
        meets_rodrigues = False
        for name in ("adbc", "du", "petite_yeast", "rodrigues"):
            if name not in cohort_reports:
                continue
            p = cohort_reports[name]["paired_vs_main_cheap_at_10pct"][cand]
            red_pp = p["accepted_large_error_rate_reduction_pp"]
            rel_gain = p["relative_recall_gain"]
            improves = red_pp > 0.0
            meets_threshold = (red_pp >= min_pp) or (rel_gain is not None and rel_gain >= min_rel)
            per_cohort[name] = {
                "rate_reduction_pp": red_pp,
                "relative_recall_gain": rel_gain,
                "auroc": cohort_reports[name]["matched_review"][cand]["auroc"],
                "aurc": cohort_reports[name]["matched_review"][cand]["aurc"],
                "improves_over_main_cheap": improves,
                "meets_material_threshold": meets_threshold,
            }
            if not (improves and meets_threshold):
                meets_all_four = False
            if name == "rodrigues":
                meets_rodrigues = improves and meets_threshold
        verdicts[cand] = {
            "compared_against": main_cheap,
            "per_cohort": per_cohort,
            "passes_sealed_rodrigues": meets_rodrigues,
            "passes_all_four_cohorts": meets_all_four,
        }
    return verdicts


def _score_plate_stream_v3(model, records_and_bytes, device, batch_size=16, image_size=SIDE, verify_sha=True):
    """Score (manifest_row, raw_bytes) items identically to calibrate_agar_v3.py."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    model.eval()
    rows = []
    single_seconds = 0.0
    six_view_seconds = 0.0
    quality_seconds = 0.0
    size = (image_size, image_size)

    batch_rows = []
    batch_rgbs = []

    def flush_batch():
        nonlocal single_seconds, six_view_seconds, quality_seconds
        if not batch_rows:
            return
        t0 = time.perf_counter()
        qual = [plate_quality_features(rgb) for rgb in batch_rgbs]
        quality_seconds += time.perf_counter() - t0

        stacked = np.stack(batch_rgbs, axis=0)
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
            raise ValueError("Phase 3 ZIP-FPN counter produced a nonfinite external estimate.")

        orig_list = orig_counts.cpu().tolist()
        all_cpu = all_views.cpu().tolist()
        pi0_cpu = pi0.detach().cpu()
        lam0_cpu = lam0.detach().cpu()
        exp0_cpu = exp0.detach().cpu()
        for i, (row, orig, (lap_v, exp_c)) in enumerate(zip(batch_rows, orig_list, qual)):
            vals = [all_cpu[v][i] for v in range(len(views))]
            tta_mean, tta_std, tta_cv = relative_spread(vals, orig)
            u = zip_map_uncertainty(pi0_cpu[i], lam0_cpu[i], exp0_cpu[i])
            rows.append(
                {
                    "filename": row["filename"],
                    "group_id": row["group_id"],
                    "isolate_id": row.get("isolate_id", ""),
                    "source_split": row.get("source_split", ""),
                    "species": row.get("species", ""),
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
        batch_rows.clear()
        batch_rgbs.clear()

    with torch.inference_mode():
        for row, raw in records_and_bytes:
            if verify_sha and hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"External image failed SHA-256 verification: {row['filename']}")
            with Image.open(io.BytesIO(raw)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                image = ImageOps.pad(image, size, Image.Resampling.BILINEAR, color=(128, 128, 128))
                batch_rgbs.append(np.asarray(image).copy())
            batch_rows.append(row)
            if len(batch_rows) >= batch_size:
                flush_batch()
        flush_batch()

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


def fetch_and_score_adbc_v3(model, manifest_rows, device, protocol, cache_dir=None):
    expected = sorted(manifest_rows, key=lambda r: r["filename"])
    by_name_manifest = {r["filename"]: r for r in expected}
    cached_zip = Path(cache_dir) / "adbc-v3.zip" if cache_dir is not None else None
    if cached_zip is not None and cached_zip.is_file():
        print(f"Loading {len(expected)} ADBC plates from verified Drive cache ({cached_zip.name})...", flush=True)
        seen = set()

        def stream_cached():
            with zipfile.ZipFile(cached_zip) as zf:
                members = sorted(
                    (m for m in zf.infolist() if not m.is_dir() and Path(m.filename).name in by_name_manifest),
                    key=lambda m: Path(m.filename).name,
                )
                for member in members:
                    fname = Path(member.filename).name
                    if fname in seen:
                        raise ValueError(f"Duplicate ADBC image in cache archive: {fname}")
                    seen.add(fname)
                    yield by_name_manifest[fname], zf.read(member)

        rows, timings = _score_plate_stream_v3(
            model,
            stream_cached(),
            device,
            batch_size=protocol["evaluation"]["batch_size"],
            image_size=protocol["evaluation"]["image_size"],
            verify_sha=True,
        )
        if len(seen) != len(expected):
            missing = sorted(set(by_name_manifest) - seen)
            raise ValueError(f"Cached ADBC archive missing images: {missing[:5]}")
        return rows, timings

    listing, _ = download(FIGSHARE)
    by_name = {f["name"]: f for f in json.loads(listing)["files"] if f["name"].lower().endswith(".jpg")}
    missing = [r["filename"] for r in expected if r["filename"] not in by_name]
    if missing:
        raise ValueError(f"ADBC Figshare release missing expected images: {missing[:5]}")

    def fetch_one(row):
        entry = by_name[row["filename"]]
        raw, _ = download(entry["download_url"], entry["computed_md5"], entry["size"])
        return row, raw

    print(f"Downloading and scoring {len(expected)} ADBC plates with zip_resnet34_fpn_v3...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = list(pool.map(fetch_one, expected))
    return _score_plate_stream_v3(
        model,
        items,
        device,
        batch_size=protocol["evaluation"]["batch_size"],
        image_size=protocol["evaluation"]["image_size"],
        verify_sha=True,
    )


def fetch_and_score_petite_yeast_v3(model, device, protocol):
    cfg = protocol["external_cohorts"]["petite_yeast"]
    commit = cfg["commit"]
    base = f"https://raw.githubusercontent.com/javathejhut/petiteFinder/{commit}/COCO_dataset"

    manifest_entries = []
    total_boxes = 0
    seen_names = set()
    for split_name in ("train", "validate", "test"):
        spec = cfg["split_annotations"][split_name]
        raw, info = download(f"{base}/annotations/{split_name}.json")
        if info["sha256"] != spec["sha256"]:
            raise ValueError(f"petiteFinder {split_name}.json SHA-256 mismatch.")
        coco = json.loads(raw)
        if len(coco["images"]) != spec["expected_images"] or len(coco["annotations"]) != spec["expected_boxes"]:
            raise ValueError(f"petiteFinder {split_name}.json image/box counts changed.")
        counts = Counter(ann["image_id"] for ann in coco["annotations"])
        total_boxes += len(coco["annotations"])
        for img in coco["images"]:
            fname = Path(img["file_name"].replace("\\", "/")).name
            if fname in seen_names:
                raise ValueError(f"Duplicate petiteFinder filename across splits: {fname}")
            seen_names.add(fname)
            manifest_entries.append(
                {
                    "filename": fname,
                    "group_id": f"petite_yeast:{fname}",
                    "isolate_id": "",
                    "source_split": split_name,
                    "species": "S. cerevisiae",
                    "reference_count": int(counts[img["id"]]),
                    "url": f"{base}/images/{split_name}/{fname}",
                }
            )

    if len(manifest_entries) != cfg["expected_images"] or total_boxes != cfg["expected_boxes"]:
        raise ValueError("petiteFinder pooled split totals disagree with locked protocol.")

    manifest_entries.sort(key=lambda r: r["filename"])

    def fetch_one(row):
        raw, _ = download(row["url"])
        return row, raw

    print(f"Downloading and scoring {len(manifest_entries)} baker's yeast (petiteFinder) plates with zip_resnet34_fpn_v3...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = list(pool.map(fetch_one, manifest_entries))
    return _score_plate_stream_v3(
        model,
        items,
        device,
        batch_size=protocol["evaluation"]["batch_size"],
        image_size=protocol["evaluation"]["image_size"],
        verify_sha=False,
    )


def _verify_archive_md5(path, expected_bytes, expected_md5):
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Cached archive size mismatch for {path.name}: {path.stat().st_size} != {expected_bytes}")
    hasher = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    if hasher.hexdigest() != expected_md5:
        raise ValueError(f"Cached archive MD5 mismatch for {path.name}.")


def fetch_and_score_rodrigues_v3(model, rodrigues_manifest, device, protocol, cache_dir=None):
    """Load pinned Rodrigues Petri_plates.zip (Drive cache or Figshare, MD5 verified) and score all 913 plates."""
    cfg = protocol["external_cohorts"]["rodrigues"]
    size = int(cfg["zip_bytes"])
    checksum = cfg["zip_md5"]
    url = cfg["zip_download_url"]
    by_member = {r["zip_member"]: r for r in rodrigues_manifest}

    def score_archive(archive):
        seen = set()

        def stream_members():
            with zipfile.ZipFile(archive) as release:
                members = sorted(
                    (m for m in release.infolist() if m.filename in by_member),
                    key=lambda m: by_member[m.filename]["filename"],
                )
                for member in members:
                    row = by_member[member.filename]
                    if member.CRC != int(row["crc32"]) or member.file_size != int(row["uncompressed_bytes"]):
                        raise ValueError(f"Rodrigues member CRC/size mismatch: {member.filename}")
                    seen.add(member.filename)
                    yield row, release.read(member)

        rows, timings = _score_plate_stream_v3(
            model,
            stream_members(),
            device,
            batch_size=protocol["evaluation"]["batch_size"],
            image_size=protocol["evaluation"]["image_size"],
            verify_sha=False,
        )
        if len(seen) != len(rodrigues_manifest):
            missing = sorted(by_member.keys() - seen)
            raise ValueError(f"Missing Rodrigues images from archive: {missing[:5]}")
        return rows, timings

    cached_zip = Path(cache_dir) / "Petri_plates.zip" if cache_dir is not None else None
    if cached_zip is not None and cached_zip.is_file():
        print(f"Verifying MD5 and scoring {len(rodrigues_manifest)} sealed Rodrigues plates from Drive cache...", flush=True)
        _verify_archive_md5(cached_zip, size, checksum)
        return score_archive(cached_zip)

    cached_parts = sorted(Path(cache_dir).glob("Petri_plates.zip.part*")) if cache_dir is not None and Path(cache_dir).is_dir() else []
    if cached_parts:
        print(
            f"Reassembling {len(cached_parts)} Drive-cached Rodrigues archive parts into local SSD and verifying MD5...",
            flush=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "Petri_plates.zip"
            hasher = hashlib.md5(usedforsecurity=False)
            total = 0
            with archive.open("wb") as out:
                for part in cached_parts:
                    with part.open("rb") as src:
                        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                            out.write(block)
                            hasher.update(block)
                            total += len(block)
            if total != size or hasher.hexdigest() != checksum:
                raise ValueError(f"Reassembled Rodrigues archive mismatch: size={total}, md5={hasher.hexdigest()}")
            return score_archive(archive)

    print(
        f"Downloading Rodrigues Petri_plates.zip ({size / 1e9:.2f} GB) and scoring {len(rodrigues_manifest)} sealed plates...",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "Petri_plates.zip"
        fetch_large(url, archive, size, checksum, "md5")
        return score_archive(archive)


def fetch_and_score_du_v3(model, manifest_rows, device, protocol):
    size, checksum = DU_FILES["images.zip"]
    if (
        size != protocol["external_cohorts"]["du"]["images_zip_bytes"]
        or checksum != protocol["external_cohorts"]["du"]["images_zip_md5"]
    ):
        raise ValueError("Du archive checksum disagrees with locked Phase 3 protocol.")
    by_name = {r["filename"].casefold(): r for r in manifest_rows}

    print(f"Downloading Du images.zip ({size / 1e9:.2f} GB) and scoring {len(manifest_rows)} original plates...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "images.zip"
        fetch_large(
            "https://zenodo.org/api/records/18256864/files/images.zip/content",
            archive,
            size,
            checksum,
            "md5",
        )
        seen = set()

        def stream_members():
            with zipfile.ZipFile(archive) as release:
                members = sorted(
                    (
                        m
                        for m in release.infolist()
                        if not m.is_dir()
                        and Path(m.filename).suffix.lower() in IMAGE_TYPES
                        and "__MACOSX" not in Path(m.filename).parts
                    ),
                    key=lambda m: Path(m.filename).name,
                )
                for member in members:
                    name_key = Path(member.filename).name.casefold()
                    row = by_name.get(name_key)
                    if row is None:
                        continue
                    if name_key in seen:
                        raise ValueError(f"Duplicate Du image in archive: {row['filename']}")
                    seen.add(name_key)
                    yield row, release.read(member)

        rows, timings = _score_plate_stream_v3(
            model,
            stream_members(),
            device,
            batch_size=protocol["evaluation"]["batch_size"],
            image_size=protocol["evaluation"]["image_size"],
            verify_sha=True,
        )
    if len(seen) != len(manifest_rows):
        missing = sorted(by_name.keys() - seen)
        raise ValueError(f"Missing Du images from archive: {missing[:5]}")
    return rows, timings


def _load_or_score_cohort(api, target_id, job, cohort_name, identity, scorer):
    prefix = f"{cohort_name}-scored"
    for path in sorted(job.glob(f"{prefix}-*-receipt.json")):
        try:
            verified = verify_receipt(api, target_id, job, path, identity)
        except (OSError, ValueError):
            continue
        with artifact(job, verified, "raw.csv").open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        timings = read_json(artifact(job, verified, "timings.json"))
        print(f"Reusing verified {cohort_name} v3 checkpoint ({len(rows)} plates).", flush=True)
        return rows, timings

    rows, timings = scorer()
    publish(
        api,
        target_id,
        job,
        prefix,
        identity,
        {
            "raw.csv": lambda p: write_predictions(p, rows),
            "timings.json": lambda p: save_json(p, timings),
        },
        1,
    )
    print(f"Saved and verified {cohort_name} v3 raw predictions ({len(rows)} plates).", flush=True)
    return rows, timings


def _species_breakdown(rows):
    by_sp = defaultdict(list)
    for r in rows:
        sp = r.get("species") or "unknown"
        by_sp[sp].append(r)
    out = {}
    for sp, grp in sorted(by_sp.items()):
        errs = [r["abs_error"] for r in grp]
        signed = [r["signed_error"] for r in grp]
        large = sum(1 for r in grp if r["is_large_error"])
        out[sp] = {
            "n": len(grp),
            "mae": mean(errs),
            "median_abs_error": median(errs),
            "signed_bias": mean(signed),
            "large_errors": large,
            "large_error_rate": large / len(grp),
            "large_error_overcounts": sum(1 for r in grp if r["is_large_error"] and r["signed_error"] > 0),
            "large_error_undercounts": sum(1 for r in grp if r["is_large_error"] and r["signed_error"] < 0),
        }
    return out


def run_colab(my_drive, source_hashes):
    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import PIL
    import torch
    import torchvision

    repo_root = Path(__file__).resolve().parents[1]
    protocol, protocol_record = load_protocol_v3()
    pinned = protocol["pinned_artifacts"]

    rodrigues_manifest_path = repo_root / pinned["rodrigues_manifest_file"]
    if not csv_manifest_sha256_matches(rodrigues_manifest_path, pinned["rodrigues_manifest_sha256"]):
        raise ValueError("Frozen configs/rodrigues-manifest-v1.csv checksum mismatch.")
    with rodrigues_manifest_path.open(encoding="utf-8", newline="") as src:
        rodrigues_manifest = [r for r in csv.DictReader(src) if r["eligible"] == "True"]
    if len(rodrigues_manifest) != protocol["external_cohorts"]["rodrigues"]["expected_images"]:
        raise ValueError(f"Unexpected Rodrigues eligible count: {len(rodrigues_manifest)}")

    for root in (my_drive / "colony-count-review", my_drive / "Research" / "colony-count-review"):
        inputs = root / "frozen-split-v1"
        if (inputs / "split-receipt.json").is_file() and sha_record(inputs / "split-receipt.json")["sha256"] == pinned["split_receipt_sha256"]:
            break
    else:
        raise FileNotFoundError("Add the restricted project folder as a shortcut to My Drive.")

    if sha_record(inputs / "split-manifest.csv")["sha256"] != pinned["split_manifest_sha256"]:
        raise ValueError("Frozen split-manifest.csv checksum mismatch.")

    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs_id = restricted_runs(api)
    runs = root / "colab-runs"
    probe = runs / f"external-v3-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "external-eval-v3-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)

    counter_path = runs / ZIP_V3_RUN_DIR / pinned["zip_fpn_v3_counter_file"]
    if not counter_path.is_file() or sha_record(counter_path)["sha256"] != pinned["zip_fpn_v3_counter_sha256"]:
        raise ValueError("Pinned zip_resnet34_fpn_v3 counter is missing or failed SHA-256 verification.")

    bundle_path = runs / CALIBRATION_V3_RUN_DIR / pinned["calibration_v3_bundle_file"]
    if not bundle_path.is_file() or sha_record(bundle_path)["sha256"] != pinned["calibration_v3_bundle_sha256"]:
        raise ValueError("Pinned calibration v3 bundle is missing or failed SHA-256 verification.")
    verify_bundle_matches_protocol_v3(protocol, read_json(bundle_path))

    cal_csv_path = runs / CALIBRATION_V3_RUN_DIR / pinned["calibration_v3_csv_file"]
    if not cal_csv_path.is_file() or sha_record(cal_csv_path)["sha256"] != pinned["calibration_v3_csv_sha256"]:
        raise ValueError("Pinned calibration v3 CSV is missing or failed SHA-256 verification.")
    source_cal_ref = load_source_calibration_reference(cal_csv_path)

    with (inputs / "split-manifest.csv").open(encoding="utf-8", newline="") as source:
        all_rows = list(csv.DictReader(source))
    adbc_manifest = [r for r in all_rows if r["role"] == "adbc_external_test"]
    du_manifest = [r for r in all_rows if r["role"] == "du_external_test"]
    if len(adbc_manifest) != protocol["external_cohorts"]["adbc"]["expected_images"]:
        raise ValueError(f"Unexpected ADBC count: {len(adbc_manifest)}")
    if len(du_manifest) != protocol["external_cohorts"]["du"]["expected_images"]:
        raise ValueError(f"Unexpected Du count: {len(du_manifest)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    identity = {
        "stage": "phase3_external_evaluation",
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_record["sha256"],
        "pinned_artifacts": pinned,
        "sources": source_hashes,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }

    job = runs / EXTERNAL_V3_RUN_DIR
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The Phase 3 external evaluation folder did not appear in Drive.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The external evaluation directory must have restricted access.")

    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"external_eval_v3_verified: {job.name}. Existing artifacts passed read-back.")
        return

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    model = build_zip_fpn_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(counter_path, map_location=device, weights_only=True))

    cache_dir = root / "datasets-cache"
    adbc_raw, adbc_timings = _load_or_score_cohort(
        api, target["id"], job, "adbc", identity,
        lambda: fetch_and_score_adbc_v3(model, adbc_manifest, device, protocol, cache_dir=cache_dir),
    )
    yeast_raw, yeast_timings = _load_or_score_cohort(
        api, target["id"], job, "petite_yeast", identity,
        lambda: fetch_and_score_petite_yeast_v3(model, device, protocol),
    )
    rodrigues_raw, rodrigues_timings = _load_or_score_cohort(
        api, target["id"], job, "rodrigues", identity,
        lambda: fetch_and_score_rodrigues_v3(model, rodrigues_manifest, device, protocol, cache_dir=cache_dir),
    )
    du_raw, du_timings = _load_or_score_cohort(
        api, target["id"], job, "du", identity,
        lambda: fetch_and_score_du_v3(model, du_manifest, device, protocol),
    )

    print("Running Phase 3 matched-fraction, AUROC/AURC, frozen-threshold, U-CQR, and 2,000-resample cluster bootstrap...", flush=True)
    adbc_report, adbc_rows = evaluate_cohort_v3("adbc", adbc_raw, protocol, source_cal_ref)
    du_report, du_rows = evaluate_cohort_v3("du", du_raw, protocol, source_cal_ref)
    yeast_report, yeast_rows = evaluate_cohort_v3("petite_yeast", yeast_raw, protocol, source_cal_ref)
    rodrigues_report, rodrigues_rows = evaluate_cohort_v3("rodrigues", rodrigues_raw, protocol, source_cal_ref)

    adbc_report["timings"] = adbc_timings
    du_report["timings"] = du_timings
    yeast_report["timings"] = yeast_timings
    rodrigues_report["timings"] = rodrigues_timings
    rodrigues_report["by_species"] = _species_breakdown(rodrigues_rows)

    yeast_test_rows = [r for r in yeast_rows if r.get("source_split") == "test"]
    yeast_report["official_test_subset_n17"] = {
        "n": len(yeast_test_rows),
        "original_count_mae": mean(r["abs_error"] for r in yeast_test_rows),
        "large_errors": sum(1 for r in yeast_test_rows if r["is_large_error"]),
        "large_error_rate": sum(1 for r in yeast_test_rows if r["is_large_error"]) / len(yeast_test_rows),
    }

    cohorts = {
        "adbc": adbc_report,
        "du": du_report,
        "petite_yeast": yeast_report,
        "rodrigues": rodrigues_report,
    }
    advancement = evaluate_advancement_v3(cohorts, protocol)

    results = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_record["sha256"],
        "identity": identity,
        "cohorts": cohorts,
        "advancement": advancement,
    }

    publish(
        api,
        target["id"],
        job,
        "complete",
        identity,
        {
            "adbc.csv": lambda p: write_predictions(p, adbc_rows),
            "du.csv": lambda p: write_predictions(p, du_rows),
            "petite_yeast.csv": lambda p: write_predictions(p, yeast_rows),
            "rodrigues.csv": lambda p: write_predictions(p, rodrigues_rows),
            "results.json": lambda p: save_json(p, results),
        },
        1,
    )

    compact = {
        name: {
            "overall": {
                k: rep["overall"][k]
                for k in (
                    "n",
                    "unique_groups",
                    "original_count_mae",
                    "tta_mean_mae",
                    "median_abs_error",
                    "signed_bias",
                    "large_errors",
                    "large_error_rate",
                    "large_error_overcounts",
                    "large_error_undercounts",
                )
            },
            "auroc": {
                r: (round(rep["matched_review"][r]["auroc"], 4) if rep["matched_review"][r]["auroc"] is not None else None)
                for r in ("zip_occ_entropy", "zip_cv", "diffuse_fraction", "tta_cv", "zip_tta_fused", "diffuse_tta_fused", "image_exposure")
            },
            "matched_10pct_rate": {
                r: round(rep["matched_review"][r]["primary"]["accepted_large_error_rate"], 4)
                for r in ("zip_occ_entropy", "zip_cv", "diffuse_fraction", "tta_cv", "zip_tta_fused", "diffuse_tta_fused", "image_exposure", "no_review")
            },
            "frozen_transfer_review_frac": {
                r: round(rep["frozen_threshold_transfer"][r]["achieved_review_fraction"], 4)
                for r in ("zip_occ_entropy", "zip_cv", "diffuse_fraction", "tta_cv", "image_exposure")
            },
            "ucqr_m30_mean_review_frac": {
                r: round(rep["ucqr_transfer"]["m=30"]["rules"][r]["achieved_review_fraction"]["mean"], 4)
                for r in ("zip_occ_entropy", "zip_cv", "diffuse_fraction", "tta_cv", "zip_occ_tta_ucqr", "diffuse_tta_ucqr")
                if "m=30" in rep["ucqr_transfer"] and r in rep["ucqr_transfer"]["m=30"]["rules"]
            },
        }
        for name, rep in cohorts.items()
    }
    print(json.dumps({"summary": compact, "advancement": advancement}, indent=2), flush=True)
    print(f"external_eval_v3_verified: {job.name}. Phase 3 external results verified on Drive.", flush=True)

"""Stage 5: Score sealed external cohorts (ADBC and Du) under v0.1.0-protocol."""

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
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from agar_checkpoint import artifact, publish, runs_child, verify_receipt
from audit_dataset_images import DU_FILES, IMAGE_TYPES, fetch_large
from audit_dataset_metadata import FIGSHARE, download
from calibrate_agar_review import (
    LOCATION_RUN_DIR,
    evaluate_rule,
    is_large_error,
    plate_quality_features,
    predict_logistic_scores,
    spatial_map_entropy,
)
from stage_agar_development import (
    read_json,
    restricted_runs,
    save_json,
    sha_record,
    verify_remote,
)
from train_agar_baseline import write_predictions

CALIBRATION_RUN_DIR = "agar-calibration-v1"
EXTERNAL_RUN_DIR = "external-eval-v0.1.0"
PROTOCOL_REL_PATH = Path("configs") / "protocol-v0.1.0.json"

RULE_ORDER = (
    "stability_raw",
    "stability_scaled",
    "image_exposure",
    "spatial_entropy",
    "predicted_count",
    "image_blur",
    "image_quality",
    "random_review",
)


def load_protocol(protocol_path=None):
    if protocol_path is None:
        protocol_path = Path(__file__).resolve().parents[1] / PROTOCOL_REL_PATH
    protocol = read_json(protocol_path)
    if protocol.get("protocol_version") != "v0.1.0-protocol":
        raise ValueError("Unexpected protocol version.")
    return protocol, sha_record(protocol_path)


def verify_bundle_matches_protocol(protocol, bundle):
    """Ensure the verified Drive calibration bundle matches configs/protocol-v0.1.0.json."""
    if bundle.get("selected_main_cheap_comparator") != protocol["evaluation"]["selected_main_cheap_comparator"]:
        raise ValueError("Calibration bundle main cheap comparator disagrees with locked protocol.")
    b_fp = bundle["frozen_parameters"]
    p_fp = protocol["frozen_parameters"]
    for key in ("mean", "std", "weights", "intercept"):
        if b_fp["stability_scaled_logistic"][key] != p_fp["stability_scaled_logistic"][key]:
            raise ValueError(f"Logistic parameter mismatch for {key}.")
    for key in ("mean", "std"):
        if b_fp["image_quality_standardization"][key] != p_fp["image_quality_standardization"][key]:
            raise ValueError(f"Image quality standardization mismatch for {key}.")
    for rule, expected in p_fp["source_thresholds_at_primary_fraction"].items():
        actual = b_fp["source_thresholds_at_primary_fraction"][rule]["threshold"]
        if actual != expected:
            raise ValueError(f"Frozen threshold mismatch for {rule}.")


def compute_frozen_scores(raw_rows, protocol):
    """Apply frozen AGAR calibration parameters to external plate rows without refitting."""
    fp = protocol["frozen_parameters"]
    eval_cfg = protocol["evaluation"]
    seed = int(eval_cfg["random_review_seed"])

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
        entry["signed_error"] = entry["original_count"] - entry["reference_count"]
        entry["abs_error"] = abs(entry["signed_error"])
        entry["is_large_error"] = is_large_error(entry["original_count"], entry["reference_count"])
        rows.append(entry)

    n = len(rows)
    if n == 0:
        raise ValueError("External cohort has zero plates.")

    x_stab = [[math.log1p(max(0.0, r["original_count"])), math.log1p(max(0.0, r["view_std"]))] for r in rows]
    blur_scores = [-math.log1p(max(0.0, r["laplacian_var"])) for r in rows]
    exposure_scores = [r["exposure_clipped"] for r in rows]
    q_mean = fp["image_quality_standardization"]["mean"]
    q_std = fp["image_quality_standardization"]["std"]
    quality_scores = [
        (b - q_mean[0]) / q_std[0] + (e - q_mean[1]) / q_std[1]
        for b, e in zip(blur_scores, exposure_scores)
    ]

    rng = random.Random(seed)
    random_scores = [rng.random() for _ in range(n)]

    scores = {
        "stability_raw": [math.log1p(max(0.0, r["view_std"])) for r in rows],
        "stability_scaled": predict_logistic_scores(x_stab, fp["stability_scaled_logistic"]),
        "predicted_count": [math.log1p(max(0.0, r["original_count"])) for r in rows],
        "image_blur": blur_scores,
        "image_exposure": exposure_scores,
        "image_quality": quality_scores,
        "spatial_entropy": [r["spatial_entropy"] for r in rows],
        "random_review": random_scores,
    }
    return rows, scores


def evaluate_frozen_threshold(rows, scores, threshold):
    """Apply an unchanged AGAR source threshold (score >= threshold) prospectively."""
    n = len(rows)
    referred = [float(s) >= float(threshold) for s in scores]
    referred_count = sum(referred)
    accepted_n = n - referred_count
    total_large = sum(1 for r in rows if r["is_large_error"])
    referred_large = sum(1 for flag, r in zip(referred, rows) if flag and r["is_large_error"])
    accepted_large = total_large - referred_large
    return {
        "n": n,
        "threshold": float(threshold),
        "referred_count": referred_count,
        "achieved_review_fraction": referred_count / n if n else 0.0,
        "accepted_n": accepted_n,
        "total_large_errors": total_large,
        "referred_large_errors": referred_large,
        "accepted_large_errors": accepted_large,
        "accepted_large_error_rate": (accepted_large / accepted_n) if accepted_n > 0 else None,
        "large_error_recall": (referred_large / total_large) if total_large > 0 else None,
    }


def _percentile_ci(values, alpha=0.05):
    valid = sorted(v for v in values if v is not None)
    if not valid:
        return {"low": None, "high": None, "valid_resamples": 0}
    m = len(valid)
    lo_idx = max(0, min(m - 1, int(math.floor((alpha / 2.0) * (m - 1)))))
    hi_idx = max(0, min(m - 1, int(math.ceil((1.0 - alpha / 2.0) * (m - 1)))))
    return {"low": valid[lo_idx], "high": valid[hi_idx], "valid_resamples": m}


def cluster_bootstrap(rows, scores, protocol, *, resamples=None, seed=None):
    """Paired cluster bootstrap over group_id for matched-10% and frozen-threshold metrics."""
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
    neg_scores = {rule: [-float(s) for s in scores[rule]] for rule in RULE_ORDER}
    raw_scores = {rule: [float(s) for s in scores[rule]] for rule in RULE_ORDER}

    matched_rate = {rule: [] for rule in RULE_ORDER}
    matched_recall = {rule: [] for rule in RULE_ORDER}
    diff_rate_vs_cheap = {rule: [] for rule in RULE_ORDER if rule != main_cheap}
    diff_recall_vs_cheap = {rule: [] for rule in RULE_ORDER if rule != main_cheap}
    frozen_frac = {rule: [] for rule in RULE_ORDER}
    frozen_rate = {rule: [] for rule in RULE_ORDER}
    frozen_recall = {rule: [] for rule in RULE_ORDER}

    rng = random.Random(seed)
    for _ in range(resamples):
        sample = []
        for _ in range(k):
            sample.extend(clusters[rng.randrange(k)])
        m = len(sample)
        budget = int(m * fraction)
        acc_n = m - budget
        tot_large = sum(1 for i in sample if is_large[i])

        # Compute matched-fraction and frozen-threshold metrics on the identical resample.
        cur_rate = {}
        cur_recall = {}
        for rule in RULE_ORDER:
            ns = neg_scores[rule]
            # Break ties deterministically by (original filename, resample position).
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
        for rule in RULE_ORDER:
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
        "matched_primary_rate_ci95": {r: _percentile_ci(matched_rate[r]) for r in RULE_ORDER},
        "matched_primary_recall_ci95": {r: _percentile_ci(matched_recall[r]) for r in RULE_ORDER},
        "paired_diff_rate_vs_main_cheap_ci95": {r: _percentile_ci(diff_rate_vs_cheap[r]) for r in diff_rate_vs_cheap},
        "paired_diff_recall_vs_main_cheap_ci95": {r: _percentile_ci(diff_recall_vs_cheap[r]) for r in diff_recall_vs_cheap},
        "frozen_review_fraction_ci95": {r: _percentile_ci(frozen_frac[r]) for r in RULE_ORDER},
        "frozen_accepted_rate_ci95": {r: _percentile_ci(frozen_rate[r]) for r in RULE_ORDER},
        "frozen_recall_ci95": {r: _percentile_ci(frozen_recall[r]) for r in RULE_ORDER},
    }


def _band_breakdown(rows, count_key):
    bands = [("empty", 0, 1), ("1-20", 1, 21), ("21-99", 21, 100), ("100+", 100, float("inf"))]
    out = {}
    for label, lo, hi in bands:
        group = [r for r in rows if lo <= r["reference_count"] < hi]
        if not group:
            out[label] = {"n": 0}
            continue
        errs = [abs(r[count_key] - r["reference_count"]) for r in group]
        signed = [r[count_key] - r["reference_count"] for r in group]
        large = sum(1 for r in group if is_large_error(r[count_key], r["reference_count"]))
        out[label] = {
            "n": len(group),
            "mae": mean(errs),
            "median_abs_error": median(errs),
            "signed_bias": mean(signed),
            "large_errors": large,
            "large_error_rate": large / len(group),
        }
    return out


def evaluate_cohort(cohort_name, raw_rows, protocol, *, bootstrap_resamples=None):
    """Run complete Stage 5 matched-fraction, frozen-threshold, and cluster-bootstrap evaluation."""
    eval_cfg = protocol["evaluation"]
    primary_fraction = float(eval_cfg["review_fraction"])
    curve_fractions = [float(f) for f in eval_cfg["curve_fractions"]]
    main_cheap = eval_cfg["selected_main_cheap_comparator"]
    thresholds = protocol["frozen_parameters"]["source_thresholds_at_primary_fraction"]

    rows, scores = compute_frozen_scores(raw_rows, protocol)
    n = len(rows)
    total_large = sum(1 for r in rows if r["is_large_error"])
    abs_errors = [r["abs_error"] for r in rows]
    signed_errors = [r["signed_error"] for r in rows]

    matched_rules = {}
    frozen_rules = {}
    referred_10_sets = {}
    for rule in RULE_ORDER:
        s = scores[rule]
        primary = evaluate_rule(rows, s, primary_fraction)
        curve = {f"{int(round(f * 100))}%": evaluate_rule(rows, s, f) for f in curve_fractions}
        matched_rules[rule] = {"primary": primary, "curve": curve}
        frozen_rules[rule] = evaluate_frozen_threshold(rows, s, thresholds[rule])

        budget = int(n * primary_fraction)
        order = sorted(range(n), key=lambda i: (-float(s[i]), rows[i]["filename"]))
        referred_10_sets[rule] = set(order[:budget])

    matched_rules["no_review"] = {
        "primary": {
            "n": n, "review_fraction": 0.0, "budget": 0, "accepted_n": n,
            "total_large_errors": total_large, "referred_large_errors": 0,
            "accepted_large_errors": total_large,
            "accepted_large_error_rate": total_large / n,
            "large_error_recall": 0.0 if total_large else None,
        }
    }

    cheap_primary = matched_rules[main_cheap]["primary"]
    paired_vs_main_cheap = {}
    for rule in RULE_ORDER:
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

    # Failure diagnostics: persistent undercounts vs overcounts among large errors.
    undercounts = sum(1 for r in rows if r["is_large_error"] and r["signed_error"] < 0)
    overcounts = sum(1 for r in rows if r["is_large_error"] and r["signed_error"] > 0)
    stable_wrong_raw = sum(
        1 for i, r in enumerate(rows)
        if r["is_large_error"] and i not in referred_10_sets["stability_raw"]
    )

    boot = cluster_bootstrap(rows, scores, protocol, resamples=bootstrap_resamples)

    # Enrich per-plate rows for qualitative failure inspection.
    for i, row in enumerate(rows):
        for rule in RULE_ORDER:
            row[f"score_{rule}"] = scores[rule][i]
            row[f"referred_10pct_{rule}"] = i in referred_10_sets[rule]
            row[f"referred_frozen_{rule}"] = float(scores[rule][i]) >= float(thresholds[rule])

    cohort_info = protocol["external_cohorts"][cohort_name]
    report = {
        "cohort": cohort_name,
        "source_release": cohort_info["source_release"],
        "group_unit": cohort_info["group_unit"],
        "overall": {
            "n": n,
            "unique_groups": len({r["group_id"] for r in rows}),
            "original_count_mae": mean(abs_errors),
            "four_view_mean_mae": mean(abs(r["four_view_mean"] - r["reference_count"]) for r in rows),
            "median_abs_error": median(abs_errors),
            "signed_bias": mean(signed_errors),
            "large_errors": total_large,
            "large_error_rate": total_large / n,
            "large_error_undercounts": undercounts,
            "large_error_overcounts": overcounts,
            "false_accepts_under_stability_raw_10pct": stable_wrong_raw,
            "by_reference_count": _band_breakdown(rows, "original_count"),
            "by_reference_count_four_view": _band_breakdown(rows, "four_view_mean"),
        },
        "selected_main_cheap_comparator": main_cheap,
        "matched_review": matched_rules,
        "paired_vs_main_cheap_at_10pct": paired_vs_main_cheap,
        "frozen_threshold_transfer": frozen_rules,
        "cluster_bootstrap": boot,
    }
    return report, rows


def evaluate_advancement(adbc_report, du_report, protocol):
    """Apply the locked pre-scoring advancement rule across both external targets."""
    adv = protocol["evaluation"]["advancement_rule"]
    min_pp = float(adv["min_absolute_rate_reduction_pp"])
    min_rel = float(adv["or_min_relative_recall_gain"])
    candidates = protocol["evaluation"]["primary_candidates"]
    main_cheap = protocol["evaluation"]["selected_main_cheap_comparator"]

    verdicts = {}
    for cand in candidates:
        per_cohort = {}
        meets_both = True
        for name, rep in (("adbc", adbc_report), ("du", du_report)):
            p = rep["paired_vs_main_cheap_at_10pct"][cand]
            red_pp = p["accepted_large_error_rate_reduction_pp"]
            rel_gain = p["relative_recall_gain"]
            improves = red_pp > 0.0
            meets_threshold = (red_pp >= min_pp) or (rel_gain is not None and rel_gain >= min_rel)
            per_cohort[name] = {
                "rate_reduction_pp": red_pp,
                "relative_recall_gain": rel_gain,
                "improves_over_main_cheap": improves,
                "meets_material_threshold": meets_threshold,
            }
            if not (improves and meets_threshold):
                meets_both = False
        verdicts[cand] = {
            "compared_against": main_cheap,
            "per_cohort": per_cohort,
            "advance": meets_both,
        }
    return verdicts


def _score_plate_stream(model, records_and_bytes, device, batch_size=16, image_size=320):
    """Score (manifest_row, raw_bytes) items identically to calibrate_agar_review.py."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    model.eval()
    rows = []
    single_seconds = 0.0
    four_view_seconds = 0.0
    quality_seconds = 0.0
    size = (image_size, image_size)

    batch_rows = []
    batch_rgbs = []

    def flush_batch():
        nonlocal single_seconds, four_view_seconds, quality_seconds
        if not batch_rows:
            return
        t0 = time.perf_counter()
        qual = [plate_quality_features(rgb) for rgb in batch_rgbs]
        quality_seconds += time.perf_counter() - t0

        stacked = np.stack(batch_rgbs, axis=0)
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
            raise ValueError("The counter produced a nonfinite external estimate.")

        orig_list = orig_counts.clamp(min=0).cpu().tolist()
        mean_list = all_views.mean(0).cpu().tolist()
        std_list = all_views.std(0, unbiased=False).cpu().tolist()
        ent_list = [spatial_map_entropy(rates0[i].detach().cpu()) for i in range(len(batch_rows))]

        for row, orig, mean_c, std_c, (lap_v, exp_c), ent in zip(
            batch_rows, orig_list, mean_list, std_list, qual, ent_list
        ):
            rows.append({
                "filename": row["filename"],
                "group_id": row["group_id"],
                "isolate_id": row.get("isolate_id", ""),
                "reference_count": int(row["reference_count"]),
                "original_count": orig,
                "four_view_mean": mean_c,
                "view_std": std_c,
                "laplacian_var": lap_v,
                "exposure_clipped": exp_c,
                "spatial_entropy": ent,
            })
        batch_rows.clear()
        batch_rgbs.clear()

    with torch.inference_mode():
        for row, raw in records_and_bytes:
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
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
        "four_view_seconds": four_view_seconds,
        "quality_feature_seconds": quality_seconds,
        "extra_stability_seconds": max(0.0, four_view_seconds - single_seconds),
        "single_view_ms_per_plate": 1000.0 * single_seconds / len(rows),
        "four_view_ms_per_plate": 1000.0 * four_view_seconds / len(rows),
    }
    return rows, timings


def fetch_and_score_adbc(model, manifest_rows, device, protocol):
    """Download ADBC JPEGs from Figshare v3, verify SHA-256 against frozen manifest, and score."""
    listing, _ = download(FIGSHARE)
    by_name = {
        f["name"]: f for f in json.loads(listing)["files"] if f["name"].lower().endswith(".jpg")
    }
    expected = sorted(manifest_rows, key=lambda r: r["filename"])
    missing = [r["filename"] for r in expected if r["filename"] not in by_name]
    if missing:
        raise ValueError(f"ADBC Figshare release missing expected images: {missing[:5]}")

    def fetch_one(row):
        entry = by_name[row["filename"]]
        raw, _ = download(entry["download_url"], entry["computed_md5"], entry["size"])
        return row, raw

    print(f"Downloading and scoring {len(expected)} ADBC external plates...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = list(pool.map(fetch_one, expected))
    return _score_plate_stream(
        model,
        items,
        device,
        batch_size=protocol["evaluation"]["batch_size"],
        image_size=protocol["evaluation"]["image_size"],
    )


def fetch_and_score_du(model, manifest_rows, device, protocol):
    """Download Du images.zip from Zenodo 18256864, verify MD5 + per-image SHA-256, and score."""
    size, checksum = DU_FILES["images.zip"]
    if (size != protocol["external_cohorts"]["du"]["images_zip_bytes"]
            or checksum != protocol["external_cohorts"]["du"]["images_zip_md5"]):
        raise ValueError("Du archive checksum disagrees with locked protocol.")
    by_name = {r["filename"].casefold(): r for r in manifest_rows}
    if len(by_name) != len(manifest_rows):
        raise ValueError("Duplicate filenames in Du manifest.")

    print(f"Downloading Du images.zip ({size / 1e9:.2f} GB) and scoring {len(manifest_rows)} original plates...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "images.zip"
        fetch_large(
            "https://zenodo.org/api/records/18256864/files/images.zip/content",
            archive, size, checksum, "md5",
        )
        seen = set()

        def stream_members():
            with zipfile.ZipFile(archive) as release:
                members = sorted(
                    (m for m in release.infolist()
                     if not m.is_dir() and Path(m.filename).suffix.lower() in IMAGE_TYPES
                     and "__MACOSX" not in Path(m.filename).parts),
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

        rows, timings = _score_plate_stream(
            model,
            stream_members(),
            device,
            batch_size=protocol["evaluation"]["batch_size"],
            image_size=protocol["evaluation"]["image_size"],
        )
    if len(seen) != len(manifest_rows):
        missing = sorted(by_name.keys() - seen)
        raise ValueError(f"Missing Du images from archive: {missing[:5]}")
    return rows, timings


def _load_or_score_cohort(api, target_id, job, cohort_name, identity, scorer):
    """Reuse a verified per-cohort scoring checkpoint if present, otherwise score and publish."""
    prefix = f"{cohort_name}-scored"
    for path in sorted(job.glob(f"{prefix}-*-receipt.json")):
        try:
            verified = verify_receipt(api, target_id, job, path, identity)
        except (OSError, ValueError):
            continue
        with artifact(job, verified, "raw.csv").open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        timings = read_json(artifact(job, verified, "timings.json"))
        print(f"Reusing verified {cohort_name} checkpoint ({len(rows)} plates).", flush=True)
        return rows, timings

    rows, timings = scorer()
    publish(api, target_id, job, prefix, identity, {
        "raw.csv": lambda p: write_predictions(p, rows),
        "timings.json": lambda p: save_json(p, timings),
    }, 1)
    print(f"Saved and verified {cohort_name} raw predictions ({len(rows)} plates).", flush=True)
    return rows, timings


def run_colab(my_drive, source_hashes):
    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import PIL
    import torch
    import agar_location

    protocol, protocol_record = load_protocol()
    pinned = protocol["pinned_artifacts"]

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
    probe = runs / f"external-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "external-eval-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)

    counter_path = runs / LOCATION_RUN_DIR / pinned["location_counter_file"]
    if not counter_path.is_file() or sha_record(counter_path)["sha256"] != pinned["location_counter_sha256"]:
        raise ValueError("Pinned location_cnn_v1 counter is missing or failed SHA-256 verification.")

    bundle_path = runs / CALIBRATION_RUN_DIR / pinned["calibration_bundle_file"]
    if not bundle_path.is_file() or sha_record(bundle_path)["sha256"] != pinned["calibration_bundle_sha256"]:
        raise ValueError("Pinned calibration bundle is missing or failed SHA-256 verification.")
    verify_bundle_matches_protocol(protocol, read_json(bundle_path))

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
        "stage": "stage5_external_evaluation",
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_record["sha256"],
        "pinned_artifacts": pinned,
        "sources": source_hashes,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }

    job = runs / EXTERNAL_RUN_DIR
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The external evaluation folder did not appear in the verified Drive destination.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The external evaluation directory must have restricted access.")

    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"external_eval_verified: {job.name}. Existing artifacts passed read-back.")
        return

    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    model = agar_location.LocationCounter().to(device)
    model.load_state_dict(torch.load(counter_path, map_location=device, weights_only=True))

    adbc_raw, adbc_timings = _load_or_score_cohort(
        api, target["id"], job, "adbc", identity,
        lambda: fetch_and_score_adbc(model, adbc_manifest, device, protocol),
    )
    du_raw, du_timings = _load_or_score_cohort(
        api, target["id"], job, "du", identity,
        lambda: fetch_and_score_du(model, du_manifest, device, protocol),
    )

    print("Running locked matched-fraction, frozen-threshold, and 2,000-resample cluster bootstrap...", flush=True)
    adbc_report, adbc_rows = evaluate_cohort("adbc", adbc_raw, protocol)
    du_report, du_rows = evaluate_cohort("du", du_raw, protocol)
    adbc_report["timings"] = adbc_timings
    du_report["timings"] = du_timings
    advancement = evaluate_advancement(adbc_report, du_report, protocol)

    results = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_record["sha256"],
        "identity": identity,
        "cohorts": {"adbc": adbc_report, "du": du_report},
        "advancement": advancement,
    }

    publish(api, target["id"], job, "complete", identity, {
        "adbc.csv": lambda p: write_predictions(p, adbc_rows),
        "du.csv": lambda p: write_predictions(p, du_rows),
        "results.json": lambda p: save_json(p, results),
    }, 1)

    compact = {
        cohort: {
            "overall": {k: rep["overall"][k] for k in (
                "n", "unique_groups", "original_count_mae", "four_view_mean_mae",
                "median_abs_error", "signed_bias", "large_errors", "large_error_rate",
            )},
            "matched_10pct_rate": {
                r: round(rep["matched_review"][r]["primary"]["accepted_large_error_rate"], 4)
                for r in (*RULE_ORDER, "no_review")
            },
            "frozen_transfer_review_frac": {
                r: round(rep["frozen_threshold_transfer"][r]["achieved_review_fraction"], 4)
                for r in RULE_ORDER
            },
            "timings": rep["timings"],
        }
        for cohort, rep in (("adbc", adbc_report), ("du", du_report))
    }
    print(json.dumps({"summary": compact, "advancement": advancement}, indent=2), flush=True)
    print(f"external_eval_verified: {job.name}. External results locked and verified on Drive.", flush=True)

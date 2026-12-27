"""Unlabeled Conformal Quantile Recalibration (U-CQR) & Unlabeled Empirical-CDF Fusion.

Solves prospective threshold transfer under cross-lab domain shift using only `m`
unlabeled target-site plates (zero target ground-truth labels).

Under exchangeability of target-site plates (or clusters), the order statistic
    tau_{m, alpha} = s_(ceil((m + 1) * (1 - alpha)))
yields an exact finite-sample predictive review rate R ~ Beta(k, m + 1 - k)
with k = m + 1 - ceil((m + 1) * (1 - alpha)), concentrating around alpha as m grows.
"""

import bisect
import math
import random
from collections import defaultdict
from statistics import mean


def conformal_threshold(unlabeled_scores, alpha=0.10):
    """Return finite-sample conformal quantile cutoff for upper-tail review fraction alpha.

    Uses the conservative order statistic index ceil((m + 1) * (1 - alpha)) (1-indexed),
    clamped to [1, m], so P(S_new >= tau) <= alpha (up to ties) under exchangeability.
    """
    m = len(unlabeled_scores)
    if m == 0:
        raise ValueError("At least one unlabeled target plate is required for U-CQR.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("Target review fraction alpha must lie strictly in (0, 1).")
    ordered = sorted(float(s) for s in unlabeled_scores)
    # 1-indexed order statistic k_hi = ceil((m + 1) * (1 - alpha))
    k_hi = int(math.ceil((m + 1) * (1.0 - alpha)))
    k_hi = min(m, max(1, k_hi))
    return ordered[k_hi - 1]


def beta_coverage_summary(m, alpha=0.10):
    """Exact finite-sample expectation and SD of achieved review rate under exchangeability."""
    k_hi = min(m, max(1, int(math.ceil((m + 1) * (1.0 - alpha)))))
    a = m + 1 - k_hi  # number of order statistics strictly above cutoff + 1
    b = k_hi
    expected = a / (a + b)
    var = (a * b) / (((a + b) ** 2) * (a + b + 1))
    return {
        "m": m,
        "alpha": alpha,
        "order_stat_index": k_hi,
        "beta_a": a,
        "beta_b": b,
        "expected_review_rate": expected,
        "theoretical_sd": math.sqrt(var),
    }


def empirical_cdf_values(cal_scores, eval_scores):
    """Map eval_scores to empirical CDF percentiles in [0, 1] using ONLY cal_scores.

    Uses mid-rank (0.5 * (bisect_left + bisect_right) / m) for tie stability and
    strict zero-leakage separation between calibration and evaluation plates.
    """
    m = len(cal_scores)
    if m == 0:
        raise ValueError("Calibration scores cannot be empty.")
    ordered = sorted(float(s) for s in cal_scores)
    out = []
    for s in eval_scores:
        val = float(s)
        lo = bisect.bisect_left(ordered, val)
        hi = bisect.bisect_right(ordered, val)
        out.append(0.5 * (lo + hi) / m)
    return out


def unlabeled_cdf_fuse(cal_score_dict, eval_score_dict, score_names, weights=None):
    """Fuse multiple uncertainty scores via unlabeled target-site empirical CDF ranks.

    Returns (fused_cal_scores, fused_eval_scores), both invariant to monotone
    cross-domain shifts in the raw scale of each component score.
    """
    if not score_names:
        raise ValueError("score_names must be non-empty.")
    if weights is None:
        weights = [1.0 / len(score_names)] * len(score_names)
    if len(weights) != len(score_names):
        raise ValueError("weights length must match score_names.")
    w_sum = sum(weights)
    if w_sum <= 0:
        raise ValueError("weights must sum to a positive value.")
    norm_w = [w / w_sum for w in weights]

    n_cal = len(cal_score_dict[score_names[0]])
    n_eval = len(eval_score_dict[score_names[0]])
    fused_cal = [0.0] * n_cal
    fused_eval = [0.0] * n_eval

    for name, w in zip(score_names, norm_w):
        c_raw = cal_score_dict[name]
        e_raw = eval_score_dict[name]
        c_cdf = empirical_cdf_values(c_raw, c_raw)
        e_cdf = empirical_cdf_values(c_raw, e_raw)
        for i in range(n_cal):
            fused_cal[i] += w * c_cdf[i]
        for i in range(n_eval):
            fused_eval[i] += w * e_cdf[i]
    return fused_cal, fused_eval


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def evaluate_ucqr_cohort(
    rows,
    scores_by_rule,
    *,
    alpha=0.10,
    cal_sizes=(15, 30, 50),
    trials=500,
    seed=20261227,
    fusion_specs=None,
):
    """Simulate prospective Unlabeled Conformal Quantile Recalibration on a target cohort.

    Splits by `group_id` (so plates from the same isolate/cluster never appear in both
    the unlabeled calibration batch and the held-out evaluation plates).
    """
    n = len(rows)
    if n == 0:
        raise ValueError("Cohort is empty.")
    is_large = [bool(r["is_large_error"]) for r in rows]

    by_group = defaultdict(list)
    for idx, r in enumerate(rows):
        by_group[r["group_id"]].append(idx)
    group_ids = sorted(by_group)
    n_groups = len(group_ids)

    rule_names = list(scores_by_rule.keys())
    fusion_specs = fusion_specs or {}
    all_names = rule_names + list(fusion_specs.keys())

    results = {}
    for target_m in cal_sizes:
        if target_m >= n or target_m < 5:
            continue
        rng = random.Random(seed + int(target_m) * 997)
        per_rule = {
            name: {
                "achieved_review_fraction": [],
                "accepted_large_error_rate": [],
                "large_error_recall": [],
                "cal_plates": [],
            }
            for name in all_names
        }
        valid_trials = 0
        for _ in range(trials):
            # Sample whole groups without replacement until >= target_m unlabeled plates
            shuffled_groups = list(group_ids)
            rng.shuffle(shuffled_groups)
            cal_idx = []
            for gid in shuffled_groups:
                if len(cal_idx) >= target_m:
                    break
                if len(cal_idx) + len(by_group[gid]) >= n:
                    continue
                cal_idx.extend(by_group[gid])
            if len(cal_idx) < max(5, target_m // 2) or len(cal_idx) >= n - 5:
                continue
            cal_set = set(cal_idx)
            eval_idx = [i for i in range(n) if i not in cal_set]
            eval_large_total = sum(1 for i in eval_idx if is_large[i])
            valid_trials += 1

            # Standard single-score U-CQR
            for name in rule_names:
                s = scores_by_rule[name]
                cal_s = [s[i] for i in cal_idx]
                thr = conformal_threshold(cal_s, alpha=alpha)
                referred = [i for i in eval_idx if s[i] >= thr]
                accepted = [i for i in eval_idx if s[i] < thr]
                per_rule[name]["achieved_review_fraction"].append(len(referred) / len(eval_idx))
                per_rule[name]["cal_plates"].append(len(cal_idx))
                if accepted:
                    per_rule[name]["accepted_large_error_rate"].append(
                        sum(1 for i in accepted if is_large[i]) / len(accepted)
                    )
                if eval_large_total > 0:
                    per_rule[name]["large_error_recall"].append(
                        sum(1 for i in referred if is_large[i]) / eval_large_total
                    )

            # Unlabeled empirical-CDF rank-fused U-CQR
            for fname, comp_names in fusion_specs.items():
                if not all(c in scores_by_rule for c in comp_names):
                    continue
                cal_dict = {c: [scores_by_rule[c][i] for i in cal_idx] for c in comp_names}
                eval_dict = {c: [scores_by_rule[c][i] for i in eval_idx] for c in comp_names}
                f_cal, f_eval = unlabeled_cdf_fuse(cal_dict, eval_dict, comp_names)
                thr = conformal_threshold(f_cal, alpha=alpha)
                referred = [eval_idx[j] for j, val in enumerate(f_eval) if val >= thr]
                accepted = [eval_idx[j] for j, val in enumerate(f_eval) if val < thr]
                per_rule[fname]["achieved_review_fraction"].append(len(referred) / len(eval_idx))
                per_rule[fname]["cal_plates"].append(len(cal_idx))
                if accepted:
                    per_rule[fname]["accepted_large_error_rate"].append(
                        sum(1 for i in accepted if is_large[i]) / len(accepted)
                    )
                if eval_large_total > 0:
                    per_rule[fname]["large_error_recall"].append(
                        sum(1 for i in referred if is_large[i]) / eval_large_total
                    )

        if valid_trials == 0:
            continue
        summary_m = {
            "target_unlabeled_m": target_m,
            "alpha": alpha,
            "valid_trials": valid_trials,
            "n_groups": n_groups,
            "theoretical_beta": beta_coverage_summary(target_m, alpha=alpha),
            "rules": {},
        }
        for name in all_names:
            d = per_rule[name]
            if not d["achieved_review_fraction"]:
                continue
            rf = sorted(d["achieved_review_fraction"])
            ar = sorted(d["accepted_large_error_rate"])
            rc = sorted(d["large_error_recall"])
            summary_m["rules"][name] = {
                "mean_cal_plates": mean(d["cal_plates"]),
                "achieved_review_fraction": {
                    "mean": mean(rf),
                    "p05": _quantile(rf, 0.05),
                    "p25": _quantile(rf, 0.25),
                    "median": _quantile(rf, 0.50),
                    "p75": _quantile(rf, 0.75),
                    "p95": _quantile(rf, 0.95),
                },
                "accepted_large_error_rate": {
                    "mean": mean(ar) if ar else None,
                    "p05": _quantile(ar, 0.05),
                    "median": _quantile(ar, 0.50),
                    "p95": _quantile(ar, 0.95),
                },
                "large_error_recall": {
                    "mean": mean(rc) if rc else None,
                    "p05": _quantile(rc, 0.05),
                    "median": _quantile(rc, 0.50),
                    "p95": _quantile(rc, 0.95),
                },
            }
        results[f"m={target_m}"] = summary_m
    return results


def aurc(scores, is_large_errors, filenames=None):
    """Area Under the Risk-Coverage curve (selective prediction standard metric).

    Lower is better. Ranks plates from lowest risk score (accepted first) to highest
    risk score (referred first), integrating accepted large-error rate over coverage in (0, 1].
    """
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute AURC on empty cohort.")
    names = filenames if filenames is not None else [str(i) for i in range(n)]
    # Ascending risk score: safest plates accepted first; tie-break by descending filename
    # so top-k referred matches descending score + ascending filename tie-breaker.
    order = sorted(range(n), key=lambda i: (-float(scores[i]), names[i]))
    # order[0] is most uncertain (referred first); order[-1] is safest (accepted first).
    accepted_order = list(reversed(order))
    cum_err = 0
    risk_sum = 0.0
    for cov_k, idx in enumerate(accepted_order, start=1):
        cum_err += int(bool(is_large_errors[idx]))
        risk_sum += cum_err / cov_k
    return risk_sum / n


def binary_auroc(scores, labels):
    """Exact Mann-Whitney / Wilcoxon rank AUROC (handles ties deterministically)."""
    pos = [float(s) for s, y in zip(scores, labels) if y]
    neg = [float(s) for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    neg_sorted = sorted(neg)
    wins = 0.0
    for p in pos:
        lo = bisect.bisect_left(neg_sorted, p)
        hi = bisect.bisect_right(neg_sorted, p)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))

# Pre-Scoring Analysis Plan (`v0.1.0-protocol` — LOCKED)

**Status:** **LOCKED** after completing Stage 4c calibration (`agar-calibration-v1`) on `agar_calibration` (`n = 1,654`) and **before** running any model inference or scoring on the external test cohorts (**ADBC** and **Du**).  
**Machine-readable config:** [configs/protocol-v0.1.0.json](../configs/protocol-v0.1.0.json).

---

## 1. Research Question & Hypotheses

Can a single-image count-stability score identify large automated colony-counting errors better than low-cost image/count rules at an equal manual review fraction across independent plate-image datasets, and does a threshold frozen on the source dataset transfer prospectively?

- **Primary hypothesis:** At the locked review fraction (`10%`), the candidate count-stability rules (`stability_raw` and `stability_scaled`) achieve a lower accepted large-error rate than the source-selected main cheap comparator (**`image_exposure`**), evaluated separately on **ADBC** and **Du**.
- **Transfer hypothesis:** Applying the source cutoff threshold chosen on `agar_calibration` unchanged to ADBC and Du tests prospective calibration; large shifts in achieved review fraction or residual error are a primary scientific finding.
- **Advancement / null criterion:** Advance a stability rule as a practical referral method only if it reduces accepted large-error rate over **`image_exposure`** by at least **2.0 percentage points** (or achieves at least **20% relative recall gain**) with consistent direction across both ADBC and Du, accounting for paired cluster-bootstrap uncertainty and extra 4-view inference time. Otherwise report the bounded negative or neutral result without tuning new scores on the external test sets.

---

## 2. Frozen Inputs & Verified Receipts

| Artifact | Pinned File / SHA-256 |
|---|---|
| **Frozen split receipt** (`frozen-split-v1/split-receipt.json`) | `377585de728ecfa0ce5b88677e74895a60aad71b68263767da4c8732531889e6` |
| **Frozen split manifest** (`frozen-split-v1/split-manifest.csv`) | `e5397e62940ef968e46af3c9c1f44f057514a0d602e2a09dc029bda3b728d5a5` |
| **AGAR staged images** (`colab-runs/agar-development-v1/complete.json`) | `819d3906a9a14310a38dc3bd85d37ff4b11fb4b159130220f34aa586f796fadb` |
| **Primary counter** (`agar-location-v1`, `location_cnn_v1`, epoch 11) | `complete-5bd03f793fbe424dbe6f13a3d3c0515a-counter.pt` · `0088e78e89fce546c0be6d1643338f262a6263609a0c9d7656c09fcec4c09a08` |
| **Whole-image baseline** (`agar-baseline-full`, ResNet-18, epoch 12) | `complete-532461b719fc49e3bf0db321773f0aaf-counter.pt` · `7a269aaf0f3e7eaa6d77e86fefe8ac725285be867a0f595725230a2c728dc600` |
| **AGAR calibration bundle** (`colab-runs/agar-calibration-v1`) | `complete-f1d9bf5816434a96be994eb099eda567-bundle.json` · `5adb149a0371348deceddc142cadc5bf6eda68f120f59aa61c632d0b039e5ca5` |
| **AGAR calibration CSV** (`colab-runs/agar-calibration-v1`) | `complete-f1d9bf5816434a96be994eb099eda567-calibration.csv` · `df93966d9434d749d8214a1593948159cd2728c77c5dc92aeea51243c7cfb743` |

### Source Calibration Summary (`agar_calibration`, `n = 1,654`, NVIDIA L4)
- **Single-view original count:** MAE `2.35`, `62 / 1,654` (`3.75%`) large errors (`0.90 ms/plate`; four-view `2.06 ms/plate`).
- **Selected main cheap comparator:** **`image_exposure`** (`46 / 1,489` = `3.09%` accepted large-error rate, `16 / 62` = `25.8%` recall at `10%` review).
- **Candidate stability rules at `10%`:** `stability_raw` (`3.22%`, `22.6%` recall; `2.68%` / `50.0%` recall at `30%`), `stability_scaled` OOF CV (`3.43%`, `17.7%` recall).

### Sealed External Test Cohorts
- **ADBC** (`adbc_external_test`): **369** eligible original plates (`369` image-level groups — no physical plate IDs in source release; uncertainty reported with image-level dependence caveat).
- **Du** (`du_external_test`): **950** eligible original plates from `images.zip` (`MD5 6bd9ccdb6bf5f48a4a44dae7bb6bf06b`; `images_agu.zip` excluded), grouped into **151** isolate clusters (`isolate_id` / `group_id`).

---

## 3. Locked Count, Error, and Referral Definitions

1. **Fixed predicted count for every rule:** The unmodified **original single-view count** (`original_single_view`) produced by `location_cnn_v1` on the padded `320 × 320` RGB plate image (`four_view_mean` also logged for transparency).
2. **Large count error:**
   $$\left|\hat{y} - y\right| \ge \max(5,\; 0.20 \cdot y)$$
   applied to all eligible plates including verified zero-count plates (threshold $= 5$).
3. **Primary review fraction:** **`10%`** ($\text{budget} = \lfloor 0.10 \cdot n \rfloor$). Secondary curve: **`5%, 10%, 15%, 20%, 30%`**.
4. **Deterministic tie-breaking:** Rank by descending score, breaking exact ties by ascending `filename`.

---

## 4. Frozen Review Rules & Source Thresholds (`10%` AGAR Calibration)

| Rule | Category | Frozen Source Cutoff (`score >= cutoff`) | Extra Model Passes |
|---|---|---:|---:|
| `stability_raw` | Primary candidate | `0.80028629` | +3 |
| `stability_scaled` | Primary candidate | `0.06365931` | +3 |
| **`image_exposure`** | **Selected main cheap comparator** | **`0.18890977`** | **0** |
| `spatial_entropy` | Secondary cheap comparator | `4.70159006` | 0 |
| `predicted_count` | Secondary cheap comparator | `4.15223454` | 0 |
| `image_blur` | Secondary cheap comparator | `-5.76890581` | 0 |
| `image_quality` | Secondary cheap comparator | `1.02202447` | 0 |
| `random_review` | Reference | `0.90566533` | 0 |
| `no_review` | Reference | — | 0 |

Frozen `stability_scaled` logistic parameters: `mean = [2.51771050, 0.40332425]`, `std = [1.27071389, 0.31404014]`, `weights = [0.44611247, 0.14435637]`, `intercept = -3.39160523`.

---

## 5. External Evaluation & Uncertainty Protocol (Stage 5)

1. **Separate cohort reporting:** Evaluate **ADBC** (`n = 369`) and **Du** (`n = 950`) completely separately.
2. **Matched-review comparison:** Rank eligible plates by each locked rule and refer top `10%` (plus `5%, 15%, 20%, 30%`). Report accepted large-error rate (numerator/denominator), large-error recall, count MAE, signed bias, median absolute error, and paired differences (`candidate - image_exposure`).
3. **Frozen-threshold transfer test:** Apply each rule's frozen `agar_calibration` cutoff unchanged (`score >= threshold`). Report achieved review fraction (`referred / n`), accepted large-error rate, and large-error recall.
4. **Cluster bootstrap uncertainty:** `2,000` paired cluster bootstrap resamples by `group_id` (`seed = 20261219`), reporting percentile 95% confidence intervals for each rule and for paired differences vs. `image_exposure`. Rankings are recomputed within each resample for matched-fraction tests; thresholds remain fixed for frozen-threshold tests.
5. **Failure audit export:** Export per-plate external CSVs with original count, four-view mean, `view_std`, all scores, error flags, and referral indicators for qualitative false-accept / false-referral inspection.

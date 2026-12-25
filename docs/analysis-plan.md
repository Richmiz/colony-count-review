# Pre-Scoring Analysis Plan (`v0.1.0-protocol` draft)

**Status:** Drafted after frozen AGAR training (`agar-location-v1` and `agar-baseline-full`) and **before** running calibration (`agar_calibration`) or scoring any external test dataset (**ADBC** or **Du**).  
**Rule:** External test cohorts (`adbc_external_test` and `du_external_test`) remain strictly sealed until the calibration bundle receipt and frozen source thresholds from `agar_calibration` are recorded below and this protocol is tagged `v0.1.0-protocol`.

---

## 1. Research Question & Hypotheses

Can a single-image count-stability score identify large automated colony-counting errors better than low-cost image/count rules at an equal manual review fraction across independent plate-image datasets, and does a threshold frozen on the source dataset transfer prospectively?

- **Primary hypothesis:** At the locked review fraction (`10%`), the candidate count-stability rule (`stability_scaled`, with `stability_raw` reported alongside) achieves a lower accepted large-error rate than the single strongest low-cost comparator selected on `agar_calibration`, evaluated separately on **ADBC** and **Du**.
- **Transfer hypothesis:** Applying the source cutoff threshold chosen on `agar_calibration` unchanged to ADBC and Du tests prospective calibration; large shifts in achieved review rate or residual error are a primary scientific finding.
- **Advancement / null criterion:** Advance the stability score as a practical referral method only if it reduces accepted large-error rate over the selected main cheap comparator by at least **2.0 percentage points** (or catches at least **20% more large errors** relative to the cheap baseline) with consistent direction across both ADBC and Du, accounting for group-bootstrap uncertainty and extra 4-view inference time. Otherwise report the bounded negative or neutral result without tuning new scores on the test sets.

---

## 2. Frozen Inputs & Primary Counter

| Artifact | Pinned Identifier / SHA-256 |
|---|---|
| **Frozen split receipt** (`frozen-split-v1/split-receipt.json`) | `377585de728ecfa0ce5b88677e74895a60aad71b68263767da4c8732531889e6` |
| **AGAR staged images** (`colab-runs/agar-development-v1/complete.json`) | `819d3906a9a14310a38dc3bd85d37ff4b11fb4b159130220f34aa586f796fadb` |
| **Primary counter** (`agar-location-v1`, `location_cnn_v1`, epoch 11) | `0088e78e89fce546c0be6d1643338f262a6263609a0c9d7656c09fcec4c09a08` |
| **Whole-image baseline** (`agar-baseline-full`, ResNet-18, epoch 12) | `7a269aaf0f3e7eaa6d77e86fefe8ac725285be867a0f595725230a2c728dc600` |
| **AGAR calibration bundle** (`colab-runs/agar-calibration-v1`) | *To be filled after Stage 4c run before tagging `v0.1.0-protocol`* |

### Development Split Roles (AGAR)
- `agar_train`: **10,180** plates (model fitting only)
- `agar_model_selection`: **1,640** plates (selected `location_cnn_v1` epoch 11, MAE `2.26`, 70 large errors vs. ResNet-18 MAE `5.47`, 296 large errors)
- `agar_calibration`: **1,654** plates (review-rule comparison, main cheap comparator selection, logistic scaling fit, and source cutoff freezing)

### Sealed External Test Cohorts
- **ADBC** (`adbc_external_test`): eligible original plates from Figshare v3 (`369` records in audited manifest).
- **Du** (`du_external_test`): eligible original plates from Zenodo `18256864` (`images.zip` only; `images_agu.zip` excluded; grouped by `isolate_id` / `group_id`).

---

## 3. Locked Count, Error, and Referral Definitions

1. **Fixed predicted count for every rule:** The unmodified **original single-view count** (`original_single_view`) produced by `location_cnn_v1` on the padded `320 × 320` RGB plate image. Every review rule is evaluated against this identical count so cheap comparators incur zero extra forward passes. (`four_view_mean` is also logged for transparency.)
2. **Large count error:**
   $$\left|\hat{y} - y\right| \ge \max(5,\; 0.20 \cdot y)$$
   where $y$ is the verified reference count (including verified zero-count plates, for which the threshold is $5$).
3. **Primary review fraction:** **`10%`** ($\text{budget} = \lfloor 0.10 \cdot n \rfloor$). Secondary sensitivity curve fractions: **`5%, 10%, 15%, 20%, 30%`**.
4. **Deterministic tie-breaking:** Rank plates by descending score, breaking exact ties by ascending `filename` (never by label or count error).

---

## 4. Review Rules Compared

Higher score = higher priority for manual review.

| Rule | Category | Computation | Extra Model Passes |
|---|---|---|---:|
| `stability_raw` | Candidate | $\log(1 + \text{std}_4)$ over `(orig, hflip, vflip, hvflip)` | +3 |
| `stability_scaled` | Candidate | L2-regularized logistic score ($\lambda = 0.01$) on standardized `log1p(original_count)` and `log1p(view_std)` (evaluated via 5-fold group-disjoint CV on calibration; full-fit frozen for external transfer) | +3 |
| `predicted_count` | Cheap comparator | $\log(1 + \hat{y}_{\text{orig}})$ | 0 |
| `image_blur` | Cheap comparator | $-\log(1 + \text{Var}(\nabla^2 I_{\text{ellipse}}))$ inside central plate ellipse | 0 |
| `image_exposure` | Cheap comparator | Fraction of clipped pixels ($\le 5$ or $\ge 250$) inside central plate ellipse | 0 |
| `image_quality` | Cheap comparator | Sum of standardized `image_blur` + `image_exposure` (group-OOF on calibration; full-fit stats frozen for transfer) | 0 |
| `spatial_entropy` | Cheap comparator | Shannon entropy of the normalized $80 \times 80$ predicted rate map from the single original forward pass | 0 |
| `random_review` | Reference | Seeded random ranking (`seed = 20261219`) and analytical expectation | 0 |
| `no_review` | Reference | Accept 100% of plates | 0 |

**Main cheap comparator selection rule:** Pick the single rule among `{predicted_count, image_blur, image_exposure, image_quality, spatial_entropy}` with the lowest accepted large-error rate on `agar_calibration` at `10%` review (tie-break: highest large-error recall, then alphabetical name).

---

## 5. External Evaluation & Uncertainty (Stage 5)

1. **Matched-review comparison:** On ADBC and Du separately, rank eligible plates by each locked rule and refer the top `10%` (plus the secondary curve). Report accepted large-error rate (numerator/denominator), large-error recall, and paired difference vs. the selected main cheap comparator.
2. **Frozen-threshold transfer test:** Apply each rule's frozen `agar_calibration` cutoff threshold unchanged to ADBC and Du. Report the achieved review fraction and accepted large-error rate.
3. **Uncertainty intervals:** 2,000-resample paired cluster bootstrap by `group_id` (preserving isolate/similarity groups). Recompute rankings on each resample for matched-fraction tests; keep cutoffs fixed for frozen-threshold tests. Report ADBC and Du separately.
4. **Compute cost:** Report measured wall-clock single-view vs. four-view inference time per plate alongside error reduction. Do not claim human time savings without direct timing in a laboratory follow-up.

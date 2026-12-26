# Phase 2 Pre-Scoring Analysis Plan (`v0.2.0-protocol` — LOCKED)

**Status:** **LOCKED** after completing Phase 2 training (`agar-fpn-v2-seed0`) and calibration (`agar-calibration-v2`) on frozen AGAR splits and **before** scoring any external cohort with `resnet34_fpn_v2`.  
**Machine-readable config:** [configs/protocol-v0.2.0.json](../configs/protocol-v0.2.0.json).  
**Relationship to Phase 1 (`v0.1.0-protocol`):** Phase 1 results ([docs/analysis-plan.md](analysis-plan.md), `colab-runs/external-eval-v0.1.0/`) are preserved intact and reported as the scratch-counter benchmark. Because ADBC and Du were scored in Phase 1, Phase 2 also adds a **strictly unseen zero-shot food-microbiology cohort** (**baker's yeast `petiteFinder`**, `83` plates, `5,799` expert colony boxes) alongside ADBC and Du.

---

## 1. Phase 2 Design & Hypotheses

Phase 1 showed that a tiny scratch CNN trained without color/scale randomization collapsed under domain shift (`87.3%` large errors on ADBC, `62.5%` on Du), causing flip-only stability to miss silent undercounts. Phase 2 tests whether:

1. **Counter generalization (source-only):** An ImageNet-pretrained **ResNet-34 FPN** at `512 × 512` trained purely on frozen `agar_train` with strong photometric randomization, zoom-out, and 2×2 mosaic stitching dramatically reduces cross-lab counting errors on ADBC, Du, and baker's yeast without seeing a single external image during training.
2. **Error referral under a capable counter:** With photometric + flip TTA (`6` views: original, hflip, vflip, dim `0.80×`, bright `1.20×`, low-contrast `0.75×`), do `tta_std`, `tta_cv`, or `tta_scaled` reduce accepted large-error rate over the source-selected main cheap comparator (**`image_exposure`**) at the locked `10%` review fraction (and across `5–30%` curves)?
3. **Prospective threshold transfer:** How well do the `10%` source thresholds frozen on `agar_calibration` transfer unchanged across veterinary (**ADBC**), clinical (**Du**), and food-relevant baker's yeast (**`petiteFinder`**) imagery?

---

## 2. Verified Phase 2 Source Results (`agar_calibration`, `n = 1,654`, Tesla T4)

| Metric | Phase 1 (`location_cnn_v1`) | Phase 2 (`resnet34_fpn_v2`) | Improvement |
|---|---:|---:|---:|
| **Original single-view MAE** | 2.35 | **1.05** | −55% |
| **Large errors (`/ 1,654`)** | 62 (`3.75%`) | **13 (`0.79%`)** | −79% |
| **Empty plates (`n = 106`) MAE / large errors** | 0.41 / 0 | **0.09 / 0** | −78% MAE |
| **100+ dense plates (`n = 72`) MAE / large errors** | 17.83 / 10 | **5.16 / 0** | **0 / 72** large errors |
| **Best TTA rule at `10%` review** | `stability_raw` (`3.22%`, `22.6%` rec) | **`tta_std` (`0.60%`, `30.8%` rec; `0.00%` / `100%` rec at `30%`)** | Beats all cheap rules |
| **Selected main cheap comparator (`10%`)** | `image_exposure` (`3.09%`, `25.8%` rec) | **`image_exposure` (`0.74%`, `15.4%` rec)** | — |

---

## 3. External Cohorts & Evaluation Protocol

1. **ADBC** (`n = 369`, Figshare v3, veterinary; `369` image-level groups with dependence caveat).
2. **Du** (`n = 950`, Zenodo `18256864` `images.zip` only, clinical; `151` isolate groups).
3. **Baker's yeast `petiteFinder`** (`n = 83`, `5,799` boxes across official `train`/`validate`/`test` split JSONs at commit `dfd8515c...`; strictly unseen zero-shot food-microbiology cohort, also reporting the official `test` subset `n = 17`).

All count definitions (`original_single_view`), error definitions ($|\hat{y} - y| \ge \max(5, 0.20 y)$), tie-breaking (`ascending filename`), `2,000`-resample paired cluster bootstrap CIs (`seed = 20261225`), matched-fraction curves (`5–30%`), and frozen source-threshold transfer tests match Phase 1 for direct apple-to-apple comparison.

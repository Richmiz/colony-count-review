# Phase 3 Pre-Scoring Analysis Plan (`v0.3.0-protocol` — LOCKED)

**Status:** **LOCKED** after completing Phase 3 training (`agar-zip-fpn-v3-seed0`) and calibration (`agar-calibration-v3`) on frozen AGAR splits and **before** running any Phase 3 inference on external cohorts — including the **strictly unseen Rodrigues et al. (`n = 913`) confirmation cohort**.  
**Machine-readable config:** [configs/protocol-v0.3.0.json](../configs/protocol-v0.3.0.json).

---

## 1. Phase 3 Methodological Hypotheses

Phase 2 (`resnet34_fpn_v2`) cut cross-domain MAE by `80.5%` on ADBC and `86.1%` on Du, but exposed two remaining methodological gaps: (i) cross-scanner / cross-lab overcounting from strictly positive `softplus` density leakage across `16,384` empty cells (`60/60` large errors on `petiteFinder`, `91/111` on ADBC), and (ii) prospective threshold breakdown (`24%–86%` review rates under frozen AGAR cutoffs). Phase 3 tests a unified three-pillar methodology:

1. **Zero-Inflated Poisson Spatial FPN (`ZIP-FPN`):** Decoupling foreground occupancy $\pi_{ij} = \sigma(z_{ij})$ from conditional intensity $\lambda_{ij} = \text{softplus}(h_{ij})$ with focal occupancy loss, background-mass sparsity regularization, and source-only textured-background negative synthesis reduces cross-domain overcounting bias and MAE without external training data.
2. **Analytical Single-Pass ZIP Uncertainty (`zip_occ_entropy`, `zip_cv`) vs. 6-View TTA (`tta_cv`) & CDF Fusion:** Single-pass ZIP occupancy uncertainty (`4.58 ms/plate` on L4, **5.4× faster** than 6-view TTA at `24.51 ms/plate`) matches or outperforms cheap baselines (`image_exposure`) and complements photometric TTA via monotone-shift-invariant empirical-CDF fusion.
3. **Unlabeled Conformal Quantile Recalibration (`U-CQR`):** Calibrating the decision cutoff on `m ∈ {15, 30, 50}` **unlabeled** target-lab plates restores the target `10%` review workload across every external cohort without ground-truth labels, while preserving error recall.

---

## 2. Verified Source Results (`agar_calibration`, `n = 1,654`, NVIDIA L4)

| Metric | Phase 1 (`location_cnn_v1`) | Phase 2 (`resnet34_fpn_v2`) | Phase 3 (`zip_resnet34_fpn_v3`) |
|---|---:|---:|---:|
| **Original single-view MAE** | 2.35 | 1.05 | **1.06** (`1.02` TTA mean) |
| **Empty plates (`n = 106`) MAE / large errors** | 0.41 / 0 | 0.09 / 0 | **0.049 / 0** (−45% vs. Phase 2) |
| **Large errors (`/ 1,654`)** | 62 (`3.75%`) | 13 (`0.79%`) | **14 (`0.85%`)** |
| **Single-pass ZIP rule (`zip_occ_entropy`) @ 10% / AUROC / AURC** | — | — | **`0.54%` (`42.9%` rec) / `0.764` / `0.00291`** |
| **6-view `tta_cv` @ 10% / AUROC / AURC** | — | `0.67%` (`23.1%` rec) / `0.682` | **`0.74%` (`21.4%` rec) / `0.734` / `0.00319`** |
| **Selected main cheap comparator (`image_exposure`) @ 10% / AUROC** | `3.09%` (`25.8%` rec) | `0.74%` (`15.4%` rec) | **`0.67%` (`28.6%` rec) / `0.482`** |

---

## 3. External Cohorts & Evaluation Protocol (`score_external_v3.py`)

1. **Progression Benchmarks (evaluated in Phase 1/2, zero training exposure):**
   - **ADBC** (`n = 369`, Figshare v3, veterinary; `369` image-level groups).
   - **Du** (`n = 950`, Zenodo `18256864` `images.zip` only, clinical; `151` isolate groups).
   - **Baker's yeast `petiteFinder`** (`n = 83`, `5,799` boxes, flatbed scanner).
2. **Strictly Unseen Prospective Confirmation Cohort:**
   - **Rodrigues et al.** (`n = 913` eligible plates from Figshare `20109377` v2 `Petri_plates.zip`, MD5 `469be44f1cb79ba70984321cb13c20c4`; frozen manifest [configs/rodrigues-manifest-v1.csv](../configs/rodrigues-manifest-v1.csv), SHA-256 `1f96bfb0...`; `232` *E. coli*, `377` *P. aeruginosa*, `304` *S. aureus*; zero pixel exposure prior to scoring).
3. **Metrics:** Exact single-view count MAE/median AE/bias/large-error rate (with overcount vs. undercount split), matched-fraction (`10%` primary + `5–30%` curve), **AUROC** and **AURC**, frozen AGAR threshold transfer, **U-CQR** (`m = 15, 30, 50`, `500` group-disjoint trials) including unlabeled target-CDF fusion (`zip_occ_tta_ucqr`, `zip_tta_ucqr`, `diffuse_tta_ucqr`), and `2,000`-resample paired cluster bootstrap 95% CIs (`seed = 20261227`).

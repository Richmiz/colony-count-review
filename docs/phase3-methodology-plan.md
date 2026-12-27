# Phase 3 Methodology Plan (`v0.3.0` — ZIP-FPN + Single-Pass Uncertainty + U-CQR)

**Status:** **IN DEVELOPMENT** — Method designed from Phase 1 (`v0.1.0`) and Phase 2 (`v0.2.0`) findings; **Rodrigues (`n = 913`) remains 100% sealed** until Phase 3 training, AGAR calibration, and ablations are locked into `configs/protocol-v0.3.0.json`.

---

## 1. Methodological Motivation (What Phase 2 Solved & What Remained Open)

Phase 2 (`resnet34_fpn_v2`, source-only AGAR training) slashed cross-domain counting MAE by **80.5% on ADBC** (`132.75 → 25.83`) and **86.1% on Du** (`38.23 → 5.31`) and showed that error ranking works across all three external cohorts. Detailed diagnostics of Phase 2 CSVs revealed **two fundamental methodological problems** plus **one unexpected discovery**:

1. **Cross-scanner / cross-lab overcounting from strictly positive density leakage:** On flatbed-scanner baker's yeast (`petiteFinder`), `60 / 60` large errors were overcounts (`+30.36` bias, `0` undercounts); on ADBC, `91 / 111` large errors were overcounts. A plain `softplus` density map has no explicit background-zero gate, allowing small positive haze across `128 × 128 = 16,384` cells to accumulate into dozens of phantom colonies on unfamiliar backgrounds.
2. **Prospective threshold transfer breakdown:** Frozen AGAR `10%` cutoffs produced wild target review fractions (`23.9%–85.5%` for `tta_cv`, `63.7%–100%` for `tta_std`, `0.0%–2.4%` for `image_exposure`).
3. **Zero-overhead spatial dispersion (`diffuse_fraction`) rivals or beats 6-view TTA:** Without a single extra forward pass (`13.9 ms/plate` vs. `67.8 ms/plate`), `diffuse_fraction` achieved **`0.805` AUROC on Du** (beating `tta_cv`'s `0.767`) and **`0.901` AUROC on `petiteFinder`** (`ρ(|err|) = +0.748`). Combining spatial dispersion with photometric TTA via unsupervised rank fusion pushed Du to **`0.821` AUROC** (`82.7%` recall at `30%` review).

---

## 2. Phase 3 Unified Methodology

### Pillar 1 — Zero-Inflated Poisson Spatial FPN (`ZIP-FPN`)
Implemented in [scripts/agar_zip_fpn_v3.py](../scripts/agar_zip_fpn_v3.py) on the exact same frozen `agar_train` (`10,180`) and `agar_model_selection` (`1,640`) splits:
- **Decoupled ZIP spatial head:** Predicts foreground occupancy probability $\pi_{ij} = \sigma(z_{ij})$ and conditional Poisson intensity $\lambda_{ij} = \text{softplus}(h_{ij})$, with expected cell count $\hat{\mu}_{ij} = \pi_{ij}\lambda_{ij}$ and total count $\hat{y} = \sum_{i,j}\hat{\mu}_{ij}$.
- **ZIP composite loss:** Exact Poisson count + conditional spatial NLL on $\hat{\mu}_{ij}$, plus binary focal occupancy loss ($\alpha = 0.75, \gamma = 2.0$, weight `10.0`) on `3×3`-dilated colony masks (including verified empty plates `y = 0`), plus an explicit background-mass sparsity penalty (`0.25 * sum((1 - m_ij) * mu_ij)`).
- **Source-only textured/scanner-border negative synthesis:** On `65%` of zoomed-out training plates, pastes the plate onto synthetic gradients, bench grain, flatbed-scanner speckles, or high-contrast frame borders where the occupancy target is `0`, teaching the occupancy gate to reject unfamiliar non-colony textures.

### Pillar 2 — Analytical Single-Pass ZIP Uncertainty & Hybrid Fusion
By the Law of Total Variance for a Zero-Inflated Poisson grid cell,
$$\operatorname{Var}(Y_{ij}) = \underbrace{\pi_{ij}\lambda_{ij}}_{\text{Poisson aleatoric}} + \underbrace{\pi_{ij}(1 - \pi_{ij})\lambda_{ij}^2}_{\text{Zero-inflation presence ambiguity}}.$$
Normalizing by $(\hat{y} + 1)$ yields two zero-overhead single-pass scores:
- **`zip_cv`:** $\sqrt{\sum_{i,j} \pi_{ij}(1 - \pi_{ij})\lambda_{ij}^2} / (\hat{y} + 1)$
- **`zip_occ_entropy`:** $\sum_{i,j} H_b(\pi_{ij})\lambda_{ij} / (\hat{y} + 1)$

Evaluated alongside `diffuse_fraction`, 6-view photometric `tta_cv`, **unlabeled empirical-CDF rank fusion** (`zip_cv + tta_cv`), and a **3-seed deep ensemble (`seed0`–`seed2`)** baseline.

### Pillar 3 — Unlabeled Conformal Quantile Recalibration (U-CQR)
Implemented in [scripts/ucqr.py](../scripts/ucqr.py):
- Using only $m \in \{15, 30, 50\}$ **unlabeled** plates from the target lab (zero target ground-truth labels), sets the cutoff to the finite-sample conformal order statistic $\hat{\tau}_{m,\alpha} = s_{(\lceil (m+1)(1-\alpha) \rceil)}$.
- Under target-site exchangeability, the achieved review rate follows an exact $\text{Beta}(k, m+1-k)$ predictive distribution centered at $\alpha$.
- For multi-signal fusion, computes empirical CDF percentiles strictly on the $m$ unlabeled target plates before averaging, making fusion invariant to cross-domain score shifts.

---

## 3. Experimental & Validation Protocol

1. **Multi-seed & architectural comparisons (on AGAR + ADBC, Du, `petite_yeast`):**
   - Phase 1 `location_cnn_v1` (scratch baseline)
   - Phase 2 `resnet34_fpn_v2` (`seed0`–`seed2` for multi-seed variance + 3-model deep ensemble uncertainty)
   - Phase 3 `zip_resnet34_fpn_v3` (`seed0`–`seed2` for ZIP-FPN + single-pass `zip_cv` + hybrid + U-CQR)
2. **Strictly unseen prospective confirmation (`v0.3.0-protocol`):**
   - Lock the final Phase 3 model checkpoints, uncertainty rules, and U-CQR parameters in `configs/protocol-v0.3.0.json` **before** scoring [configs/rodrigues-manifest-v1.csv](../configs/rodrigues-manifest-v1.csv) (`n = 913` *E. coli*, *S. aureus*, *P. aeruginosa* plates).
   - Score Rodrigues **once** and report counting MAE/bias, large-error rate, matched-fraction (`5–30%`, AUROC, AURC), frozen-threshold transfer, and U-CQR (`m = 15, 30, 50`) with 2,000-resample bootstrap 95% CIs.

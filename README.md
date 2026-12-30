# Colony Count Review

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb)

Can a colony counter flag large counting errors on unfamiliar plate images? The study will compare ways to choose plates for manual review while keeping the original automated counts and the review fraction fixed.

## Status

- **Phase 1 (`v0.1.0-protocol`, complete & preserved on Drive):** Scratch `location_cnn_v1` achieved `2.35` MAE on AGAR calibration (`3.75%` large errors) but suffered severe domain-shift undercounting on ADBC (`132.75` MAE, `87.3%` large errors) and Du (`38.23` MAE, `62.5%` large errors), where 4-view flip stability performed worse than `image_exposure` and frozen cutoffs broke under shift.
- **Phase 2 (`v0.2.0-protocol`, complete & verified on Drive):** `agar-fpn-v2-seed0` (`resnet34_fpn_v2`) cut `agar_calibration` MAE to **`1.05`** (`0.79%` large errors) and slashed external MAE by **80.5% on ADBC** (`25.83`, `30.1%` large errors) and **86.1% on Du** (`5.31`, `7.9%` large errors). `tta_cv` passed the pre-specified advancement rule across all three cohorts (ADBC, Du, and strictly unseen `petiteFinder` yeast), while zero-overhead single-pass `diffuse_fraction` reached `0.805` AUROC on Du and `0.901` AUROC on `petiteFinder`. However, Phase 2 revealed two open methodological gaps: cross-scanner overcounting (`60/60` large errors on `petiteFinder`) and prospective threshold breakdown (`24%–86%` review rate under frozen AGAR cutoffs).
- **Phase 3 (`v0.3.0-protocol`, complete & verified on Drive):** `agar-zip-fpn-v3-seed0` cut `petiteFinder` yeast MAE by **59%** (`31.51 → 13.00`, overcount bias `+30.36 → +5.24`) and improved ADBC (`25.83 → 24.14`, `27.1%` large errors), while single-pass `zip_occ_entropy` beat 6-view `tta_cv` and `image_exposure` in AUROC/AURC across all 5 cohorts and passed on Rodrigues (`n = 913`, `-2.31 pp`). `U-CQR` restored `~10%` review rates across labs. However, Phase 3 regressed on Du (`7.9% → 21.5%`) and `zip_occ_entropy` missed dense errors (`≥100` colonies).
- **Phase 4 (`0.4.0-design.1`, active Stage 4B/4C counter ablation):** Introduces tolerance-adjusted uncertainty (`132 → 171` total hits, `3 → 31` dense hits on stored V3 predictions), directional failure prediction ([docs/phase4-methodology-plan.md](docs/phase4-methodology-plan.md), [scripts/phase4_risk.py](scripts/phase4_risk.py)), and a 6-arm ResNet-34 FPN ablation ([scripts/agar_phase4_ablation.py](scripts/agar_phase4_ablation.py)) isolating V2/V3 objective × augmentation, background/focal weights, and exact disjoint `8×8` block ZIP/ZINB NLL before Stage 4D/4E out-of-fold directional risk and ConvNeXt-Small challenger evaluation across our 4 zero-training-exposure external datasets. Default Colab job is `p4_fit1_v2obj_v3aug`. See [Colab instructions](docs/colab-guide.md#phase-4-stage-4b4c-controlled-counter-ablation-resnet-34-fpn).


Stage 1 provides a Colab runner and a private Google Drive preflight. The preflight uses a synthetic payload. See [the Colab guide](docs/colab-guide.md) for the two-session check.

## Project layout

- `notebooks/colab_runner.ipynb` runs all Colab jobs and defaults to Phase 4 Stage 4B/4C counter ablation (`p4_fit1_v2obj_v3aug`–`p4_fit6_block_zinb`).
- `scripts/agar_phase4_ablation.py` trains and verifies the 6 controlled Phase 4 counter ablation arms (including exact disjoint `8×8` block ZIP and ZINB NLL + selection overdispersion gate).
- `scripts/phase4_risk.py` and `scripts/phase4_readback.py` implement tolerance-adjusted uncertainty and directional out-of-fold failure risk estimation.
- `scripts/score_external_v3.py` evaluates `zip_resnet34_fpn_v3` under `v0.3.0-protocol` across ADBC, Du, `petiteFinder` yeast, and Rodrigues (`n = 913`) with U-CQR.
- `scripts/calibrate_agar_v3.py` calibrates single-pass ZIP, TTA, and CDF-fused rules on `agar_calibration`.
- `scripts/agar_zip_fpn_v3.py` trains and verifies the Phase 3 Zero-Inflated Poisson Spatial FPN (`seed0`–`seed2`) with single-pass ZIP uncertainty decomposition (`zip_cv`, `zip_occ_entropy`).
- `scripts/ucqr.py` implements Unlabeled Conformal Quantile Recalibration (U-CQR), unlabeled empirical-CDF rank fusion, AURC, and AUROC.
- `scripts/audit_rodrigues_manifest.py` and `configs/rodrigues-manifest-v1.csv` provide the metadata-only frozen manifest (`913` eligible plates) for the sealed Rodrigues confirmation cohort.
- `scripts/score_external_v2.py` evaluates `resnet34_fpn_v2` under `v0.2.0-protocol` across ADBC, Du, and baker's yeast (`petiteFinder`).
- `scripts/calibrate_agar_v2.py` evaluates Phase 2 photometric/internal review rules on `agar_calibration` and freezes source thresholds.
- `scripts/agar_fpn_v2.py` trains and verifies the Phase 2 ResNet-34 FPN counter (`seed0`–`seed2`) with point-exact domain augmentation and local SSD caching.
- `configs/protocol-v0.1.0.json` stores the locked Phase 1 counter hash, calibration parameters, and frozen source thresholds.
- `scripts/score_external_cohorts.py` scores ADBC and Du under `v0.1.0-protocol` with matched-fraction tests, frozen-threshold transfer, and 2,000-resample cluster bootstrap CIs.
- `scripts/calibrate_agar_review.py` evaluates review-ranking rules on `agar_calibration`, selects the main cheap comparator, and freezes source thresholds.
- `scripts/train_agar_baseline.py` and `scripts/agar_location.py` train and verify the ResNet-18 baseline and point-supervised location counter.
- `scripts/pilot_agar_gpu.py` runs the small count model and verifies recovery from Drive.
- `scripts/stage_agar_development.py` stages and verifies the frozen AGAR images.
- `scripts/drive_preflight.py` writes and verifies run receipts.
- `scripts/finalize_dataset_splits.py` screens potential duplicates, groups related images and prepares dataset roles.
- `docs/analysis-plan.md` specifies the pre-scoring protocol before `v0.1.0-protocol`.
- `tests/` covers storage, dataset-grouping, protocol, and calibration checks.
- `data/README.md` lists the planned dataset roles.

Run CPU tests from the repository root with `python -m unittest discover -s tests -v`. Install `requirements-splits.txt` to include the split-screening tests. The notebook installs its pinned job requirements automatically.

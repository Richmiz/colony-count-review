# Colony Count Review

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb)

Can a colony counter flag large counting errors on unfamiliar plate images? The study will compare ways to choose plates for manual review while keeping the original automated counts and the review fraction fixed.

## Status

- **Phase 1 (`v0.1.0-protocol`, complete & preserved on Drive):** Scratch `location_cnn_v1` achieved `2.35` MAE on AGAR calibration (`3.75%` large errors) but suffered severe domain-shift undercounting on ADBC (`132.75` MAE, `87.3%` large errors) and Du (`38.23` MAE, `62.5%` large errors), where 4-view flip stability performed worse than `image_exposure` and frozen cutoffs broke under shift.
- **Phase 2 (`v0.2.0`, in progress):** `agar-fpn-v2-seed0` (ImageNet-pretrained **ResNet-34 FPN** at `512 × 512` with source-only domain augmentation & 2×2 mosaic) finished all 15 epochs on frozen `agar_train`, cutting `agar_model_selection` MAE to **`1.16`** colonies and large errors to **`14 / 1,640` (`0.85%`)** (just `1 / 74` on `100+` dishes). The default job `calibrate_v2` runs Phase 2 calibration on frozen `agar_calibration` (`1,654` plates) to compare relative photometric TTA (`tta_cv`, `tta_std`, `tta_scaled`) against cheap comparators before locking `v0.2.0-protocol` and evaluating on ADBC, Du, and untouched baker's yeast (`petiteFinder`). See [Colab instructions](docs/colab-guide.md#phase-2-calibration-and-threshold-freezing).


Stage 1 provides a Colab runner and a private Google Drive preflight. The preflight uses a synthetic payload. See [the Colab guide](docs/colab-guide.md) for the two-session check.

## Project layout

- `notebooks/colab_runner.ipynb` runs all Colab jobs and defaults to Phase 2 calibration (`calibrate_v2`).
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

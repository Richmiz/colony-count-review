# Colony Count Review

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb)

Can a colony counter flag large counting errors on unfamiliar plate images? The study will compare ways to choose plates for manual review while keeping the original automated counts and the review fraction fixed.

## Status

The default job `calibrate` runs Stage 4c on the frozen `agar_calibration` split (`1,654` plates) using the verified `location_cnn_v1` counter (`agar-location-v1`, epoch 11, selection MAE `2.26`). Both `location_cnn_v1` and the `ResNet-18` whole-image baseline (selection MAE `5.47`) are complete and verified on Drive. External datasets (**ADBC** and **Du**) remain sealed until `v0.1.0-protocol` is tagged. See [the analysis plan](docs/analysis-plan.md) and [Colab instructions](docs/colab-guide.md#stage-4c-calibration-and-threshold-freezing).


Stage 1 provides a Colab runner and a private Google Drive preflight. The preflight uses a synthetic payload. See [the Colab guide](docs/colab-guide.md) for the two-session check.

## Project layout

- `notebooks/colab_runner.ipynb` runs all Colab jobs and defaults to Stage 4c (`calibrate`).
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

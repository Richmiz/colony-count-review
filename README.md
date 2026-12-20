# Colony Count Review

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb)

Can a colony counter flag large counting errors on unfamiliar plate images? The study will compare ways to choose plates for manual review while keeping the original automated counts and the review fraction fixed.

## Status

The default job verifies fresh-runtime recovery for the ResNet-18 whole-image baseline. The subsequent early performance check uses the full frozen AGAR training and model-selection sets. The study design assigns colony-location supervision to the main counter. [Colab instructions](docs/colab-guide.md#resnet-18-baseline)


Stage 1 provides a Colab runner and a private Google Drive preflight. The preflight uses a synthetic payload. See [the Colab guide](docs/colab-guide.md) for the two-session check.

## Project layout

- `notebooks/colab_runner.ipynb` runs all Colab jobs and defaults to ResNet-18 recovery.
- `scripts/pilot_agar_gpu.py` runs the small count model and verifies recovery from Drive.
- `scripts/stage_agar_development.py` stages and verifies the frozen AGAR images.
- `scripts/drive_preflight.py` writes and verifies run receipts.
- `scripts/finalize_dataset_splits.py` screens potential duplicates, groups related images and prepares dataset roles.
- `tests/` covers storage and dataset-grouping checks.
- `data/README.md` lists the planned dataset roles.

Run CPU tests from the repository root with `python -m unittest discover -s tests -v`. Install `requirements-splits.txt` to include the split-screening tests. The notebook installs its pinned job requirements automatically.

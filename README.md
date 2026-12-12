# Colony Count Review

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb)

Can a colony counter flag large counting errors on unfamiliar plate images? The study will compare ways to choose plates for manual review while keeping the original automated counts and the review fraction fixed.

## Status

Stage 2 starts with the [public dataset metadata audit](docs/stage2-data-audit.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/stage2_metadata_audit.ipynb)

Stage 1 provides a Colab runner and a private Google Drive preflight. The preflight uses a synthetic payload. See [the Colab guide](docs/colab-guide.md) for the two-session check.

## Project layout

- `notebooks/colab_runner.ipynb` runs the setup check.
- `scripts/drive_preflight.py` writes and verifies run receipts.
- `tests/` covers a successful restore, mismatches and failed writes.
- `data/README.md` lists the planned dataset roles.

Run the CPU tests from the repository root with `python -m unittest discover -s tests -v`. The script and tests use the Python standard library. The notebook uses the libraries supplied by the managed Colab runtime.

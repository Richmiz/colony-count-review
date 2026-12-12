# Stage 2 public dataset audit

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/stage2_metadata_audit.ipynb)

Click **Run all** in a CPU runtime. Send the dataset summaries and the final receipt shown in the output.

The first pass checks source metadata and writes CSV manifests, a summary, and a checksum receipt into `colony-count-review/stage2/` in the marked Google Drive folder.

| Dataset | First pass | Follow-up |
|---|---|---|
| AGAR | Join COCO image IDs, countability ranges and publisher split lists. Count microbial boxes separately from defects. | Verify image bytes, exact and near duplicates, and any recoverable physical-plate groups. |
| ADBC | Compare the Figshare image listing, COCO boxes and published spreadsheet counts. Flag exact duplicates indicated by repository image checksums. | Read image files, confirm readability, and check duplicates against the other releases. |
| Du | Inventory workbook filenames, reference counts and isolate IDs. Record the released augmentation field. | Join to original images and box labels. Exclude the augmented image archive from the original-image test set. |

This step uses a CPU runtime and downloads metadata only. It leaves all three collections unscored. `metadata_complete` means each metadata job ran and its output was saved. Inspect any discrepancies in the summary before qualifying the data. `metadata_incomplete` retains partial results and error details for troubleshooting.

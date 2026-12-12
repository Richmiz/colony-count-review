# Stage 2 public dataset audit

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb)

Click **Run all** in a CPU runtime. Send the dataset summaries and the final receipt shown in the output.

The first pass checks source metadata and writes CSV manifests, a summary, and a checksum receipt into `colony-count-review/stage2/` in the marked Google Drive folder.

| Dataset | First pass | Follow-up |
|---|---|---|
| AGAR | Join COCO image IDs, countability ranges and publisher split lists. Count microbial boxes separately from defects. | Verify image bytes, exact and near duplicates, and any recoverable physical-plate groups. |
| ADBC | Compare the Figshare image listing, COCO boxes and published spreadsheet counts. Flag exact duplicates indicated by repository image checksums. | Read image files, confirm readability, and check duplicates against the other releases. |
| Du | Inventory workbook filenames, reference counts and isolate IDs. Record the released augmentation field. | Join to original images and box labels. Exclude the augmented image archive from the original-image test set. |

This step uses a CPU runtime and downloads metadata only. It leaves all three collections unscored. `metadata_complete` means each metadata job ran and its output was saved. Inspect any discrepancies in the summary before qualifying the data. `metadata_incomplete` retains partial results and error details for troubleshooting.

## Image-file pass

The same Colab notebook now defaults to the image-file audit. It reuses the saved metadata audit and checks its CSV hashes. Run it on a CPU. The first full pass transfers roughly 43 GB of public data and processes one archive or shard at a time. Colab needs about 6.2 GB or more of free scratch space for the largest input. The original archives can be downloaded again from their pinned sources.

The audit saves image inventories, hashes, Du label comparisons and receipts in `stage2/images-…/` in the marked working Drive folder. A fresh session reopens the same notebook and skips each verified completed archive, batch or shard. An interrupted download or audit repeats from the start of that unit. The notebook keeps the temporary data use bounded and writes the compact audit artifacts to Drive.

The summary distinguishes unreadable images, missing images, label discrepancies, exact file duplicates and visually similar candidates. Review similar candidates before grouping any plates. A perceptual hash can miss some copies or flag different plates with similar layouts. The audit leaves the final splits for review and performs no model scoring.

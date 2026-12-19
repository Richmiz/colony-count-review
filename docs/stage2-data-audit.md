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

The image-file audit reuses the saved metadata audit and checks its CSV hashes. Run it on a CPU. The first full pass transfers roughly 43 GB of public data and processes one archive or shard at a time. Colab needs about 6.2 GB or more of free scratch space for the largest input. The original archives can be downloaded again from their pinned sources.

The audit saves image inventories, hashes, Du label comparisons and receipts in `stage2/images-…/` in the marked working Drive folder. A fresh session reopens the same notebook and skips each verified completed archive, batch or shard. An interrupted download or audit repeats from the start of that unit. The notebook keeps the temporary data use bounded and writes the compact audit artifacts to Drive.

The summary distinguishes unreadable images, missing images, label discrepancies, exact file duplicates and visually similar candidates. Review similar candidates before grouping any plates. A perceptual hash can miss some copies or flag different plates with similar layouts. The audit leaves the final splits for review and performs no model scoring.

## Split finalization

The `finalize_splits` notebook job verifies the completed metadata and image audit, reuses the known byte hashes, and reads the public originals again because the initial audit retained fingerprints only. Allow roughly 43 GB of network transfer for the first pass and at least 512 MiB of reported Drive space for receipts and split artifacts. Completed fingerprint batches and the completed pair search are verified and reused on rerun. This screening run produced a draft for review. The current staging job uses the revised frozen split.

The earlier difference-hash search produced millions of coarse candidates. The second pass checks the middle of each image, compares a perceptual hash and fine texture, and searches mirrored views. It groups visually related images when the inner hash distance is at most 8 and the texture correlation is at least 0.92, or when an earlier coarse candidate has direct texture correlation of at least 0.98. These are prospective, heuristic grouping rules. They can miss genuinely repeated plates or link different plates that look similar. Any group spanning datasets is excluded; the review must consider the largest groups and possible over-grouping before the protocol is locked.

The assignment follows these rules.

- AGAR uses its publisher training partition for training and divides the publisher validation groups deterministically between model selection and calibration. A connected group spanning training and validation keeps its eligible validation images and excludes its training images. Explicitly empty, unassigned images are allocated by group using an 80/10/10 hash-based assignment. Uncountable or unresolved count records are excluded.
- Byte-identical images with agreeing counts retain one eligible representative, preferring publisher validation where applicable. Conflicting counts or cross-dataset duplicates are excluded.
- ADBC and the original Du collection remain external test datasets. Du images from a shared isolate are grouped, including when several isolates become connected through similarity screening. Physical plate identifiers remain unavailable for AGAR and ADBC.

The job produces `split_manifest.csv` (every image and its role or exclusion reason), `similarity_groups_evidence.json` (candidate edges), `split_summary.json` (role sizes, groups, blanks, capture conditions and exclusions), and `split_receipt.json` (verified sizes and SHA-256 hashes), inside `stage2/splits-…/`. `splits_prepared_for_review` indicates the required roles contain retained positive examples and multiple groups. Inspect the counts, group sizes, exclusions and potential grouping errors before accepting the manifest. `split_feasibility_blocked` means the assignment requires investigation. This run performs no model fitting or scoring.

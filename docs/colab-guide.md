# Phase 4 Stage 4B/4C controlled counter ablation (`ResNet-34 FPN`)

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on an **L4 or A100 GPU**, select one of the six controlled Stage 4B/4C ablation arms (matched `seed0 = 20261227`, `15` epochs, frozen AGAR splits), and click **Run all**:

- `p4_fit1_v2obj_v3aug` — V2 Poisson+Spatial objective with V3 augmentation package
- `p4_fit2_v3obj_v2aug` — V3 dual-head objective with V2 augmentation package
- `p4_fit3_v3_nobg` — V3 dual-head with `background_sparsity_weight = 0.0`
- `p4_fit4_v3_nofocal` — V3 dual-head with `occupancy_loss_weight = 0.0`
- `p4_fit5_block_zip` — Exact disjoint `8×8` block Zero-Inflated Poisson NLL (automatically computes selection positive-count excess variance 95% CI to gate Fit 6)
- `p4_fit6_block_zinb` — Exact disjoint `8×8` block Zero-Inflated Negative Binomial NLL (run only if Fit 5 reports `recommend_fit6_zinb = true`)

Private outputs go to `colab-runs/agar-p4-fit*-seed0/` with per-epoch resumable checkpoints, decomposed loss components, and separate backbone/occupancy/rate gradient norms. Wait for `p4_ablation_verified: agar-<arm>-seed0`.

# Phase 3 external scoring & sealed Rodrigues confirmation (`v0.3.0-protocol`)

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a **T4, L4, or A100 GPU**, leave `score_external_v3` selected, and click **Run all**. Authorize the account with the restricted project folder.

The job verifies `configs/protocol-v0.3.0.json`, the frozen AGAR split manifest, the metadata-audited `configs/rodrigues-manifest-v1.csv`, the pinned `agar-zip-fpn-v3-seed0` checkpoint, and the verified `agar-calibration-v3` bundle and CSV on Drive. It scores **ADBC** (`369` plates), **baker's yeast `petiteFinder`** (`83` plates), **strictly unseen Rodrigues et al.** (`913` plates from `Petri_plates.zip`, MD5 and per-file CRC verified), and **Du** (`950` original plates from `images.zip`), saving per-cohort resumable checkpoints to `colab-runs/external-eval-v0.3.0/` before running matched-fraction (`10%` + `5–30%` curve + AUROC/AURC), frozen-threshold transfer, **U-CQR** (`m = 15, 30, 50` unlabeled plates), and `2,000`-resample paired cluster-bootstrap CIs. Wait for `external_eval_v3_verified: external-eval-v0.3.0`.

# Phase 3 calibration and threshold freezing (`ZIP-FPN`)

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a **T4 or L4 GPU** (CPU also works), leave `calibrate_v3` selected, and click **Run all**. Authorize the account with the restricted project folder.

The job verifies the frozen split receipt, AGAR staging receipt, and the pinned `agar-zip-fpn-v3-seed0` checkpoint (`complete-4f0c25cd250f44ec88bbea4a89153e4e-counter.pt`, SHA-256 `52e63cfe...`). It scores all **1,654** frozen `agar_calibration` plates using the unmodified single-view count, compares single-pass ZIP uncertainty (`zip_cv`, `zip_occ_entropy`, `diffuse_fraction`), 6-view photometric TTA (`tta_cv`, `tta_std`, `tta_scaled`), and out-of-fold CDF-fused hybrids (`zip_tta_fused`, `diffuse_tta_fused`) against cheap comparators (`predicted_count`, `image_blur`, `image_exposure`, `image_quality`, `spatial_entropy`), and freezes `10%` source thresholds before locking `v0.3.0-protocol`.

Private outputs go to `colab-runs/agar-calibration-v3/` (`calibration.csv`, `bundle.json`, and `receipt.json`). Wait for `calibration_v3_verified: agar-calibration-v3`.

# Phase 3 Zero-Inflated Poisson Spatial FPN (`ZIP-FPN`)

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on an **L4 or A100 GPU** (T4 also works), leave `zip_fpn_v3_seed0` selected, and click **Run all**. Authorize the account with the restricted project folder.

This job trains the Phase 3 **Zero-Inflated Poisson Spatial FPN (`zip_resnet34_fpn_v3`)** on the exact same frozen `agar_train` (`10,180` plates) and `agar_model_selection` (`1,640` plates) splits for `15` epochs. It replaces the strictly positive `softplus` density map with decoupled foreground-occupancy ($\pi_{ij}$) and conditional-intensity ($\lambda_{ij}$) heads trained with focal occupancy loss, explicit background-mass sparsity regularization, and source-only textured/scanner-border negative synthesis. Private outputs go to `colab-runs/agar-zip-fpn-v3-seed0/` with per-epoch resumable checkpoints. Wait for `zip_fpn_v3_verified: agar-zip-fpn-v3-seed0`. Additional ensemble seeds `zip_fpn_v3_seed1` and `zip_fpn_v3_seed2` (plus Phase 2 `fpn_v2_seed1`/`seed2`) are available in the same dropdown.

# Phase 2 external scoring (ADBC, Du, and baker's yeast)

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a **T4, L4, or A100 GPU**, leave `score_external_v2` selected, and click **Run all**. Authorize the account with the restricted project folder.

The job verifies `configs/protocol-v0.2.0.json`, the frozen split manifest, the pinned `agar-fpn-v2-seed0` checkpoint, and the verified `agar-calibration-v2` bundle on Drive. It scores **ADBC** (`369` plates), strictly unseen **baker's yeast `petiteFinder`** (`83` plates, `5,799` boxes across official pinned split JSONs), and **Du** (`950` original plates from `images.zip`), saving per-cohort checkpoints to `colab-runs/external-eval-v0.2.0/` before running matched-fraction (`10%` + `5–30%` curve), frozen-threshold transfer, and `2,000`-resample paired cluster-bootstrap CIs. Wait for `external_eval_v2_verified: external-eval-v0.2.0`.

# Phase 2 calibration and threshold freezing

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a **T4 or L4 GPU** (CPU also works), leave `calibrate_v2` selected, and click **Run all**. Authorize the account with the restricted project folder.

The job verifies the frozen split receipt, AGAR staging receipt, and the pinned `agar-fpn-v2-seed0` checkpoint (`complete-884b28c37cec4512b80ce62649ba2c17-counter.pt`, SHA-256 `2ceb574e...`). It scores all **1,654** frozen `agar_calibration` plates using the unmodified single-view count as the fixed count for every rule, compares 6-view photometric TTA (`tta_cv`, `tta_std`, `tta_scaled`) against cheap comparators (`predicted_count`, `image_blur`, `image_exposure`, `image_quality`, `spatial_entropy`, `diffuse_fraction`), selects the strongest cheap comparator, and freezes `10%` source cutoff thresholds.

Private outputs go to `colab-runs/agar-calibration-v2/` (`calibration.csv`, `bundle.json`, and `receipt.json`). Wait for `calibration_v2_verified: agar-calibration-v2`.

# Phase 2 domain-generalizing ResNet-34 FPN counter

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on an **L4 or A100 GPU** (T4 also works), leave `fpn_v2_seed0` selected, and click **Run all**. Authorize the account with the restricted project folder.

This job trains a `512 × 512` ImageNet-pretrained **ResNet-34 FPN** (`128 × 128` density grid) for `15` epochs on the exact same frozen `agar_train` (`10,180` plates) and selects the best checkpoint on `agar_model_selection` (`1,640` plates). Source-only domain augmentation (hue/color/channel permutation, blur, vignette, random zoom-out, and 2×2 mosaic stitching) teaches the counter to survive unfamiliar agar colors, lighting, and dense small colonies without touching `agar_calibration` or any external dataset. A local `/tmp` SSD cache accelerates epochs 2–15 after SHA-256 verification.

Private outputs go to `colab-runs/agar-fpn-v2-seed0/` with per-epoch resumable recovery checkpoints. Wait for `fpn_v2_verified: agar-fpn-v2-seed0`. Optional ensemble members `fpn_v2_seed1` and `fpn_v2_seed2` can then be run in the same notebook for 3-model ensemble uncertainty.

# Stage 5 external scoring and analysis

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a **T4 GPU** (or L4/CPU), leave `score_external` selected and click **Run all**. Authorize the account with the restricted project folder.

The job verifies `configs/protocol-v0.1.0.json`, the frozen split manifest, the pinned `location_cnn_v1` checkpoint, and the verified `agar-calibration-v1` bundle on Drive. It downloads ADBC (`369` plates from Figshare v3) and Du (`950` original plates from Zenodo `images.zip`, excluding `images_agu.zip`) into Colab temporary scratch space, verifies every image's SHA-256 against the frozen manifest, runs single-view and four-view inference, and computes matched-fraction (`10%` + curve), frozen-threshold transfer, and `2,000`-resample paired cluster-bootstrap results separately for each cohort.

Private outputs go to `colab-runs/external-eval-v0.1.0/` (`adbc.csv`, `du.csv`, `results.json`, and `receipt.json`), with per-cohort checkpoints so an interrupted run does not repeat a completed cohort. Wait for `external_eval_verified: external-eval-v0.1.0`.

# Stage 4c calibration and threshold freezing

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a **T4 GPU** (or CPU), leave `calibrate` selected and click **Run all**. Authorize the account with the restricted project folder.

The job verifies the frozen split receipt, AGAR staging receipt, and the pinned `location_cnn_v1` checkpoint (`complete-5bd03f793fbe424dbe6f13a3d3c0515a-counter.pt`). It scores all **1,654** `agar_calibration` plates using the unmodified single-view count as the fixed prediction for every review rule, measures single-view vs. four-view inference time, compares stability rules against cheap image/count/entropy comparators (using 5-fold group-disjoint CV for fitted rules), selects the strongest cheap comparator, and freezes source cutoff thresholds at the `10%` review fraction.

Private outputs go to `colab-runs/agar-calibration-v1/` (`calibration.csv`, `bundle.json`, and `receipt.json`). External datasets (**ADBC** and **Du**) are never read or scored. Wait for `calibration_verified: agar-calibration-v1`, then record the bundle hash in [docs/analysis-plan.md](analysis-plan.md) and tag `v0.1.0-protocol` before external scoring.

# Main colony-location counter

Open the [single notebook](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) on a T4 GPU, leave `location_train` selected and use **Run all**. Authorize the account with the restricted project folder. Run only one session at a time.

The job verifies the frozen inputs and downloads the pinned AGAR COCO file (about 67 MB). Only training images supply spatial targets. Each microbial box center contributes one count to an 80 by 80 grid aligned with the padded 320 by 320 image. Overlapping centers accumulate. An invalid center makes the whole plate count-only. The protocol records these exceptions. A convolutional network predicts nonnegative cell counts with a Poisson total loss and a conditional spatial loss. Summing the cells gives the predicted plate count.

Training uses the same 10,180 training plates, 12 epochs and four-view mean absolute error on 1,640 selection plates as the baseline. The lowest selection error wins, breaking ties by earliest epoch. This comparison changes both architecture and supervision. It cannot isolate the effect of locations alone. Calibration and external scoring stay closed.

Private outputs go to `colab-runs/agar-location-v1/`. Each epoch saves a complete recovery checkpoint including the model, optimizer, schedule, random states, history, best epoch and configuration, plus selection predictions. Every selected epoch retains its own weights. Drive sizes and checksums must match before proceeding. After an interruption rerun the same job with matching software and GPU. Work after the last verified epoch can repeat. Preserve the session and investigate any save failure.

The final job reloads the best checkpoint, checks selection error and publishes the counter, predictions and summary. Wait for `location_verified: agar-location-v1`. The earlier jobs below require explicit selection.

# Colab and Drive verification

Use a managed **CPU** runtime. The test writes only a small synthetic file and a JSON receipt under `My Drive/Research/colony-count-review/preflight/`.

Use the same Google account in both sessions. A collaborator can add the shared `colony-count-review` folder as a shortcut directly under **My Drive**. The owner can use the original folder under **My Drive → Research**. The runner accepts either location when it contains the workspace marker. Keep the marker folder in place.

1. [Open the GitHub notebook in Colab](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) Set the job to `drive_preflight` if repeating Stage 1, then click **Run all** in a CPU runtime. Authorize Drive if prompted. The notebook fetches the pinned preflight script from GitHub and creates a run ID automatically.
2. Wait for `write_verified`. Open a fresh CPU runtime and click **Run all** again. The notebook finds the verified write receipt in Drive and restores the same payload.
3. Send the final notebook output to the project maintainer. The expected result is `restore_verified`, with a matching checksum and a different session ID.

The notebook displays the space reported by the Drive mount. Before real training, also check the account storage quota directly.

The local tests simulate Drive on disk. They cannot establish that your account can mount Drive or persist files between Colab sessions. Before training, implement recovery checkpoints that include the full training state, selected model, histories and protocol configuration. A Stage 1 synthetic receipt cannot authorize training shutdown.

## Stage AGAR development images

To repeat staging, open the same GitHub Colab notebook, select `stage_agar`, use a **CPU** runtime, and click **Run all**. Sign in with the account that can edit the restricted project Drive folder. Make that folder visible under `My Drive/colony-count-review` or `My Drive/Research/colony-count-review`, using a shortcut if needed. The runner identifies it by the checksum of the frozen split receipt.

The job verifies the frozen inputs, checks Drive access and available quota, and confirms that a test write can be read through the Drive API. It downloads up to 33.4 GB across 71 source shards, then retains the 13,474 selected full-resolution AGAR training, model-selection and calibration images. The independent test datasets are outside this staging job.

If interrupted, rerun the same job. It checks and reuses completed shard receipts and resumes partial archives. A successful run reports `staged_verified: 13,474 images` after reading back `colab-runs/agar-development-v1/complete.json` through the Drive API. Send that final line, or the error output if the run stops. The verified staged data are the input to the separate AGAR model pilot.

## Run the AGAR GPU pilot

To repeat the original small-counter pilot, open the same GitHub notebook with a **GPU** runtime and select `pilot_agar_gpu`. Sign in with the account that can edit the restricted project folder and click **Run all**.

The pilot uses 256 frozen AGAR training images and 96 AGAR model-selection images. It runs one epoch with a small whole-image count model, measures its mean absolute count error alongside a training-median baseline, and records the GPU and elapsed training and evaluation time. The small sample and short run are intended to check execution and recovery. Calibration and external tests are reserved for later stages.

The job verifies a Drive write before training. It saves the configuration and selected images, model and optimizer state, predictions and metrics in a restricted `colab-runs/agar-gpu-pilot-…` folder. A successful run prints `agar_gpu_pilot_verified` after downloading the checkpoint, loading it into a fresh model and optimizer, and verifying the completion receipt. A rerun restores the same saved epoch. If a save fails, keep the runtime active so a rerun can retry the completed local epoch upload.

## ResNet-18 baseline

1. Select the `resnet_recovery` job on a GPU. Wait for `pilot_verified`, which follows verification of the epoch checkpoint and 16 saved predictions on Drive. If a save fails, keep the runtime active.
2. Use a fresh Colab VM with the same GPU type and software versions. Run the same job. It checks the VM boot ID and replays all 16 selection images, comparing filenames, references, predicted counts and four-view standard deviations exactly. Look for `pilot_restore_verified`.
3. Select `resnet_early_check` in the same notebook. It starts the 12-epoch baseline schedule, trains one epoch on 10,180 AGAR images, saves the checkpoint, and compares predictions on all 1,640 model-selection images. The report gives mean absolute error overall and by capture condition for ResNet-18, the training median, and a fixed classical local-contrast blob counter. The classical method counts components inside a central ellipse using a fixed contrast and area range. The per-image CSV supports paired error inspection. The job stops at `resnet_early_review_verified`.
4. Review the overall errors, bright-image results and largest individual misses before choosing `resnet_continue`. Continuation restores the saved baseline epoch and requires a verified early report. The full job selects its checkpoint by selection MAE and ends before calibration.

This baseline learns from whole-plate counts. The main counter uses annotated colony locations. Neither job here scores the external test sets.

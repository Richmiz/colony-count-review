# Colab and Drive verification

Use a managed **CPU** runtime. The test writes only a small synthetic file and a JSON receipt under `My Drive/Research/colony-count-review/preflight/`.

Use the same Google account in both sessions. A collaborator can add the shared `colony-count-review` folder as a shortcut directly under **My Drive**. The owner can use the original folder under **My Drive → Research**. The runner accepts either location when it contains the workspace marker. Keep the marker folder in place.

1. [Open the GitHub notebook in Colab](https://colab.research.google.com/github/Richmiz/colony-count-review/blob/main/notebooks/colab_runner.ipynb) Set the job to `drive_preflight` if repeating Stage 1, then click **Run all** in a CPU runtime. Authorize Drive if prompted. The notebook fetches the pinned preflight script from GitHub and creates a run ID automatically.
2. Wait for `write_verified`. Open a fresh CPU runtime and click **Run all** again. The notebook finds the verified write receipt in Drive and restores the same payload.
3. Send the final notebook output to the project maintainer. The expected result is `restore_verified`, with a matching checksum and a different session ID.

The notebook displays the space reported by the Drive mount. Before real training, also check the account storage quota directly.

The local tests simulate Drive on disk. They cannot establish that your account can mount Drive or persist files between Colab sessions. Before training, implement recovery checkpoints that include the full training state, selected model, histories and protocol configuration. A Stage 1 synthetic receipt cannot authorize training shutdown.

## Stage AGAR development images

Open the same GitHub Colab notebook, use a **CPU** runtime, and click **Run all**. Sign in with the account that can edit the restricted project Drive folder. Make that folder visible under `My Drive/colony-count-review` or `My Drive/Research/colony-count-review`, using a shortcut if needed. The runner identifies it by the checksum of the frozen split receipt.

The job verifies the frozen inputs, checks Drive access and available quota, and confirms that a test write can be read through the Drive API. It downloads up to 33.4 GB across 71 source shards, then retains the 13,474 selected full-resolution AGAR training, model-selection and calibration images. The independent test datasets are outside this staging job.

If interrupted, rerun the same job. It checks and reuses completed shard receipts and resumes partial archives. A successful run reports `staged_verified: 13,474 images` after reading back `colab-runs/agar-development-v1/complete.json` through the Drive API. Send that final line, or the error output if the run stops. The verified staged data are the input to the separate AGAR model pilot.

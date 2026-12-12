# Colab and Drive verification

Use a managed **CPU** runtime. The test writes only a small synthetic file and a JSON receipt under `My Drive/Research/colony-count-review/preflight/`.

1. After the first GitHub push, open Colab and select **File → Open notebook → GitHub**. Use the repository's GitHub URL and choose `notebooks/colab_runner.ipynb`. Set `JOB = "write"` with a new `RUN_ID` and paste the full SHA of the pushed commit into `CODE_REF`. Review that commit before mounting Drive. The runner checks out that commit and executes its `scripts/drive_preflight.py`.
2. Run the notebook and authorize Google Drive if prompted. The notebook displays the space reported by the mount. For real training, also check the account's storage quota directly. Wait for `write_verified` and retain the displayed run ID.
3. Open a **separate fresh Colab runtime** and use `JOB = "restore"`, the same run ID and the same GitHub commit SHA. Run the notebook again. It copies the payload into fresh Colab temporary storage and verifies its size and hash against the receipt from Drive.
4. Check that Drive contains both `restore-*.json` and `receipt.json` for that run. The notebook records the durable folder. Stage 1's cloud check passes when the receipt shows `restore_verified`, with matching payload and source hashes and a different session ID.

The local tests simulate Drive on disk. They cannot establish that your account can mount Drive or persist files between Colab sessions. Before training, implement recovery checkpoints that include the full training state, selected model, histories and protocol configuration. A Stage 1 synthetic receipt cannot authorize training shutdown.

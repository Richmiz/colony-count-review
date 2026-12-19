"""Run one small AGAR counting epoch and verify its recovery artifact in Drive."""

import csv
import hashlib
import io
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from audit_dataset_metadata import sha_record
from stage_agar_development import FROZEN_RECEIPT_SHA, ROLE_COUNTS, drive_files, frozen_inputs, restricted_runs

STAGING_RECEIPT_SHA = "819d3906a9a14310a38dc3bd85d37ff4b11fb4b159130220f34aa586f796fadb"
CONFIG = {"seed": 413, "train": 256, "selection": 96, "size": 256, "batch_size": 16,
          "epochs": 1, "learning_rate": .001, "model": "three_layer_whole_image_count_regressor"}


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def checksum(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def sample(rows, role, size):
    strata = defaultdict(list)
    for row in rows:
        if row["role"] == role:
            count = int(row["reference_count"])
            band = sum(count >= threshold for threshold in (1, 10, 50, 100))
            strata[row["capture_group"], band].append({
                "name": row["filename"], "count": count, "sha256": row["sha256"], "group": row["group_id"],
            })
    for items in strata.values():
        items.sort(key=lambda item: hashlib.sha256(f"{CONFIG['seed']}:{item['name']}".encode()).digest())
    ordered = list(strata.values())
    selected = [items[i] for i in range(max(map(len, ordered))) for items in ordered if i < len(items)][:size]
    if len(selected) != size:
        raise ValueError(f"Pilot subset is incomplete for {role}.")
    return selected


def prepared_inputs(my_drive):
    for project in (my_drive / "colony-count-review", my_drive / "Research/colony-count-review"):
        frozen = project / "frozen-split-v1"
        receipt = frozen / "split-receipt.json"
        if receipt.is_file() and sha_record(receipt)["sha256"] == FROZEN_RECEIPT_SHA:
            break
    else:
        raise FileNotFoundError("Add the restricted colony-count-review project folder as a My Drive shortcut.")
    _, _, plan = frozen_inputs(frozen)
    stage = project / "colab-runs" / "agar-development-v1"
    stage_receipt = sha_record(stage / "complete.json")
    if stage_receipt["sha256"] != STAGING_RECEIPT_SHA:
        raise ValueError("The staging receipt does not match the verified AGAR run.")
    staged = json.loads((stage / "complete.json").read_bytes())
    if (staged["status"] != "staged_verified" or staged["staged_images"] != sum(ROLE_COUNTS.values())
            or staged["manifest"] != plan["manifest"]):
        raise ValueError("The staging receipt does not cover the frozen development images.")
    with (frozen / "split-manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    picks = {"train": sample(rows, "agar_train", CONFIG["train"]),
             "selection": sample(rows, "agar_model_selection", CONFIG["selection"])}
    a, b = picks.values()
    for field in ("name", "sha256", "group"):
        if {r[field] for r in a} & {r[field] for r in b}:
            raise ValueError(f"Pilot roles overlap by {field}.")
    return stage, plan["manifest"], picks


def counter(torch):
    nn = torch.nn
    return nn.Sequential(nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(64, 1))


def load_data(torch, image_dir, picks):
    from PIL import Image, ImageOps

    images = []
    for row in picks:
        raw = (image_dir / f"agar-{row['name']}").read_bytes()
        if checksum(raw)["sha256"] != row["sha256"]:
            raise OSError(f"Staged image failed integrity check: {row['name']}")
        with Image.open(io.BytesIO(raw)) as original:
            image = ImageOps.pad(ImageOps.exif_transpose(original).convert("RGB"), (CONFIG["size"],) * 2,
                                 method=Image.Resampling.BILINEAR)
            images.append(torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                          .reshape(CONFIG["size"], CONFIG["size"], 3).permute(2, 0, 1))
    return torch.stack(images), torch.tensor([row["count"] for row in picks], dtype=torch.float32)


def fit(torch, train, selection, identity, code_ref, device):
    torch.manual_seed(CONFIG["seed"])
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    model = counter(torch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    batches = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*train),
                                        batch_size=CONFIG["batch_size"], shuffle=True, generator=generator)
    losses = []
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    model.train()
    for images, counts in batches:
        optimizer.zero_grad(set_to_none=True)
        log_count = model(images.to(device).float() / 255).flatten()
        loss = torch.nn.functional.smooth_l1_loss(log_count, counts.to(device).log1p())
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.inference_mode():
        estimates = torch.cat([model(batch.to(device).float() / 255).flatten().expm1().clamp_min(0).cpu()
                               for batch in selection[0].split(CONFIG["batch_size"])])
    if not all(map(math.isfinite, [*losses, *estimates.tolist()])):
        raise ValueError("Pilot produced a non-finite loss or count.")
    truth = selection[1]
    baseline = statistics.median(train[1].tolist())
    metrics = {"losses": losses, "selection_mae": float((estimates - truth).abs().mean()),
               "training_median_count": baseline, "median_baseline_mae": float((truth - baseline).abs().mean()),
               "train_and_eval_seconds": round(time.monotonic() - start, 2)}
    return {"epoch": 1, "identity": identity, "code_ref": code_ref, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
            "loader_rng": generator.get_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            "metrics": metrics, "predictions": estimates.tolist(), "torch_version": str(torch.__version__),
            "device": torch.cuda.get_device_name() if device == "cuda" else device}


def get_bytes(api, file_id):
    from googleapiclient.errors import HttpError

    for attempt in range(6):
        try:
            return api.files().get_media(fileId=file_id).execute(num_retries=2)
        except HttpError as error:
            if error.resp.status not in {404, 429, 500, 502, 503, 504} or attempt == 5:
                raise
            time.sleep(2 ** attempt)


def existing(api, parent, name):
    matches = drive_files(api, f"'{parent}' in parents and name = '{name}'")
    if len(matches) > 1:
        raise ValueError(f"Drive has multiple copies of {name} in the run folder.")
    return matches[0]["id"] if matches else None


def publish(api, parent, name, raw, mime):
    from googleapiclient.http import MediaIoBaseUpload

    file_id = existing(api, parent, name)
    if not file_id:
        media = MediaIoBaseUpload(io.BytesIO(raw), mimetype=mime, resumable=True)
        file_id = api.files().create(body={"name": name, "parents": [parent]}, media_body=media,
                                     fields="id").execute()["id"]
    stored = get_bytes(api, file_id)
    if checksum(stored) != checksum(raw):
        raise OSError(f"Drive bytes differ for {name}. The existing file was preserved.")
    return file_id, stored


def run_colab(my_drive, code_ref):
    import google.auth
    import torch
    from google.colab import auth
    from googleapiclient.discovery import build

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab before running the AGAR pilot.")
    staged, manifest, picks = prepared_inputs(my_drive)
    protocol = {"config": CONFIG, "manifest": manifest, "staging_receipt_sha256": STAGING_RECEIPT_SHA,
                "code_ref": code_ref, "sample": picks}
    identity = checksum(encode(protocol))["sha256"]
    auth.authenticate_user()
    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs = restricted_runs(api)
    folder_name = f"agar-gpu-pilot-{identity[:16]}"
    folder = existing(api, runs, folder_name)
    if not folder:
        folder = api.files().create(body={"name": folder_name, "parents": [runs],
                                         "mimeType": "application/vnd.google-apps.folder"}, fields="id").execute()["id"]
    permissions = api.permissions().list(fileId=folder, fields="nextPageToken,permissions(type,view)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} and p.get("view") != "metadata"
                                                for p in permissions.get("permissions", [])):
        raise PermissionError("Pilot checkpoints require a restricted Drive folder.")
    quota = api.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]
    if quota.get("limit") and int(quota["limit"]) - int(quota["usage"]) < 64 * 1024**2:
        raise OSError("The signed-in Drive account reports less than 64 MiB free for the pilot.")
    publish(api, folder, f"write-probe-{uuid4().hex}.json", encode({"identity": identity}), "application/json")
    protocol_id, _ = publish(api, folder, "protocol.json", encode(protocol), "application/json")
    checkpoint_id = existing(api, folder, "epoch-01.pt")
    if checkpoint_id:
        print("Restoring the existing epoch checkpoint from Drive.", flush=True)
        durable = get_bytes(api, checkpoint_id)
    else:
        local = Path("/content") / f".{folder_name}-epoch-01.pt"
        if not local.exists():
            print(f"Training one GPU epoch on {CONFIG['train']} images; checking {CONFIG['selection']} selection images.", flush=True)
            train, selection = (load_data(torch, staged / "images", rows) for rows in picks.values())
            checkpoint = fit(torch, train, selection, identity, code_ref, "cuda")
            writing = local.with_suffix(".partial")
            torch.save(checkpoint, writing)
            writing.replace(local)
        else:
            print("Retrying the Drive upload from this runtime's completed epoch.", flush=True)
        checkpoint_id, durable = publish(api, folder, "epoch-01.pt", local.read_bytes(), "application/octet-stream")

    restored = torch.load(io.BytesIO(durable), map_location="cpu", weights_only=True)
    if (restored["identity"], restored["code_ref"], restored["epoch"]) != (identity, code_ref, CONFIG["epochs"]):
        raise ValueError("The Drive checkpoint belongs to a different pilot run.")
    model = counter(torch)
    model.load_state_dict(restored["model_state"])
    torch.optim.Adam(model.parameters()).load_state_dict(restored["optimizer_state"])
    checkpoint_record = {"file_id": checkpoint_id, **checksum(durable)}
    metrics = restored["metrics"]
    predictions = [{"filename": row["name"], "reference_count": row["count"], "predicted_count": value}
                   for row, value in zip(picks["selection"], restored["predictions"], strict=True)]
    result = encode({"metrics": metrics, "predictions": predictions, "device": restored["device"],
                     "counts": {name: len(rows) for name, rows in picks.items()}})
    result_id, _ = publish(api, folder, "results.json", result, "application/json")
    complete = {"status": "agar_gpu_pilot_verified", "identity": identity, "epoch": 1,
                "artifacts": {"epoch-01.pt": checkpoint_record, "results.json": {"file_id": result_id, **checksum(result)},
                              "protocol.json": {"file_id": protocol_id, **checksum(encode(protocol))}}}
    publish(api, folder, "complete.json", encode(complete), "application/json")
    print(f"agar_gpu_pilot_verified: 1 epoch, {CONFIG['train']} train / {CONFIG['selection']} selection images.", flush=True)
    print(f"GPU: {restored['device']} | Train and eval: {metrics['train_and_eval_seconds']} s | "
          f"Selection MAE: {metrics['selection_mae']:.2f} | Median baseline MAE: {metrics['median_baseline_mae']:.2f}", flush=True)
    print(f"Verified Drive artifacts: https://drive.google.com/drive/folders/{folder}", flush=True)

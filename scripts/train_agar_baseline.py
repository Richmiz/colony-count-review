"""Train the whole-image baseline or location counter on the frozen AGAR development split."""

import csv
import hashlib
import io
import json
import os
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from agar_checkpoint import artifact, latest_verified, publish, runs_child, verify_receipt
from stage_agar_development import (
    FROZEN_RECEIPT_SHA, ROLE_COUNTS, frozen_inputs, read_json, restricted_runs,
    save_json, sha_record, verify_remote,
)


CONFIG = {
    "study_role": "whole-image baseline", "main_counter_supervision": "colony locations",
    "early_review_epoch": 1,
    "architecture": "resnet18", "epochs": 12, "batch_size": 16, "image_size": 320,
    "learning_rate": 0.001, "weight_decay": 0.0001, "seed": 20261219,
    "role_selection_metric": "MAE of four-view arithmetic mean counts",
    "calibration_features": ["log1p predicted count", "log1p four-view count standard deviation"],
    "calibration_penalty": 0.01, "review_fraction": 0.10,
    "large_error": {"minimum_absolute": 5, "minimum_fraction": 0.20},
}
STAGE_RECEIPT_SHA = "819d3906a9a14310a38dc3bd85d37ff4b11fb4b159130220f34aa586f796fadb"


def build_datasets(inputs, stage, pilot, location=False):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from torch.utils.data import Dataset

    selected, _, plan = frozen_inputs(inputs)
    receipt_path = stage / "complete.json"
    if sha_record(receipt_path)["sha256"] != STAGE_RECEIPT_SHA:
        raise ValueError("The verified AGAR staging receipt is missing or differs from the frozen input.")
    receipt = read_json(receipt_path)
    if (receipt["status"] != "staged_verified" or receipt["manifest"] != plan["manifest"]
            or receipt["staged_images"] != len(selected) or len(receipt["shard_receipts"]) != 71):
        raise ValueError("The staged inventory and frozen manifest disagree.")
    with (inputs / "split-manifest.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    if location:
        from agar_location import training_points, target_map
        points = training_points([r for r in rows if r["role"] == "agar_train"])
    else:
        points = {}

    class Plates(Dataset):
        def __init__(self, records):
            self.records = records
            self.count_only = sorted(r["filename"] for r in records
                                     if r["filename"] in points and points[r["filename"]][1] is None)

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            row = self.records[index]
            name = row["filename"]
            raw = (stage / "images" / f"agar-{name}").read_bytes()
            if hashlib.sha256(raw).hexdigest() != selected[name]:
                raise ValueError(f"Staged image failed checksum verification: {name}")
            with Image.open(io.BytesIO(raw)) as original:
                extra = target_map(points[name], original) if name in points else ()
                image = ImageOps.exif_transpose(original).convert("RGB")
                image = ImageOps.pad(image, (CONFIG["image_size"],) * 2, Image.Resampling.BILINEAR,
                                     color=(128, 128, 128))
                values = np.asarray(image).copy()
            return (torch.from_numpy(values).permute(2, 0, 1), float(row["reference_count"]), name, *extra)

    datasets = {}
    for role, count in ROLE_COUNTS.items():
        records = sorted((row for row in rows if row["role"] == role), key=lambda row: row["filename"])
        if len(records) != count:
            raise ValueError(f"Unexpected number of images for {role}.")
        if pilot:
            by_capture = defaultdict(list)
            for row in records:
                by_capture[row["capture_group"]].append(row)
            records = [group[i] for i in range(max(map(len, by_capture.values())))
                       for group in by_capture.values() if i < len(group)][:16]
        datasets[role] = Plates(records)
    return datasets


def loader(dataset, epoch=None):
    import torch
    generator = torch.Generator().manual_seed(CONFIG["seed"] + (epoch or 0))
    return torch.utils.data.DataLoader(
        dataset, batch_size=CONFIG["batch_size"], shuffle=epoch is not None,
        generator=generator, num_workers=2, pin_memory=True,
    )


def image_tensor(images):
    return images.cuda(non_blocking=True).float().div_(127.5).sub_(1)


def training_epoch(model, optimizer, batches):
    import torch
    model.train()
    total = 0.0
    for images, truth, _ in batches:
        truth = truth.cuda(non_blocking=True).float().log1p()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(image_tensor(images)).flatten()
        loss = torch.nn.functional.smooth_l1_loss(prediction, truth)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite training loss.")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(truth)
    return total / len(batches.dataset)


def predictions(model, batches):
    import torch
    model.eval()
    rows = []
    with torch.inference_mode():
        for images, truth, names in batches:
            x = image_tensor(images)
            estimates = torch.stack([
                model(view).flatten().expm1().clamp(min=0)
                for view in (x, x.flip((-1,)), x.flip((-2,)), x.flip((-1, -2)))
            ])
            if not torch.isfinite(estimates).all():
                raise ValueError("The counter produced a nonfinite estimate.")
            means = estimates.mean(0).cpu().tolist()
            spreads = estimates.std(0, unbiased=False).cpu().tolist()
            for name, target, count, spread in zip(names, truth.tolist(), means, spreads):
                rows.append({"filename": name, "reference_count": int(target),
                             "predicted_count": count, "view_std": spread})
    return rows


def write_predictions(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify_replay(saved, replay):
    if len(saved) != 16 or len(replay) != 16:
        raise ValueError("Incomplete pilot predictions.")
    for expected, actual in zip(saved, replay):
        if (expected["filename"] != actual["filename"]
                or any(float(expected[key]) != actual[key]
                       for key in ("reference_count", "predicted_count", "view_std"))):
            raise ValueError("Restored counter did not reproduce the saved predictions.")


def selection_report(rows, train):
    from statistics import median, mean
    baseline = median(int(row["reference_count"]) for row in train)
    def stats(group):
        if not group:
            return {"n": 0}
        errors = [abs(r["predicted_count"] - r["reference_count"]) for r in group]
        large = sum(e >= max(5, r["reference_count"] / 5) for e, r in zip(errors, group))
        return {"n": len(group), "mae": mean(errors), "large_errors": large,
                "median_baseline_mae": mean(abs(r["reference_count"] - baseline) for r in group)}
    overall = stats(rows)
    budget = len(rows) // 10
    large = overall["large_errors"]
    return {"training_median": baseline, "overall": overall, "review_budget": budget,
            "random_recall": budget / len(rows) if large else None,
            "maximum_recall": min(budget, large) / large if large else None,
            "by_reference_count": {name: stats([r for r in rows if lo <= r["reference_count"] < hi])
                                   for name, lo, hi in [("empty", 0, 1), ("1-20", 1, 21),
                                                        ("21-99", 21, 100), ("100+", 100, float("inf"))]}}


def classical_count(rgb):
    """Count connected local-contrast blobs inside a fixed central plate region."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), 5)
    residual = cv2.absdiff(gray, background)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    inside = ((x - (w - 1) / 2) / (.46 * w)) ** 2 + ((y - (h - 1) / 2) / (.46 * h)) ** 2 <= 1
    mask = ((residual >= 14) & inside).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    return int(((sizes >= 3) & (sizes <= 300)).sum())


def early_performance(api, folder, job, identity, current, datasets):
    from statistics import mean, median

    split = datasets["agar_model_selection"]
    with artifact(job, current, "selection.csv").open(newline="", encoding="utf-8") as source:
        predictions_by_name = {r["filename"]: r for r in csv.DictReader(source)}
    if set(predictions_by_name) != {r["filename"] for r in split.records}:
        raise ValueError("The epoch-one predictions differ from the frozen selection split.")
    fixed = median(int(r["reference_count"]) for r in datasets["agar_train"].records)
    comparisons = []
    for i, record in enumerate(split.records):
        image, target, name = split[i]
        row = predictions_by_name[name]
        if int(row["reference_count"]) != target:
            raise ValueError(f"Reference mismatch for {name}.")
        comparisons.append({"filename": name, "capture_group": record["capture_group"],
                            "reference_count": int(target), "resnet18": float(row["predicted_count"]),
                            "classical": classical_count(image.permute(1, 2, 0).contiguous().numpy()),
                            "training_median": fixed})
    def metrics(group):
        return {"images": len(group), **{method + "_mae": mean(abs(r[method] - r["reference_count"]) for r in group)
                                         for method in ("resnet18", "classical", "training_median")}}
    report = {"epoch": current["completed_epochs"], "overall": metrics(comparisons),
              "by_capture": {c: metrics([r for r in comparisons if r["capture_group"] == c])
                             for c in sorted({r["capture_group"] for r in comparisons})},
              "checkpoint_sha256": sha_record(artifact(job, current, "state.pt"))["sha256"]}
    publish(api, folder, job, "early-review", identity, {
        "comparison.csv": lambda p: write_predictions(p, comparisons),
        "report.json": lambda p: save_json(p, report),
    }, 1)
    return report


def run_colab(my_drive, source_hashes, *, pilot=True, resume=False, location=False):
    if location and (pilot or not resume):
        raise ValueError("The location counter uses a single resumable full job.")
    import google.auth
    from googleapiclient.discovery import build

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    import cv2
    import PIL

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab.")
    for root in (my_drive / "colony-count-review", my_drive / "Research" / "colony-count-review"):
        inputs = root / "frozen-split-v1"
        if (inputs / "split-receipt.json").is_file() and sha_record(inputs / "split-receipt.json")["sha256"] == FROZEN_RECEIPT_SHA:
            break
    else:
        raise FileNotFoundError("Add the restricted project folder as a shortcut to My Drive.")
    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs_id = restricted_runs(api)
    runs = root / "colab-runs"
    probe = runs / f"training-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "training-write-probe", "nonce": uuid4().hex})
    verify_remote(api, runs_id, probe)
    quota = api.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]

    datasets = build_datasets(inputs, runs / "agar-development-v1", pilot, location)
    config = CONFIG.copy()
    if location:
        import agar_location
        if agar_location.SIDE != CONFIG["image_size"] or not quota.get("limit"):
            raise ValueError("Check training geometry and Drive quota before training.")
        config.pop("early_review_epoch")
        config.update(study_role="main counter", architecture="location_cnn_v1",
                      target="microbe box centers", stride=agar_location.STRIDE,
                      objective="Poisson total and conditional multinomial locations",
                      annotations_sha256=agar_location.COCO_SHA,
                      count_only=datasets["agar_train"].count_only)
        print(f"Location training: {len(config['count_only'])} count-only plates.", flush=True)
    identity = {
        "mode": "pilot" if pilot else "full", "config": config, "sources": source_hashes,
        "split_receipt": FROZEN_RECEIPT_SHA, "staging_receipt": STAGE_RECEIPT_SHA,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "opencv": cv2.__version__, "torchvision": str(torchvision.__version__), "pillow": PIL.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    session = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not session:
        raise RuntimeError("Cannot identify this runtime.")
    if not pilot and not location:
        pilot_identity = {**identity, "mode": "pilot"}
        pilot_digest = hashlib.sha256(json.dumps(pilot_identity, sort_keys=True).encode()).hexdigest()
        prior_job = runs / f"agar-baseline-pilot-{pilot_digest[:16]}"
        prior_folder = runs_child(api, runs_id, prior_job.name)
        if prior_folder is None:
            raise RuntimeError("Complete the matching GPU pilot and fresh-runtime restore first.")
        prior = latest_verified(api, prior_folder["id"], prior_job, pilot_identity)
        if not prior or prior["completed_epochs"] != 1:
            raise RuntimeError("Missing verified pilot checkpoint.")
        prior_hash = sha_record(artifact(prior_job, prior, "state.pt"))["sha256"]
        for path in sorted(prior_job.glob("pilot-restore-*-receipt.json")):
            verified = verify_receipt(api, prior_folder["id"], prior_job, path, pilot_identity)
            check = read_json(artifact(prior_job, verified, "restore.json"))
            if (check["saved_session"] != check["restored_session"]
                    and check["state_sha256"] == prior_hash and check["replayed_predictions"] == 16):
                break
        else:
            raise RuntimeError("Complete the matching GPU pilot and fresh-runtime restore first.")

    status = "location_verified" if location else "baseline_verified"
    job = runs / "agar-location-v1" if location else runs / f"agar-baseline-{identity['mode']}-{digest[:16]}"
    job.mkdir(exist_ok=True)
    for _ in range(18):
        target = runs_child(api, runs_id, job.name)
        if target:
            break
        time.sleep(5)
    else:
        raise OSError("The training folder did not appear in the verified Drive destination.")
    permissions = api.permissions().list(fileId=target["id"], fields="nextPageToken,permissions(type)").execute()
    if permissions.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} for p in permissions["permissions"]):
        raise PermissionError("The training directory must have restricted access.")
    if location:
        # Keep a single job across runtimes and reject silent protocol changes.
        from agar_checkpoint import location_protocol, remote_hash_matches
        from stage_agar_development import drive_files
        remote = drive_files(api, f"'{target['id']}' in parents")
        original = job / "protocol.json"
        if original.is_file():
            remote_hash_matches(api, target["id"], original, sha_record(original))
        lock = location_protocol(job, identity, [f["name"] for f in remote])
        if not lock.exists():
            if runs_child(api, target["id"], lock.name) or any(job.glob("*-receipt.json")):
                raise RuntimeError("Existing protocol is not visible on this mount.")
            save_json(lock, identity)
        if read_json(lock) != identity:
            raise ValueError("Location protocol or runtime changed. Restore the matching environment.")
        remote_hash_matches(api, target["id"], lock, sha_record(lock))
        remote = drive_files(api, f"'{target['id']}' in parents")
        receipts = {f["name"] for f in remote if f["name"].endswith("-receipt.json")}
        if receipts != {p.name for p in job.glob("*-receipt.json")}:
            raise OSError("Drive receipts are out of sync. Preserve this run and reconnect Drive.")
    for path in sorted(job.glob("complete-*-receipt.json")):
        verify_receipt(api, target["id"], job, path, identity)
        print(f"{status}: {job.name}. Existing artifacts passed read-back.")
        return

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    model = (agar_location.LocationCounter() if location else
             torchvision.models.resnet18(weights=None, num_classes=1)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    epochs = 1 if pilot else CONFIG["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    current = latest_verified(api, target["id"], job, identity)
    if location and any(n.startswith("epoch-") for n in receipts) and not current:
        raise OSError("No matching verified location checkpoint. Refusing to start over.")
    history = []
    if current:
        state = torch.load(artifact(job, current, "state.pt"), map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] != current["completed_epochs"] or state["epoch"] > epochs:
            raise ValueError("The recovery checkpoint does not match this protocol.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        history = state["history"]
        if len(history) != state["epoch"]:
            raise ValueError("Recovered training history is incomplete.")
        if pilot and state["saved_session"] != session:
            replay = predictions(model, loader(datasets["agar_model_selection"]))
            with artifact(job, current, "selection.csv").open(newline="", encoding="utf-8") as stream:
                saved = list(csv.DictReader(stream))
            verify_replay(saved, replay)
            check = {"replayed_predictions": len(replay), "saved_session": state["saved_session"], "restored_session": session,
                     "state_sha256": sha_record(artifact(job, current, "state.pt"))["sha256"]}
            publish(api, target["id"], job, "pilot-restore", identity, {
                "restore.json": lambda path: save_json(path, check),
            }, 1)
            print(f"pilot_restore_verified: {job.name}.")
            return

    if quota.get("limit"):
        available = int(quota["limit"]) - int(quota["usage"])
        model_bytes = sum(value.numel() * value.element_size() for value in model.state_dict().values())
        largest_epoch = 3 * model_bytes + 4 * 1024**2
        required = (epochs - len(history)) * largest_epoch + (model_bytes if not pilot else 0) + 8 * 1024**2
        if available < required:
            raise OSError("Drive cannot preserve the remaining immutable checkpoints and final model.")

    if not pilot and resume and not location:
        if not history:
            raise RuntimeError("Run the epoch-one performance check before resuming the baseline.")
        for path in sorted(job.glob("early-review-*-receipt.json")):
            review = verify_receipt(api, target["id"], job, path, identity)
            report = read_json(artifact(job, review, "report.json"))
            if report["epoch"] == 1 and (len(history) > 1 or
                    report["checkpoint_sha256"] == sha_record(artifact(job, current, "state.pt"))["sha256"]):
                break
        else:
            raise RuntimeError("A verified epoch-one performance report is required to resume.")
    stop_epoch = epochs if pilot or resume else CONFIG["early_review_epoch"]
    for epoch in range(len(history) + 1, stop_epoch + 1):
        print(f"Training epoch {epoch}/{epochs}", flush=True)
        batches = loader(datasets["agar_train"], epoch)
        loss = (agar_location.train_epoch(model, optimizer, batches, image_tensor) if location
                else training_epoch(model, optimizer, batches))
        selected = predictions(model, loader(datasets["agar_model_selection"]))
        mae = sum(abs(r["predicted_count"] - r["reference_count"]) for r in selected) / len(selected)
        history.append({"epoch": epoch, "train_loss": loss, "selection_mae": mae})
        best = min(history, key=lambda item: (item["selection_mae"], item["epoch"]))["epoch"]
        scheduler.step()
        state = {
            "identity": identity, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(), "history": history, "best_epoch": best,
            "saved_session": session,
        }
        current = publish(api, target["id"], job, f"epoch-{epoch:03d}", identity, {
            "state.pt": lambda path: torch.save(state, path),
            "selection.csv": lambda path: write_predictions(path, selected),
        }, epoch)
        print(f"Epoch {epoch}/{epochs} saved and verified in Drive. Selection MAE {mae:.2f}.", flush=True)

    if pilot:
        print(f"pilot_verified: {job.name}. Reopen this job in a fresh matching GPU runtime to test restore.")
        return
    if not resume:
        for path in sorted(job.glob("early-review-*-receipt.json")):
            reviewed = verify_receipt(api, target["id"], job, path, identity)
            report = read_json(artifact(job, reviewed, "report.json"))
            break
        else:
            if current["completed_epochs"] != 1:
                raise ValueError("Expected the first full-training checkpoint for performance review.")
            report = early_performance(api, target["id"], job, identity, current, datasets)
        print(json.dumps(report, indent=2))
        print(f"resnet_early_review_verified: {job.name}. Review before continuing to epoch two.")
        return
    state = torch.load(artifact(job, current, "state.pt"), map_location="cpu", weights_only=True)
    best_epoch = state["best_epoch"]
    best = None
    for path in sorted(job.glob(f"epoch-{best_epoch:03d}-*-receipt.json")):
        try:
            best = verify_receipt(api, target["id"], job, path, identity)
            break
        except OSError:
            continue
    if best is None:
        raise OSError("The selected counter checkpoint could not be verified.")
    selected_state = torch.load(artifact(job, best, "state.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(selected_state["model"])
    selected = predictions(model, loader(datasets["agar_model_selection"]))
    report = selection_report(selected, datasets["agar_train"].records)
    if abs(report["overall"]["mae"] - history[best_epoch - 1]["selection_mae"]) > 1e-6:
        raise ValueError("Selected model does not reproduce the recorded selection error.")
    publish(api, target["id"], job, "complete", identity, {
        "counter.pt": lambda path: torch.save(selected_state["model"], path),
        "selection.csv": lambda path: write_predictions(path, selected),
        "summary.json": lambda path: save_json(path, {"best_epoch": best_epoch, "history": history,
            "protocol": identity, "selection": report, "recovery": current, "selected": best}),
    }, epochs)
    print(json.dumps(report, indent=2))
    print(f"{status}: {job.name}. Review selection results before calibration.")

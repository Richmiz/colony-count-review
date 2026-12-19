"""Stage the frozen AGAR development split with resumable Drive receipts."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

from audit_dataset_images import HF_DATA, sha_record
from audit_dataset_metadata import AGAR_REV

FROZEN_RECEIPT_SHA = "377585de728ecfa0ce5b88677e74895a60aad71b68263767da4c8732531889e6"
TREE_SHA = "6ce63deb77ddb104b418b3a4b6511b8e2466cf6b69c4ff0f96498742166b6969"
ROLE_COUNTS = {"agar_train": 10180, "agar_model_selection": 1640, "agar_calibration": 1654}
ARCHIVE_BYTES = 33435754164


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    temporary = path.with_name(f".{path.name}-{uuid4().hex}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    if read_json(path) != value:
        raise OSError(f"Drive read-back failed: {path.name}")


def frozen_inputs(folder):
    receipt_path = folder / "split-receipt.json"
    if sha_record(receipt_path)["sha256"] != FROZEN_RECEIPT_SHA:
        raise ValueError("Unexpected frozen split receipt.")
    receipt = read_json(receipt_path)
    if receipt["status"] != "frozen_split":
        raise ValueError("Staging requires a frozen split.")
    for name in ("split-manifest.csv", "split-summary.json"):
        if sha_record(folder / name) != receipt["artifacts"][name]:
            raise ValueError(f"Frozen split artifact changed: {name}")
    tree = folder / "agar_tree.json"
    if sha_record(tree)["sha256"] != TREE_SHA:
        raise ValueError("The pinned AGAR archive listing changed.")
    with (folder / "split-manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["role"] in ROLE_COUNTS]
    selected = {row["filename"]: row["sha256"] for row in rows}
    counts = Counter(row["role"] for row in rows)
    if (counts != ROLE_COUNTS or len(selected) != len(rows)
            or any(row["dataset"] != "agar" or not re.fullmatch(r"\d+\.jpg", row["filename"]) for row in rows)):
        raise ValueError("Unexpected AGAR development inventory.")
    parts = {(row["capture_group"].replace("-", "_"),
              "validation" if row["publisher_split"] == "val" else row["publisher_split"]) for row in rows}
    shards = sorted((item for item in read_json(tree) if item["path"].endswith(".parquet")
                     and (item["path"].split("/")[1], Path(item["path"]).name.split("-")[0]) in parts),
                    key=lambda item: item["path"])
    plan = {"manifest": receipt["artifacts"]["split-manifest.csv"], "images_by_role": dict(counts),
            "archives": len(shards), "upper_bound_download_bytes": sum(item["size"] for item in shards)}
    if plan["archives"] != 71 or plan["upper_bound_download_bytes"] != ARCHIVE_BYTES:
        raise ValueError("Unexpected AGAR archive inventory.")
    return selected, shards, plan


def fetch_archive(shard, archive):
    expected = {"bytes": shard["size"], "sha256": shard["lfs"]["oid"]}
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if not curl:
        raise RuntimeError("curl is required for resumable archive downloads.")
    for attempt in range(3):
        size = archive.stat().st_size if archive.exists() else 0
        if size >= expected["bytes"] and sha_record(archive) != expected:
            archive.rename(archive.with_name(f"{archive.name}.{uuid4().hex}.corrupt"))
            size = 0
        if size < expected["bytes"]:
            if shutil.disk_usage(archive.parent).free < expected["bytes"] - size + 1024**3:
                raise OSError(f"Insufficient Drive space for {archive.name}.")
            result = subprocess.run([
                curl, "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "25",
                "--speed-limit", "1024", "--speed-time", "60", "--max-time", "3600", "--continue-at", "-",
                "--output", str(archive), f"{HF_DATA}/resolve/{AGAR_REV}/{shard['path']}",
            ])
            if result.returncode:
                if attempt == 2:
                    result.check_returncode()
                time.sleep(2 ** (attempt + 1))
                continue
        if sha_record(archive) == expected:
            return
    raise OSError(f"Archive failed SHA-256 verification: {archive.name}")


def extract(archive, selected, output):
    from pyarrow.parquet import ParquetFile

    saved = []
    with ParquetFile(archive) as reader:
        for batch in reader.iter_batches(batch_size=4, columns=["image_id", "image"]):
            for row in batch.to_pylist():
                name = f"{row['image_id']}.jpg"
                if name not in selected:
                    continue
                raw = row["image"]["bytes"]
                if hashlib.sha256(raw).hexdigest() != selected[name]:
                    raise ValueError(f"Original image bytes changed: {name}")
                target = output / "images" / f"agar-{name}"
                if not target.is_file() or sha_record(target)["sha256"] != selected[name]:
                    temporary = output / "tmp" / f"{target.name}.{uuid4().hex}.partial"
                    temporary.write_bytes(raw)
                    temporary.replace(target)
                saved.append(name)
    return sorted(saved)


def stage(output, selected, shards, plan, code_ref):
    for name in ("images", "receipts", "tmp"):
        (output / name).mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Existing staging plan belongs to different inputs.")
    if not plan_path.exists():
        save_json(plan_path, plan)
    completed = set()
    receipt_hashes = {}
    for shard in shards:
        label = shard["path"].removeprefix("data/").replace("/", "-")
        checkpoint = output / "receipts" / f"{label}.json"
        archive = output / "tmp" / label
        identity = {"manifest": plan["manifest"], "archive": shard["lfs"]["oid"]}
        if checkpoint.exists():
            receipt = read_json(checkpoint)
            if any(receipt[key] != value for key, value in identity.items()):
                raise ValueError(f"Receipt belongs to a different input: {label}")
            names = receipt["images"]
        else:
            print(f"Staging {label}", flush=True)
            fetch_archive(shard, archive)
            names = extract(archive, selected, output)
        for name in names:
            if (name in completed or name not in selected
                    or sha_record(output / "images" / f"agar-{name}")["sha256"] != selected[name]):
                raise ValueError(f"Repeated or unverified staged image: {name}")
            completed.add(name)
        if not checkpoint.exists():
            save_json(checkpoint, {**identity, "images": names})
        receipt_hashes[checkpoint.name] = sha_record(checkpoint)
        # The verified shard receipt and images are durable. The archive is recoverable.
        if archive.exists():
            archive.unlink()
        print(f"Verified {label}: {len(completed):,}/{len(selected):,} images", flush=True)
    if completed != selected.keys():
        raise ValueError(f"Staging is incomplete: {len(selected.keys() - completed):,} images missing.")
    files = {path.name for path in (output / "images").iterdir() if path.is_file()}
    if files != {f"agar-{name}" for name in selected}:
        raise ValueError("Staged image directory contains unexpected files.")
    receipt = {"status": "staged_verified", **plan, "staged_images": len(completed),
               "code_ref": code_ref, "agar_revision": AGAR_REV, "shard_receipts": receipt_hashes}
    save_json(output / "complete.json", receipt)
    return receipt


def drive_files(api, query):
    result = []
    token = None
    while True:
        page = api.files().list(q=f"trashed = false and ({query})", pageToken=token,
                                fields="nextPageToken,files(id,name,parents,sha256Checksum,capabilities(canAddChildren))").execute()
        result.extend(page["files"])
        token = page.get("nextPageToken")
        if not token:
            return result


def restricted_runs(api):
    matches = [file for file in drive_files(api, "name = 'split-receipt.json'")
               if file.get("sha256Checksum") == FROZEN_RECEIPT_SHA]
    if len(matches) != 1:
        raise ValueError("Expected one frozen split receipt in the signed-in Drive account.")
    inputs, = matches[0]["parents"]
    project_info = api.files().get(fileId=inputs, fields="name,parents").execute()
    if project_info["name"] != "frozen-split-v1":
        raise ValueError("The verified receipt must be inside frozen-split-v1.")
    project, = project_info["parents"]
    runs, = drive_files(api, f"'{project}' in parents and name = 'colab-runs' and mimeType = 'application/vnd.google-apps.folder'")
    for folder in (project, inputs, runs["id"]):
        access = api.permissions().list(fileId=folder, fields="nextPageToken,permissions(type,view)").execute()
        if access.get("nextPageToken") or any(p["type"] in {"anyone", "domain"} and p.get("view") != "metadata"
                                               for p in access.get("permissions", [])):
            raise PermissionError("Staging requires the restricted project and run folders.")
    if not runs.get("capabilities", {}).get("canAddChildren"):
        raise PermissionError("The signed-in account cannot write to colab-runs.")
    return runs["id"]


def verify_remote(api, parent, path):
    expected = sha_record(path)["sha256"]
    for _ in range(12):
        matches = drive_files(api, f"'{parent}' in parents and name = '{path.name}'")
        if len(matches) == 1 and matches[0].get("sha256Checksum") == expected:
            remote = api.files().get_media(fileId=matches[0]["id"]).execute()
            if hashlib.sha256(remote).hexdigest() == expected:
                return
        time.sleep(5)
    raise OSError(f"Drive API read-back failed: {path.name}")


def run_colab(my_drive, code_ref):
    import google.auth
    from google.colab import auth
    from googleapiclient.discovery import build

    candidates = (my_drive / "colony-count-review", my_drive / "Research/colony-count-review")
    for project in candidates:
        inputs = project / "frozen-split-v1"
        receipt = inputs / "split-receipt.json"
        if receipt.is_file() and sha_record(receipt)["sha256"] == FROZEN_RECEIPT_SHA:
            break
    else:
        raise FileNotFoundError("The restricted project with the frozen split is missing. Add its shortcut to My Drive.")
    selected, shards, plan = frozen_inputs(inputs)

    auth.authenticate_user()
    credentials, _ = google.auth.default()
    api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    runs_id = restricted_runs(api)
    runs = project / "colab-runs"
    if not runs.is_dir():
        raise FileNotFoundError("The restricted project has no mounted colab-runs folder.")
    output = runs / "agar-development-v1"
    quota = api.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]
    if quota.get("limit") and not (output / "complete.json").exists():
        already_stored = sum(p.stat().st_size for folder, pattern in (("images", "agar-*.jpg"), ("tmp", "*.parquet"))
                             for p in (output / folder).glob(pattern))
        need = max(0, ARCHIVE_BYTES - already_stored) + 2 * 1024**3
        free = int(quota["limit"]) - int(quota["usage"])
        print(f"Drive quota: {free / 1024**3:.1f} GiB free, {need / 1024**3:.1f} GiB conservatively reserved.", flush=True)
        if free < need:
            raise OSError("The signed-in Drive account reports insufficient staging quota.")
    probe = runs / f"drive-readback-{uuid4().hex}.json"
    save_json(probe, {"purpose": "agar_staging_write_probe", "nonce": uuid4().hex, "code_ref": code_ref})
    verify_remote(api, runs_id, probe)
    print("Verified frozen inputs and a Drive write through the Drive API.", flush=True)

    stage(output, selected, shards, plan, code_ref)
    staged_folder, = drive_files(api, f"'{runs_id}' in parents and name = 'agar-development-v1' and mimeType = 'application/vnd.google-apps.folder'")
    verify_remote(api, staged_folder["id"], output / "complete.json")
    print(f"staged_verified: {len(selected):,} images. Drive receipt: {output / 'complete.json'}", flush=True)

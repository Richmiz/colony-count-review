"""Publish immutable training checkpoints and verify Drive read-back."""

from pathlib import Path
from uuid import uuid4

from stage_agar_development import drive_files, read_json, save_json, sha_record


def runs_child(api, parent, name):
    matches = drive_files(api, f"'{parent}' in parents and name = '{name}'")
    if len(matches) > 1:
        raise ValueError(f"Drive contains duplicate entries named {name}.")
    return matches[0] if matches else None


def location_protocol(run, identity, remote_names):
    """Allow one fresh environment after the initial setup stopped before epoch one."""
    original = run / "protocol.json"
    fresh = run / "protocol-start.json"
    names = [p.name for p in run.iterdir()]
    for path in (original, fresh):
        if (path.name in names) != (path.name in remote_names) or remote_names.count(path.name) > 1:
            raise OSError("Protocol files disagree with Drive. Check the project mount.")
    if fresh.exists():
        lock = fresh
    elif original.exists() and read_json(original) != identity:
        if names != [original.name] or remote_names != [original.name]:
            raise ValueError("Existing location artifacts detected. Preserve the original run and runtime.")
        saved = read_json(original)
        runtime = {"python", "torch", "opencv", "torchvision", "pillow", "cuda", "gpu"}
        previous = {"git_commit": "a494a4c4a0dedbe5da034438921dab3d6c549c42"}
        if saved["sources"] != previous and saved["sources"] != identity["sources"]:
            raise ValueError("Unknown previous location code revision.")
        for key in (saved.keys() | identity.keys()) - runtime - {"sources"}:
            if saved.get(key) != identity.get(key):
                raise ValueError(f"Frozen location protocol changed: {key}")
        changes = {k: (saved.get(k), identity.get(k)) for k in sorted(runtime)
                   if saved.get(k) != identity.get(k)}
        print(f"No saved training artifacts. Runtime changes (previous, current): {changes}", flush=True)
        lock = fresh
    elif not original.exists() and (names or remote_names):
        raise OSError("Missing location protocol in a nonempty run.")
    else:
        lock = original
    if lock.exists():
        saved = read_json(lock)
        if saved != identity:
            changes = {k: (saved.get(k), identity.get(k)) for k in saved.keys() | identity.keys()
                       if saved.get(k) != identity.get(k)}
            raise ValueError(f"Restore the saved location environment (saved, current): {changes}")
    return lock


def remote_hash_matches(api, parent, path, expected, *, wait=True):
    from time import sleep

    for _ in range(18 if wait else 1):
        remote = runs_child(api, parent, path.name)
        if remote and remote.get("sha256Checksum") == expected["sha256"]:
            metadata = api.files().get(fileId=remote["id"], fields="size,sha256Checksum,parents").execute()
            if (int(metadata.get("size", -1)) == expected["bytes"]
                    and metadata.get("sha256Checksum") == expected["sha256"]
                    and parent in metadata.get("parents", [])):
                return remote["id"]
        if wait:
            sleep(5)
    raise OSError(f"Drive size or checksum verification failed for {path.name}.")


def verify_receipt(api, parent, run, receipt_path, expected_identity):
    receipt = read_json(receipt_path)
    if receipt["identity"] != expected_identity:
        raise ValueError("Checkpoint receipt belongs to a different run or protocol.")
    remote_hash_matches(api, parent, receipt_path, sha_record(receipt_path), wait=False)
    for name, expected in receipt["artifacts"].items():
        if Path(name).name != name:
            raise ValueError("Checkpoint receipt contains an invalid filename.")
        path = run / name
        record = {k: expected[k] for k in ("bytes", "sha256")}
        if sha_record(path) != record:
            raise OSError(f"Local checkpoint read-back failed for {name}.")
        if remote_hash_matches(api, parent, path, record, wait=False) != expected["drive_id"]:
            raise OSError(f"Drive file identity changed for {name}.")
    return receipt


def publish(api, parent, run, label, identity, writers, completed_epochs):
    attempt = uuid4().hex
    artifacts = {}
    for suffix, writer in writers.items():
        path = run / f"{label}-{attempt}-{suffix}"
        writer(path)
        expected = sha_record(path)
        drive_id = remote_hash_matches(api, parent, path, expected)
        artifacts[path.name] = {**expected, "drive_id": drive_id}
    receipt_path = run / f"{label}-{attempt}-receipt.json"
    save_json(receipt_path, {"identity": identity, "completed_epochs": completed_epochs, "artifacts": artifacts})
    remote_hash_matches(api, parent, receipt_path, sha_record(receipt_path))
    return verify_receipt(api, parent, run, receipt_path, identity)


def latest_verified(api, parent, run, identity):
    candidates = []
    for path in run.glob("epoch-*-receipt.json"):
        try:
            number = int(path.name.split("-")[1])
            data = read_json(path)
            if data["identity"] == identity and data["completed_epochs"] == number:
                candidates.append((number, path))
        except (KeyError, ValueError):
            continue
    for number, path in sorted(candidates, reverse=True):
        try:
            data = verify_receipt(api, parent, run, path, identity)
        except OSError as error:
            print(f"Skipping unverifiable epoch {number}: {error}", flush=True)
            continue
        return data
    if candidates:
        raise OSError("No existing epoch checkpoint passed verification. Preserve the run for investigation.")
    return None


def artifact(run, receipt, suffix):
    matches = [run / name for name in receipt["artifacts"] if name.endswith(f"-{suffix}")]
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} artifact in the verified receipt.")
    return matches[0]

"""Verify a small synthetic payload across independent Colab sessions."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import uuid
from pathlib import Path


def fingerprint(path):
    with path.open("rb") as stream:
        return {"size": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def preflight(job, root, run_id, session_id, code_ref=""):
    for identifier in (run_id, session_id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", identifier):
            raise ValueError("Run and session IDs must be simple names.")
    if code_ref and not re.fullmatch(r"[a-f0-9]{40}", code_ref):
        raise ValueError("Use a full lowercase Git commit SHA.")
    run = Path(root) / "preflight" / run_id
    payload = run / "synthetic.bin"
    receipt_path = run / "receipt.json"
    source = {"code_ref": code_ref, "script": fingerprint(Path(__file__))}
    if job == "write":
        run.mkdir(parents=True, exist_ok=False)
        sample = b"Colony Count Review Stage 1\n" + uuid.uuid4().bytes
        expected = {"size": len(sample), "sha256": hashlib.sha256(sample).hexdigest()}
        with payload.open("xb") as stream:
            stream.write(sample)
        if fingerprint(payload) != expected:
            raise ValueError("Drive read-back disagrees with the original bytes.")
        receipt = {
            "stage": "stage1_synthetic_preflight", "status": "write_verified",
            "run_id": run_id, "write_session": session_id, "payload": expected,
            "source": source,
        }
        write_json(receipt_path, receipt)
        if json.loads(receipt_path.read_text(encoding="utf-8")) != receipt:
            raise ValueError("Drive did not return the same write receipt.")
        return receipt
    if job != "restore":
        raise ValueError("Use write or restore.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("stage"), receipt.get("status"), receipt.get("run_id")) != (
        "stage1_synthetic_preflight", "write_verified", run_id
    ):
        raise ValueError("This run does not have a verified Stage 1 write receipt.")
    if receipt["write_session"] == session_id:
        raise ValueError("Run restore in a separate session.")
    if receipt["source"] != source:
        raise ValueError("Restore requires the original source and commit SHA.")
    with tempfile.TemporaryDirectory() as tmp:
        restored = Path(tmp) / payload.name
        shutil.copyfile(payload, restored)
        if fingerprint(restored) != receipt["payload"]:
            raise ValueError("Restored bytes do not match the saved receipt.")
    result = {
        **receipt, "status": "restore_verified", "restore_session": session_id,
        "write_receipt": fingerprint(receipt_path),
    }
    restore_path = run / f"restore-{session_id}.json"
    write_json(restore_path, result)
    if json.loads(restore_path.read_text(encoding="utf-8")) != result:
        raise ValueError("Drive did not return the same restore receipt.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("write", "restore"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--code-ref", default="")
    options = parser.parse_args()
    result = preflight(options.job, options.root, options.run_id, options.session_id, options.code_ref)
    print(json.dumps({**result, "drive_folder": str(options.root / "preflight" / options.run_id)}, indent=2))


if __name__ == "__main__":
    main()

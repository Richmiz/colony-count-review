"""Audit public image bytes and candidate duplicates without scoring a model."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

from audit_dataset_metadata import AGAR_REV, FIGSHARE, download, sha_record


HF_DATA = "https://huggingface.co/datasets/leodriesch/agar"
DU_FILES = {
    "images.zip": (5567573405, "6bd9ccdb6bf5f48a4a44dae7bb6bf06b"),
    "label.zip": (2649065613, "c6623359f5a162d625cad122148253ab"),
}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def digest(raw, algorithm="sha256"):
    return hashlib.new(algorithm, raw, usedforsecurity=False).hexdigest()


def fetch_large(url, target, size, checksum, algorithm):
    if shutil.disk_usage(target.parent).free < size + 512 * 1024**2:
        raise OSError(f"Insufficient Colab scratch space for {target.name}.")
    for attempt in range(3):
        hasher = hashlib.new(algorithm, usedforsecurity=False)
        count = 0
        try:
            with urlopen(Request(url, headers={"User-Agent": "colony-count-review audit"}), timeout=60) as source:
                with target.open("wb") as output:
                    for block in iter(lambda: source.read(4 * 1024**2), b""):
                        count += len(block)
                        if count > size:
                            raise ValueError(f"Download exceeds published size: {target.name}")
                        hasher.update(block)
                        output.write(block)
            if count != size or hasher.hexdigest() != checksum:
                raise ValueError(f"Published checksum or size mismatch: {target.name}")
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def inspect_image(raw, filename):
    from PIL import Image, ImageOps

    row = {"filename": filename, "sha256": digest(raw), "bytes": len(raw)}
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            row["width"], row["height"] = image.size
            thumb = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = list(thumb.getdata())
            value = 0
            for y in range(8):
                for x in range(8):
                    i = y * 9 + x
                    value = (value << 1) | (pixels[i] > pixels[i + 1])
            row["dhash"] = f"{value:016x}"
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def checkpoint(run, unit, identity, work):
    folder = run / unit
    receipt_path = folder / "receipt.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        artifact = folder / "records.json"
        if receipt["identity"] != identity or receipt["records"] != sha_record(artifact):
            raise ValueError(f"Saved checkpoint failed verification for {unit}.")
        print(f"Using verified checkpoint {unit}", flush=True)
        return json.loads(artifact.read_text(encoding="utf-8"))

    print(f"Auditing {unit}", flush=True)
    rows = work()
    if not rows:
        raise ValueError(f"No entries read for {unit}.")
    # Use a separate attempt so a session failure cannot overwrite a previous attempt.
    attempt = run / f".{unit}-{uuid4().hex[:8]}"
    attempt.mkdir(exist_ok=False)
    raw = (json.dumps(rows, separators=(",", ":")) + "\n").encode()
    artifact = attempt / "records.json"
    artifact.write_bytes(raw)
    expected = {"bytes": len(raw), "sha256": digest(raw)}
    if expected != sha_record(artifact):
        raise ValueError(f"Drive read-back failed for {unit}.")
    receipt = {"identity": identity, "records": expected}
    temp_receipt = attempt / "receipt.json"
    temp_receipt.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    if json.loads(temp_receipt.read_text(encoding="utf-8")) != receipt:
        raise ValueError(f"Drive receipt read-back failed for {unit}.")
    attempt.rename(folder)
    if sha_record(folder / "records.json") != expected:
        raise ValueError(f"Published checkpoint failed verification for {unit}.")
    print(f"Saved {unit}: {len(rows)} records", flush=True)
    return rows


def agar_shard(shard, inspect=inspect_image):
    import pyarrow.parquet as pq

    path = shard["path"]
    lfs = shard["lfs"]
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "agar.parquet"
        fetch_large(f"{HF_DATA}/resolve/{AGAR_REV}/{path}", local, shard["size"], lfs["oid"], "sha256")
        rows = []
        with pq.ParquetFile(local) as reader:
            for batch in reader.iter_batches(batch_size=8, columns=["image_id", "image"]):
                for item in batch.to_pylist():
                    name = f"{item['image_id']}.jpg"
                    rows.append(inspect(item["image"]["bytes"], name))
    return rows


def adbc_batch(entries, inspect=inspect_image):
    from concurrent.futures import ThreadPoolExecutor

    def read(entry):
        raw, _ = download(entry["download_url"], entry["computed_md5"], entry["size"])
        return inspect(raw, entry["name"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(read, entries))


def du_archive(name, inspect=inspect_image):
    size, checksum = DU_FILES[name]
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / name
        fetch_large(
            f"https://zenodo.org/api/records/18256864/files/{name}/content",
            archive, size, checksum, "md5",
        )
        with zipfile.ZipFile(archive) as release:
            if name == "images.zip":
                rows = []
                for member in release.infolist():
                    path = Path(member.filename)
                    if not member.is_dir() and path.suffix.lower() in IMAGE_TYPES and "__MACOSX" not in path.parts:
                        rows.append(inspect(release.read(member), path.name))
                return rows

            rows = []
            for member in release.infolist():
                path = Path(member.filename)
                if path.suffix.lower() != ".json" or "labelme_json" not in path.parts:
                    continue
                obj = json.loads(release.read(member))
                if not isinstance(obj, dict) or not isinstance(obj.get("shapes"), list) or not obj.get("imagePath"):
                    raise ValueError(f"Invalid Du Labelme record: {path.name}")
                filename = obj["imagePath"].replace(chr(92), "/").rsplit("/", 1)[-1]
                if path.stem != Path(filename).stem:
                    raise ValueError(f"Du label name conflict: {path.name}")
                rows.append({"filename": filename, "boxes": len(obj["shapes"]),
                             "shape_types": sorted({s.get("shape_type", "unknown") for s in obj["shapes"]})})
            return rows


def metadata_tables(root):
    for folder in sorted((root / "stage2").glob("metadata-*"), reverse=True):
        receipt_path = folder / "receipt.json"
        if not receipt_path.exists():
            continue
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "metadata_audit_saved" or receipt.get("audit_status") != "metadata_complete":
            continue
        tables = {}
        for dataset in ("agar", "adbc", "du"):
            name = f"{dataset}_metadata.csv"
            path = folder / name
            if receipt["artifacts"].get(name) != sha_record(path):
                raise ValueError(f"Metadata checksum changed: {name}")
            with path.open(encoding="utf-8", newline="") as stream:
                tables[dataset] = list(csv.DictReader(stream))
        return tables, {"run_id": folder.name, "receipt": sha_record(receipt_path)}
    raise FileNotFoundError("A complete Stage 2 metadata audit receipt was not found in Drive.")


def duplicates(images, near_distance=4):
    exact = defaultdict(list)
    bands = defaultdict(list)
    near = []
    for index, row in enumerate(images):
        exact[row["sha256"]].append(index)
        if not row.get("dhash"):
            continue
        value = int(row["dhash"], 16)
        keys = [(band, (value >> (8 * band)) & 255) for band in range(8)]
        candidates = set(itertools.chain.from_iterable(bands[key] for key in keys))
        for other in sorted(candidates):
            prior = images[other]
            if prior["sha256"] == row["sha256"]:
                continue
            gap = (value ^ int(prior["dhash"], 16)).bit_count()
            if gap <= near_distance:
                near.append((other, index, gap))
        for key in keys:
            bands[key].append(index)
    return [ids for ids in exact.values() if len(ids) > 1], near


def simple_index(rows):
    output = {}
    for row in rows:
        name = row["filename"].casefold()
        if name in output and row != output[name]:
            raise ValueError(f"Conflicting duplicate name: {name}")
        output[name] = row
    return output


def check_inventory(images, references):
    exact = simple_index(images)
    expected = simple_index(references)
    return {
        "observed_rows": len(images), "unique_images": len(exact), "expected_images": len(expected),
        "missing": sorted(expected.keys() - exact.keys()), "extra": sorted(exact.keys() - expected.keys()),
        "decode_errors": [r for r in exact.values() if "error" in r],
    }


def du_join(images, labels, references):
    inv = check_inventory(images, references)
    actual, labeled, expected = map(simple_index, (images, labels, references))
    failures = []
    for name in sorted(actual.keys() & expected.keys()):
        label = labeled.get(name)
        count = int(expected[name]["reference_count"])
        if label is None or label["boxes"] != count or label["shape_types"] != ["rectangle"]:
            failures.append({"filename": name, "workbook_count": count, "annotation": label})
    return {
        **inv, "label_entries": len(labeled), "unmatched_labels": sorted(labeled.keys() - actual.keys()),
        "label_count_or_shape_disagreements": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code-ref", required=True)
    options = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", options.code_ref):
        raise ValueError("Use the exact Git commit SHA.")
    tables, metadata = metadata_tables(options.root)
    run = options.root / "stage2" / f"images-{options.code_ref[:12]}-{metadata['receipt']['sha256'][:12]}"
    if shutil.disk_usage(options.root).free < 256 * 1024**2:
        raise OSError("The project Drive mount reports less than 256 MiB free for audit output.")
    run.mkdir(parents=True, exist_ok=True)
    print(f"Image audit checkpoints: {run}", flush=True)

    image_sets = {
        "agar": [], "adbc": [],
        "du": checkpoint(run, "du-images", DU_FILES["images.zip"][1], lambda: du_archive("images.zip")),
    }
    labels = checkpoint(run, "du-labelme", DU_FILES["label.zip"][1], lambda: du_archive("label.zip"))

    listing, archive_identity = download(FIGSHARE)
    entries = sorted((r for r in json.loads(listing)["files"] if r["name"].lower().endswith(".jpg")),
                     key=lambda r: r["name"])
    for offset in range(0, len(entries), 24):
        batch = entries[offset:offset + 24]
        image_sets["adbc"].extend(checkpoint(run, f"adbc-{offset:03d}", archive_identity["sha256"],
                                            lambda: adbc_batch(batch)))

    tree, _ = download(f"https://huggingface.co/api/datasets/leodriesch/agar/tree/{AGAR_REV}/data?recursive=true&expand=false")
    shards = [r for r in json.loads(tree) if r["path"].endswith(".parquet")]
    if len(shards) != 71:
        raise ValueError(f"Expected 71 pinned AGAR shards, found {len(shards)}.")
    for shard in sorted(shards, key=lambda r: r["path"]):
        unit = "agar-" + shard["path"].removeprefix("data/").replace("/", "-").removesuffix(".parquet")
        image_sets["agar"].extend(checkpoint(run, unit, shard["lfs"]["oid"], lambda: agar_shard(shard)))

    inventories = {key: check_inventory(rows, tables[key]) for key, rows in image_sets.items() if key != "du"}
    inventories["du"] = du_join(image_sets["du"], labels, tables["du"])
    images = []
    for key, rows in image_sets.items():
        images.extend({"dataset": key, **row} for row in simple_index(rows).values())
    exact, near = duplicates(images)

    def identify(index):
        r = images[index]
        return f"{r['dataset']}:{r['filename']}"

    groups = [[identify(i) for i in group] for group in exact]
    proposals = [{"a": identify(a), "b": identify(b), "distance": d} for a, b, d in near]
    summary = {
        "status": "image_audit_complete",
        "code_ref": options.code_ref,
        "metadata": metadata,
        "inventories": inventories,
        "exact_groups": groups,
        "cross_dataset_exact_groups": sum(len({i.split(":", 1)[0] for i in group}) > 1 for group in groups),
        "near_candidate_count": len(proposals),
        "cross_dataset_near_candidates": sum(r["a"].split(":", 1)[0] != r["b"].split(":", 1)[0] for r in proposals),
        "notes": "Near-duplicate pairs require review. No model scoring or split lock performed.",
    }
    checkpoint(run, "near-duplicate-candidates", options.code_ref, lambda: [{"pairs": proposals}])
    checkpoint(run, "audit-summary", options.code_ref, lambda: [summary])
    print(f"Audit folder: {run}", flush=True)
    print(json.dumps({**summary, "exact_groups": len(groups),
                      "inventories": {key: {k: len(v) if isinstance(v, list) else v for k, v in result.items()}
                                      for key, result in inventories.items()}}, indent=2))


if __name__ == "__main__":
    main()

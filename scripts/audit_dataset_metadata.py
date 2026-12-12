"""Audit pinned public dataset metadata without running a model."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4


AGAR_REV = "9ce24ca6611a700b2c61d22946786630c65e7764"
AGAR_BASE = f"https://huggingface.co/datasets/leodriesch/agar/resolve/{AGAR_REV}/annotations/"
FIGSHARE = "https://api.figshare.com/v2/articles/22022540/versions/3"
DU_URL = "https://zenodo.org/api/records/18256864/files/Bacterial_Image_Records.xlsx/content"
DU_MD5 = "9b0682d74cf83f9747c1b1a667c77014"
MAX_METADATA_BYTES = 75 * 1024**2


def download(url, md5=None, size=None):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "colony-count-review audit"}), timeout=45) as stream:
                raw = stream.read(MAX_METADATA_BYTES + 1)
            break
        except (OSError, URLError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if len(raw) > MAX_METADATA_BYTES or (size is not None and len(raw) != size):
        raise ValueError(f"Unexpected metadata file size: {url}")
    if md5 and hashlib.md5(raw, usedforsecurity=False).hexdigest() != md5:
        raise ValueError(f"Published MD5 mismatch: {url}")
    return raw, {"url": url, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def index_unique(items, key):
    index = {}
    for item in items:
        name = key(item)
        if name in index:
            raise ValueError(f"Repeated identifier: {name}")
        index[name] = item
    return index


def annotation_counts(coco, retain):
    images = index_unique(coco["images"], lambda row: row["id"])
    categories = index_unique(coco["categories"], lambda row: row["id"])
    counts = Counter()
    ignored = 0
    seen = set()
    for annotation in coco["annotations"]:
        image = annotation["image_id"]
        category = annotation["category_id"]
        if image not in images or category not in categories or annotation["id"] in seen:
            raise ValueError("Unlinked or duplicated COCO annotation.")
        seen.add(annotation["id"])
        if retain(categories[category]):
            counts[image] += 1
        else:
            ignored += 1
    return images, counts, ignored


def agar_status(text):
    records = {}
    conditions = ("bright", "dark", "vague", "lower-resolution")
    for line in text.splitlines():
        fields = [part.strip() for part in line.strip().strip("|").split("|")]
        if fields[0] not in {"empty", "countable", "uncountable"}:
            continue
        if len(fields[1:]) != len(conditions):
            raise ValueError("Unexpected AGAR status table.")
        for condition, span in zip(conditions, fields[1:]):
            low, high = map(int, re.fullmatch(r"(\d+)\s*-\s*(\d+)", span).groups())
            for image_id in range(low, high + 1):
                if image_id in records:
                    raise ValueError("Overlapping AGAR ID ranges.")
                records[image_id] = (fields[0], condition)
    return records


def audit_agar():
    raw, entry = download(AGAR_BASE + "coco_annotations.json")
    status_raw, status_entry = download(AGAR_BASE + "AGAR_id_list.md")
    statuses = agar_status(status_raw.decode())
    images, counts, ignored = annotation_counts(json.loads(raw), lambda c: c["supercategory"] == "microbes")
    if set(images) != set(statuses):
        raise ValueError("AGAR image IDs disagree with the published status ranges.")
    partitions = {}
    sources = [entry, status_entry]
    for acquisition in ("higher_resolution", "lower_resolution", "vague"):
        for part in ("train", "val"):
            data, evidence = download(AGAR_BASE + f"training_lists/{acquisition}_{part}.txt")
            sources.append(evidence)
            for value in json.loads(data):
                if value == "annotations.json":
                    continue
                image_id = int(value)
                if image_id not in images or image_id in partitions:
                    raise ValueError(f"Invalid or overlapping AGAR split ID: {image_id}")
                partitions[image_id] = part
    rows = []
    for key, img in images.items():
        status, capture = statuses[key]
        if img["file_name"] != f"{key}.jpg":
            raise ValueError(f"Invalid AGAR filename for {key}.")
        rows.append({
            "image_id": key, "filename": img["file_name"], "capture_group": capture,
            "publisher_split": partitions.get(key, "unassigned"), "countability": status,
            "reference_count": 0 if status == "empty" else (counts[key] or None) if status == "countable" else None,
            "microbe_boxes": counts[key], "publisher_items_count": img["items_count"],
        })
    return rows, sources, {
        "release": AGAR_REV, "license": "CC BY-NC 2.0",
        "countability": dict(Counter(r["countability"] for r in rows)),
        "publisher_splits": dict(Counter(r["publisher_split"] for r in rows)),
        "non_microbial_annotations_excluded": ignored,
        "countable_with_no_microbe_boxes": sum(r["microbe_boxes"] == 0 and r["countability"] == "countable" for r in rows),
        "countable_items_count_disagreements": sum(r["publisher_items_count"] != r["microbe_boxes"] and r["countability"] == "countable" for r in rows),
        "physical_plate_grouping": "not established",
        "image_byte_duplicates": "pending",
    }


def whole_count(value):
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid count: {value!r}") from error
    if integer < 0 or float(value) != integer:
        raise ValueError(f"Invalid count: {value!r}")
    return integer


def audit_adbc():
    import xlrd

    listing, entry = download(FIGSHARE)
    archive = index_unique(json.loads(listing)["files"], lambda row: row["name"])
    sources = [entry]
    data = {}
    for name in ("annot_COCO.json", "images.xls"):
        f = archive[name]
        data[name], metadata = download(f["download_url"], f["computed_md5"], f["size"])
        sources.append(metadata)
    images, counts, _ = annotation_counts(json.loads(data["annot_COCO.json"]), lambda c: c["supercategory"] == "cfu")
    workbook = xlrd.open_workbook(file_contents=data["images.xls"]).sheet_by_index(0)
    columns = {value: index for index, value in enumerate(workbook.row_values(0))}
    references = index_unique(
        (workbook.row_values(i) for i in range(1, workbook.nrows)),
        lambda row: row[columns["image_name"]],
    )
    jpgs = {name for name in archive if name.lower().endswith(".jpg")}
    coco_names = index_unique(images.values(), lambda image: image["file_name"])
    duplicates = defaultdict(list)
    for name in sorted(jpgs):
        if checksum := archive[name].get("computed_md5"):
            duplicates[checksum].append(name)
    rows = []
    for name in sorted(jpgs | set(coco_names) | set(references)):
        image = coco_names.get(name)
        ref = references.get(name)
        total = whole_count(ref[columns["number of CFUs"]]) if ref is not None else None
        boxes = counts[image["id"]] if image is not None else None
        rows.append({
            "filename": name, "image_in_repository": name in jpgs,
            "reference_count": total, "annotation_count": boxes,
            "metadata_agreement": total is not None and total == boxes and name in jpgs,
            "background": ref[columns["background"]] if ref is not None else None,
            "repository_md5": archive.get(name, {}).get("computed_md5"),
        })
    return rows, sources, {
        "release": "Figshare 22022540 v3", "license": "CC BY 4.0",
        "repository_jpegs": len(jpgs), "annotation_boxes": sum(counts.values()),
        "complete_agreeing_records": sum(r["metadata_agreement"] for r in rows),
        "unresolved_records": sum(not r["metadata_agreement"] for r in rows),
        "duplicate_groups_from_repository_md5": [names for names in duplicates.values() if len(names) > 1],
        "image_bytes_read_by_job": 0,
        "physical_plate_grouping": "not established",
    }


def audit_du():
    from io import BytesIO
    from openpyxl import load_workbook

    raw, source = download(DU_URL, DU_MD5, 41174)
    sheet = load_workbook(BytesIO(raw), read_only=True, data_only=True)
    try:
        contents = sheet["Sheet1"].iter_rows(values_only=True)
        cols = {name: i for i, name in enumerate(next(contents)) if name is not None}
        rows = []
        for row in contents:
            filename = row[cols["Image filename"]]
            if filename is None:
                continue
            if not filename.lower().endswith(".jpg"):
                raise ValueError(f"Unexpected Du image filename: {filename}")
            rows.append({
                "filename": filename, "isolate_id": row[cols["Isolate number"]],
                "reference_count": whole_count(row[cols["Colony-forming unit"]]),
                "listed_augmentation": row[cols["Augmentation method"]],
                "release_image_archive": "images.zip",
                "verified_against_archive": False,
            })
    finally:
        sheet.close()
    index_unique(rows, lambda r: r["filename"])
    return rows, [source], {
        "release": "Zenodo 18256864", "license": "CC BY 4.0",
        "isolate_groups": len({r["isolate_id"] for r in rows if r["isolate_id"]}),
        "missing_isolate_ids": sum(not r["isolate_id"] for r in rows),
        "intended_source": "images.zip original images; images_agu.zip excluded",
        "image_to_workbook_join": "pending original archive inventory",
        "reference_box_agreement": "pending annotation archive checks",
    }


def sha_record(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def publish(source, destination, code_ref, summary):
    destination.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for path in sorted(source.iterdir()):
        target = destination / path.name
        expected = sha_record(path)
        copyfile(path, target)
        if sha_record(target) != expected:
            raise ValueError(f"Drive read-back failed for {path.name}.")
        artifacts[path.name] = expected
    receipt = {
        "status": "metadata_audit_saved", "audit_status": summary["audit_status"],
        "code_ref": code_ref, "artifacts": artifacts,
    }
    target = destination / "receipt.json"
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if json.loads(target.read_text(encoding="utf-8")) != receipt:
        raise ValueError("Drive read-back failed for receipt.json.")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code-ref", required=True)
    options = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", options.code_ref):
        raise ValueError("Use a full Git commit SHA.")
    summary = {
        "stage": "stage2_metadata_audit",
        "audit_status": "metadata_complete",
        "datasets": {},
        "holdout_status": "no model inference or scoring performed",
        "pending": ["full image inventory and byte checks", "cross-dataset exact/near duplicates",
                    "Du original-image and box-to-count reconciliation", "final split lock"],
    }
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        for name, audit in (("agar", audit_agar), ("adbc", audit_adbc), ("du", audit_du)):
            print(f"Auditing {name.upper()} metadata...", flush=True)
            try:
                rows, sources, findings = audit()
                with (output / f"{name}_metadata.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                summary["datasets"][name] = {"records": len(rows), "sources": sources, **findings}
            except (OSError, ValueError, KeyError, IndexError, ImportError) as error:
                summary["audit_status"] = "metadata_incomplete"
                summary["datasets"][name] = {"error": f"{type(error).__name__}: {error}"}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        folder = options.root / "stage2" / f"metadata-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid4().hex[:8]}"
        receipt = publish(output, folder, options.code_ref, summary)
    for name, result in summary["datasets"].items():
        print(name.upper(), {key: value for key, value in result.items() if key != "sources"})
    print(json.dumps({"drive_folder": str(folder), **receipt}, indent=2))


if __name__ == "__main__":
    main()

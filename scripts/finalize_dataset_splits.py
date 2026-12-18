"""Prepare dataset roles using verified image audit receipts and image similarity."""

import argparse
import base64
import csv
import hashlib
import itertools
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_dataset_images import (
    AGAR_REV, HF_DATA, FIGSHARE, DU_FILES, adbc_batch, agar_shard, checkpoint,
    digest, du_archive, metadata_tables, sha_record, download,
)

AUDIT_REF = "ab20c59232ab34c98fc324c2174626896f29060a"
PHASH_DISTANCE = 8
TEXTURE_CORRELATION = 0.92
POLICY = "split-v1"


def read_unit(folder, identity=None):
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    path = folder / "records.json"
    if (identity is not None and identity != receipt["identity"]) or sha_record(path) != receipt["records"]:
        raise ValueError(f"Unverified audit artifact: {folder}")
    return json.loads(path.read_text(encoding="utf-8"))


def verified_inputs(root):
    tables, metadata = metadata_tables(root)
    audit = root / "stage2" / f"images-{AUDIT_REF[:12]}-{metadata['receipt']['sha256'][:12]}"
    summary = read_unit(audit / "audit-summary", AUDIT_REF)[0]
    if summary["status"] != "image_audit_complete" or summary["metadata"] != metadata:
        raise ValueError("Image audit and metadata receipt do not agree.")
    for name, inv in summary["inventories"].items():
        if inv["missing"] or inv["extra"] or inv["decode_errors"]:
            raise ValueError(f"Incomplete image inventory for {name}.")
    du = summary["inventories"]["du"]
    if du["unmatched_labels"] or du["label_count_or_shape_disagreements"]:
        raise ValueError("Du label discrepancy needs resolution before splitting.")

    # The earlier candidate list is large. Verify the hash without parsing 3.5 million pairs.
    candidate_folder = audit / "near-duplicate-candidates"
    candidate_receipt = json.loads((candidate_folder / "receipt.json").read_text(encoding="utf-8"))
    if candidate_receipt["identity"] != AUDIT_REF or candidate_receipt["records"] != sha_record(candidate_folder / "records.json"):
        raise ValueError("Earlier duplicate-candidate receipt failed verification.")
    receipt_ids = {}
    expected = {}
    for dataset, folders in (
        ("agar", sorted(audit.glob("agar-*"))), ("adbc", sorted(audit.glob("adbc-*"))),
        ("du", [audit / "du-images"]),
    ):
        expected[dataset] = {}
        for folder in folders:
            for row in read_unit(folder):
                if "error" in row or row["filename"] in expected[dataset]:
                    raise ValueError(f"Unusable or repeated image record: {row['filename']}")
                expected[dataset][row["filename"]] = row
            receipt_ids[folder.name] = sha_record(folder / "receipt.json")
        if set(expected[dataset]) != {r["filename"] for r in tables[dataset]}:
            raise ValueError(f"Audit inventory does not match metadata for {dataset}.")
    receipt_ids["du-labelme"] = sha_record(audit / "du-labelme/receipt.json")
    provenance = {
        "metadata": metadata, "image_summary": sha_record(audit / "audit-summary/records.json"),
        "image_audit_ref": AUDIT_REF, "earlier_candidates": candidate_receipt["records"],
        "image_unit_receipts": receipt_ids,
    }
    return tables, expected, summary, provenance


def dct_basis():
    x = np.arange(32) + 0.5
    return np.cos(np.pi * np.arange(8)[:, None] * x / 32)


BASIS = dct_basis()


def perceptual_hash(gray):
    transformed = BASIS @ gray @ BASIS.T
    values = transformed.ravel()[1:]
    value = 0
    for bit in values > np.median(values):
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def orientations(array):
    return (array, array[:, ::-1], array[::-1, :], array[::-1, ::-1])


def fingerprint(raw, name, expected):
    from PIL import Image, ImageFilter, ImageOps
    prior = expected[name]
    if digest(raw) != prior["sha256"] or len(raw) != prior["bytes"]:
        raise ValueError(f"Image bytes changed since the audit: {name}")
    from io import BytesIO
    with Image.open(BytesIO(raw)) as image:
        image.load()
        image = ImageOps.exif_transpose(image).convert("L")
        # The inner view reduces the influence of a common dish rim.
        w, h = image.size
        image = image.crop((round(w * .15), round(h * .15), round(w * .85), round(h * .85)))
        gray = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        thumb = image.resize((24, 24), Image.Resampling.LANCZOS)
        detail = np.asarray(thumb, dtype=np.float32) - np.asarray(thumb.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    scale = max(float(detail.std()), 1.0)
    quantized = np.rint(np.clip(detail / scale, -5, 5) * 20).astype(np.int8)
    return {
        "filename": name, "sha256": prior["sha256"], "dhash": prior["dhash"],
        "phashes": [perceptual_hash(view) for view in orientations(gray)],
        "texture": base64.b64encode(quantized.tobytes()).decode("ascii"),
    }


def collect(run, expected, provenance):
    results = {}
    identity = digest(json.dumps(provenance, sort_keys=True).encode())
    def inspect(dataset):
        return lambda raw, name: fingerprint(raw, name, expected[dataset])

    results["du"] = checkpoint(run, "du-fingerprints", identity, lambda: du_archive("images.zip", inspect("du")))
    listing, _ = download(FIGSHARE)
    entries = sorted((r for r in json.loads(listing)["files"] if r["name"].lower().endswith(".jpg")),
                     key=lambda r: r["name"])
    results["adbc"] = []
    for offset in range(0, len(entries), 24):
        batch = entries[offset:offset + 24]
        results["adbc"].extend(checkpoint(run, f"adbc-{offset:03d}", identity,
                                          lambda: adbc_batch(batch, inspect("adbc"))))
    tree, _ = download(f"{HF_DATA.replace('/datasets/', '/api/datasets/')}/tree/{AGAR_REV}/data?recursive=true&expand=false")
    shards = sorted((r for r in json.loads(tree) if r["path"].endswith(".parquet")), key=lambda r: r["path"])
    if len(shards) != 71:
        raise ValueError("AGAR shard inventory changed.")
    results["agar"] = []
    for shard in shards:
        unit = "agar-" + shard["path"].removeprefix("data/").replace("/", "-").removesuffix(".parquet")
        results["agar"].extend(checkpoint(run, unit, identity, lambda: agar_shard(shard, inspect("agar"))))
    for dataset, rows in results.items():
        names = {r["filename"] for r in rows}
        if len(rows) != len(names) or names != set(expected[dataset]):
            raise ValueError(f"Fingerprint inventory mismatch for {dataset}.")
        for row in rows:
            if row["sha256"] != expected[dataset][row["filename"]]["sha256"]:
                raise ValueError(f"Fingerprint checksum mismatch for {row['filename']}.")
    return [{"dataset": dataset, **row} for dataset in sorted(results) for row in sorted(results[dataset], key=lambda r: r["filename"])]


def similar_pairs(rows):
    # Recheck the old coarse candidates and also search using the inner-view hash.
    phashes = np.asarray([[int(h, 16) for h in r["phashes"]] for r in rows], dtype=np.uint64)
    dhashes = np.asarray([int(r["dhash"], 16) for r in rows], dtype=np.uint64)
    texture = np.asarray([
        [view.ravel() for view in orientations(np.frombuffer(base64.b64decode(r["texture"]), dtype=np.int8).reshape(24, 24))]
        for r in rows], dtype=np.float32)
    texture -= texture.mean(axis=2, keepdims=True)
    length = np.linalg.norm(texture, axis=2, keepdims=True)
    texture /= np.maximum(length, 1e-8)
    coarse, accepted, exact_pairs = 0, [], 0
    for index, row in enumerate(rows):
        if index % 2000 == 0:
            print(f"Duplicate screening: {index}/{len(rows)} images", flush=True)
        distance = np.bitwise_count(phashes[:index] ^ phashes[index, 0])
        old = np.bitwise_count(dhashes[:index] ^ dhashes[index]) <= 4
        candidates = np.flatnonzero(old | (distance.min(axis=1) <= PHASH_DISTANCE))
        coarse += int(old.sum())
        for offset in range(0, len(candidates), 256):
            block = candidates[offset:offset + 256]
            similarity = np.einsum("ijk,k->ij", texture[block], texture[index, 0])
            # Require matching texture in the same orientation as the perceptual hash.
            qualifies = (distance[block] <= PHASH_DISTANCE) & (similarity >= TEXTURE_CORRELATION)
            # Very similar texture among earlier dHash pairs also warrants grouping.
            qualifies[:, 0] |= old[block] & (similarity[:, 0] >= .98)
            for j, other in enumerate(block):
                other = int(other)
                if row["sha256"] == rows[other]["sha256"]:
                    exact_pairs += int(old[other])
                    continue
                if qualifies[j].any():
                    accepted.append({"a": other, "b": index,
                                     "texture_correlation": round(float(similarity[j][qualifies[j]].max()), 6),
                                     "old_candidate": bool(old[other])})
    return accepted, coarse - exact_pairs


def key(row):
    return f"{row['dataset']}:{row['filename']}"


class Groups:
    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        while self.parent[name] != name:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def bucket(name):
    return int(hashlib.sha256(f"{POLICY}:{name}".encode()).hexdigest()[:8], 16) % 100


def assign(tables, images, pairs):
    metadata = {f"{dataset}:{r['filename']}": r for dataset, rows in tables.items() for r in rows}
    fingerprints = {key(r): r for r in images}
    if len(fingerprints) != len(images) or set(fingerprints) != set(metadata):
        raise ValueError("Fingerprints and metadata have different image inventories.")
    groups = Groups(metadata)
    exact = defaultdict(list)
    isolates = defaultdict(list)
    for name, row in fingerprints.items():
        exact[row["sha256"]].append(name)
        if row["dataset"] == "du":
            isolate = metadata[name]["isolate_id"]
            if not isolate:
                raise ValueError("Missing Du isolate ID.")
            isolates[isolate].append(name)
    # Isolate groups stay together for eventual uncertainty estimates.
    for members in itertools.chain(exact.values(), isolates.values()):
        for member in members[1:]:
            groups.join(members[0], member)
    for pair in pairs:
        groups.join(key(images[pair["a"]]), key(images[pair["b"]]))

    reasons = {}
    roles = {}
    for name, meta in metadata.items():
        dataset = fingerprints[name]["dataset"]
        count = meta["reference_count"]
        if dataset == "agar":
            status = meta["countability"]
            if status == "uncountable" or count == "":
                reasons[name] = "uncountable_or_unresolved_count"
            elif status == "countable" and meta["publisher_split"] not in {"train", "val"}:
                reasons[name] = "unassigned_countable"
            elif status == "empty" and int(count) != 0:
                reasons[name] = "contradictory_blank_label"
        elif dataset == "adbc" and meta["metadata_agreement"] != "True":
            reasons[name] = "unresolved_reference"
        elif not count:
            reasons[name] = "missing_reference"

    # Collapse byte-identical files only if their references agree. Favor the
    # official validation partition when a duplicate spans the source split.
    for members in exact.values():
        if len(members) < 2:
            continue
        eligible = [name for name in members if name not in reasons]
        known_counts = {metadata[n]["reference_count"] for n in members if metadata[n]["reference_count"] != ""}
        if len({fingerprints[n]["dataset"] for n in members}) > 1 or len(known_counts) > 1:
            for name in members:
                reasons[name] = "exact_duplicate_cross_source_or_reference_conflict"
            continue
        ranked = sorted(eligible, key=lambda n: (metadata[n].get("publisher_split") != "val", n))
        for name in ranked[1:]:
            reasons[name] = "exact_duplicate_copy"

    components = defaultdict(list)
    for name in metadata:
        components[groups.find(name)].append(name)
    for group_id, members in components.items():
        datasets = {fingerprints[n]["dataset"] for n in members}
        if len(datasets) > 1:
            for name in members:
                reasons[name] = "potential_duplicate_cross_dataset"
            continue
        dataset = next(iter(datasets))
        eligible = [n for n in members if n not in reasons]
        if not eligible:
            continue
        if dataset != "agar":
            roles.update({name: f"{dataset}_external_test" for name in eligible})
            continue

        has_val = any(metadata[n]["publisher_split"] == "val" for n in members)
        has_train = any(metadata[n]["publisher_split"] == "train" for n in members)
        if has_val:
            role = "agar_calibration" if bucket(group_id) < 50 else "agar_model_selection"
            for name in eligible:
                if metadata[name]["publisher_split"] == "train":
                    reasons[name] = "similarity_group_spans_publisher_train_validation"
                else:
                    roles[name] = role
        elif has_train:
            roles.update({name: "agar_train" for name in eligible})
        else:
            # Unassigned, explicitly empty images get a group-consistent role.
            value = bucket(group_id)
            role = "agar_train" if value < 80 else "agar_model_selection" if value < 90 else "agar_calibration"
            roles.update({name: role for name in eligible})

    manifest = []
    for name in sorted(metadata):
        row = fingerprints[name]
        meta = metadata[name]
        manifest.append({
            "dataset": row["dataset"], "filename": row["filename"], "sha256": row["sha256"],
            "reference_count": meta["reference_count"], "group_id": groups.find(name),
            "publisher_split": meta.get("publisher_split", ""), "capture_group": meta.get("capture_group", ""),
            "countability": meta.get("countability", ""), "isolate_id": meta.get("isolate_id", ""),
            "role": roles.get(name, "excluded"), "reason": reasons.get(name, ""),
        })
    by_group = defaultdict(set)
    for row in manifest:
        if row["role"] != "excluded":
            by_group[row["group_id"]].add(row["role"])
    if any(len(roles) > 1 for roles in by_group.values()):
        raise ValueError("A related image group crosses evaluation roles.")
    return manifest


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def publish(folder, manifest, pairs, summary, code_ref):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with (tmp / "split_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        write_json(tmp / "similarity_groups_evidence.json", pairs)
        write_json(tmp / "split_summary.json", summary)
        receipts = {}
        for artifact in sorted(tmp.iterdir()):
            path = folder / artifact.name
            shutil.copyfile(artifact, path)
            receipts[artifact.name] = sha_record(artifact)
            if sha_record(path) != receipts[artifact.name]:
                raise ValueError(f"Split artifact failed Drive verification: {artifact.name}")
        receipt = {"status": summary["status"], "code_ref": code_ref, "artifacts": receipts}
        write_json(folder / "split_receipt.json", receipt)
        if json.loads((folder / "split_receipt.json").read_text(encoding="utf-8")) != receipt:
            raise ValueError("Split receipt failed Drive verification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code-ref", required=True)
    options = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", options.code_ref):
        raise ValueError("Use the exact Git commit SHA.")
    tables, expected, audit, provenance = verified_inputs(options.root)
    folder = options.root / "stage2" / f"splits-{options.code_ref[:12]}-{provenance['image_summary']['sha256'][:12]}"
    if shutil.disk_usage(options.root).free < 512 * 1024**2:
        raise OSError("The project Drive mount reports less than 512 MiB free for split artifacts.")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "split_receipt.json").exists():
        receipt = json.loads((folder / "split_receipt.json").read_text(encoding="utf-8"))
        if (receipt["code_ref"] != options.code_ref
                or set(receipt["artifacts"]) != {"split_manifest.csv", "split_summary.json", "similarity_groups_evidence.json"}
                or any(sha_record(folder / name) != record for name, record in receipt["artifacts"].items())):
            raise ValueError("Existing split receipt did not verify.")
        print((folder / "split_summary.json").read_text(encoding="utf-8"))
        return
    print(f"Split audit checkpoint directory: {folder}", flush=True)
    rows = collect(folder, expected, provenance)
    def screen():
        pairs, old_count = similar_pairs(rows)
        return [{"pairs": pairs, "old_count": old_count}]

    identity = digest(json.dumps(provenance, sort_keys=True).encode())
    screened = checkpoint(folder, "related-pairs", identity, screen)[0]
    pairs, old_count = screened["pairs"], screened["old_count"]
    if old_count != audit["near_candidate_count"]:
        raise ValueError(f"Earlier similarity candidate count disagrees: {old_count} versus {audit['near_candidate_count']}.")
    manifest = assign(tables, rows, pairs)
    by_sha = defaultdict(list)
    for row in rows:
        by_sha[row["sha256"]].append(key(row))
    exact_groups = sorted(sorted(members) for members in by_sha.values() if len(members) > 1)
    if exact_groups != sorted(sorted(members) for members in audit["exact_groups"]):
        raise ValueError("Exact duplicate groups disagree with the prior image audit.")
    roles = Counter(row["role"] for row in manifest)
    groups = {role: len({r["group_id"] for r in manifest if r["role"] == role}) for role in roles}
    required = ("agar_train", "agar_model_selection", "agar_calibration", "adbc_external_test", "du_external_test")
    positives = Counter(r["role"] for r in manifest if r["role"] != "excluded" and int(r["reference_count"]) > 0)
    blanks = Counter(r["role"] for r in manifest if r["role"] != "excluded" and int(r["reference_count"]) == 0)
    group_sizes = Counter(r["group_id"] for r in manifest)
    active_group_sizes = Counter((r["role"], r["group_id"]) for r in manifest if r["role"] != "excluded")
    ready = all(roles[role] and groups.get(role, 0) > 1 and positives[role] for role in required)
    summary = {
        "status": "splits_prepared_for_review" if ready else "split_feasibility_blocked",
        "policy": POLICY, "code_ref": options.code_ref, "provenance": provenance,
        "previous_coarse_candidates": old_count,
        "exact_duplicate_groups": exact_groups,
        "related_image_candidates": len(pairs),
        "previous_candidates_retained_as_related": sum(p["old_candidate"] for p in pairs),
        "cross_dataset_related_candidates": sum(rows[p["a"]]["dataset"] != rows[p["b"]]["dataset"] for p in pairs),
        "role_counts": dict(roles), "role_group_counts": groups, "positive_count_records_by_role": dict(positives),
        "zero_count_records_by_role": dict(blanks),
        "role_capture_counts": {role: dict(Counter(r["capture_group"] for r in manifest if r["role"] == role and r["capture_group"])) for role in roles},
        "largest_related_groups": group_sizes.most_common(20),
        "largest_retained_group_by_role": {role: max((n for (r, _), n in active_group_sizes.items() if r == role), default=0) for role in required},
        "similarity_thresholds": {"inner_hash_distance": PHASH_DISTANCE, "texture_correlation": TEXTURE_CORRELATION, "coarse_hash_texture_correlation": .98},
        "exclusions": dict(Counter(r["reason"] for r in manifest if r["role"] == "excluded")),
        "limits": "Image similarity is a conservative grouping rule; physical plate IDs for AGAR and ADBC remain unavailable. No final protocol lock or target scoring.",
    }
    evidence = [{**p, "a": key(rows[p["a"]]), "b": key(rows[p["b"]])} for p in pairs]
    publish(folder, manifest, evidence, summary, options.code_ref)
    print(f"Split results: {folder}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()

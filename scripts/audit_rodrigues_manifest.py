"""Metadata-only audit and frozen eligibility manifest for Rodrigues et al. (Figshare 20109377 v2).

Reads only the ZIP central directory of Petri_plates.zip via HTTP Range requests
(zero pixels downloaded or inspected) to lock an auditable, leak-free manifest
for the strictly unseen Phase 3 prospective confirmation cohort.
"""

import csv
import hashlib
import json
import re
import struct
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

FIGSHARE_ARTICLE_ID = 20109377
FIGSHARE_DOI = "10.6084/m9.figshare.20109377.v2"
ZIP_FILE_ID = 35973995
ZIP_FILENAME = "Petri_plates.zip"
ZIP_EXPECTED_BYTES = 2261518909
ZIP_EXPECTED_MD5 = "469be44f1cb79ba70984321cb13c20c4"
ZIP_DOWNLOAD_URL = f"https://ndownloader.figshare.com/files/{ZIP_FILE_ID}"

SPECIES_MAP = {
    "ecoli": "E. coli",
    "saureus": "S. aureus",
    "paeruginosa": "P. aeruginosa",
    "paureginosa": "P. aeruginosa",  # typo in original Figshare release
}

_IMG_HEAD_RE = re.compile(
    r"^IMG_(\d+)_?(ecoli|saureus|paeruginosa|paureginosa)_(.+)$",
    re.IGNORECASE,
)
_TAIL_COUNT_RE = re.compile(r"(__?)(\d+)$")


def parse_rodrigues_entry(zip_member):
    """Parse one filename from Petri_plates.zip without inspecting pixels.

    Returns dict with keys: filename, species_raw, species, reference_count,
    eligible, exclusion_reason.
    """
    basename = zip_member.split("/")[-1]
    stem = re.sub(r"\.(jpg|jpeg|png)$", "", basename, flags=re.IGNORECASE)
    m = _IMG_HEAD_RE.match(stem)
    if not m:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": "",
            "species": "",
            "reference_count": "",
            "eligible": False,
            "exclusion_reason": "unrecognized_filename_pattern",
        }
    species_raw = m.group(2).lower()
    species = SPECIES_MAP[species_raw]
    rest = m.group(3)
    rest_low = rest.lower()

    if "estragad" in rest_low:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": "",
            "eligible": False,
            "exclusion_reason": "damaged_plate_flag_estragadas",
        }
    if "contar de novo" in rest_low:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": "",
            "eligible": False,
            "exclusion_reason": "recount_flag_contar_de_novo",
        }
    if "naop" in rest_low:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": "",
            "eligible": False,
            "exclusion_reason": "non_plate_flag_naop",
        }
    if re.search(r"_c$", rest_low):
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": "",
            "eligible": False,
            "exclusion_reason": "ambiguous_suffix_c",
        }

    # Standalone numeric rest, e.g., IMG_7982saureus_93.JPG
    if rest.isdigit():
        cnt = int(rest)
        if cnt == 300:
            return {
                "filename": basename,
                "zip_member": zip_member,
                "species_raw": species_raw,
                "species": species,
                "reference_count": 300,
                "eligible": False,
                "exclusion_reason": "censored_tntc_300",
            }
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": cnt,
            "eligible": True,
            "exclusion_reason": "",
        }

    mt = _TAIL_COUNT_RE.search(rest)
    if not mt:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": "",
            "eligible": False,
            "exclusion_reason": "no_numeric_count_tail",
        }
    sep, cnt = mt.group(1), int(mt.group(2))
    if sep == "__" and cnt == 300:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": 300,
            "eligible": False,
            "exclusion_reason": "censored_tntc_double_underscore_300",
        }
    if cnt == 300:
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": 300,
            "eligible": False,
            "exclusion_reason": "censored_tntc_300",
        }
    if sep == "__":
        return {
            "filename": basename,
            "zip_member": zip_member,
            "species_raw": species_raw,
            "species": species,
            "reference_count": cnt,
            "eligible": False,
            "exclusion_reason": "ambiguous_double_underscore_count",
        }
    return {
        "filename": basename,
        "zip_member": zip_member,
        "species_raw": species_raw,
        "species": species,
        "reference_count": cnt,
        "eligible": True,
        "exclusion_reason": "",
    }


def resolve_exact_duplicates(rows):
    """Deduplicate identical (crc32, uncompressed_bytes) entries conservatively.

    - If all members of a duplicate byte group disagree on (species, reference_count),
      exclude every member as 'exact_byte_duplicate_label_conflict'.
    - If members agree on (species, reference_count), keep the lexicographically first
      eligible entry and mark remaining copies as 'exact_byte_duplicate'.
    """
    by_sig = defaultdict(list)
    for row in rows:
        by_sig[(int(row["crc32"]), int(row["uncompressed_bytes"]))].append(row)

    for sig, grp in by_sig.items():
        if len(grp) <= 1:
            continue
        labels = {(r["species"], r["reference_count"]) for r in grp}
        if len(labels) > 1:
            for r in grp:
                r["eligible"] = False
                r["exclusion_reason"] = "exact_byte_duplicate_label_conflict"
        else:
            eligible_members = sorted((r for r in grp if r["eligible"]), key=lambda r: r["filename"])
            for extra in eligible_members[1:]:
                extra["eligible"] = False
                extra["exclusion_reason"] = "exact_byte_duplicate"
    return rows


def fetch_zip_central_directory(url=ZIP_DOWNLOAD_URL, expected_size=ZIP_EXPECTED_BYTES):
    """Fetch ZIP central directory via HTTP Range requests (no image bytes transferred)."""
    tail_len = min(expected_size, 512 * 1024)
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={expected_size - tail_len}-{expected_size - 1}",
            "User-Agent": "colony-count-review-audit/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        tail = resp.read()
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("ZIP End-of-Central-Directory signature not found.")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    req2 = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}",
            "User-Agent": "colony-count-review-audit/1.0",
        },
    )
    with urllib.request.urlopen(req2, timeout=30) as resp2:
        cd = resp2.read()

    pos = 0
    entries = []
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        crc, _, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack_from("<IIIHHH", cd, pos + 16)
        fname = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        entries.append((fname, uncomp_sz, crc))
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def build_manifest(entries):
    rows = []
    for zip_member, uncomp_sz, crc in sorted(entries, key=lambda x: x[0]):
        parsed = parse_rodrigues_entry(zip_member)
        parsed["uncompressed_bytes"] = uncomp_sz
        parsed["crc32"] = crc
        parsed["group_id"] = parsed["filename"]  # image-level caveat (no physical dish IDs)
        rows.append(parsed)
    return resolve_exact_duplicates(rows)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    entries = fetch_zip_central_directory()
    rows = build_manifest(entries)

    out_csv = repo_root / "configs" / "rodrigues-manifest-v1.csv"
    fields = [
        "filename",
        "zip_member",
        "group_id",
        "species",
        "species_raw",
        "reference_count",
        "eligible",
        "exclusion_reason",
        "uncompressed_bytes",
        "crc32",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    manifest_sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    eligible = [r for r in rows if r["eligible"]]
    excluded = [r for r in rows if not r["eligible"]]
    counts = sorted(int(r["reference_count"]) for r in eligible)
    sp_counts = Counter(r["species"] for r in eligible)
    ex_counts = Counter(r["exclusion_reason"] for r in excluded)

    summary = {
        "source_doi": FIGSHARE_DOI,
        "zip_filename": ZIP_FILENAME,
        "zip_bytes": ZIP_EXPECTED_BYTES,
        "zip_md5": ZIP_EXPECTED_MD5,
        "manifest_csv": "configs/rodrigues-manifest-v1.csv",
        "manifest_sha256": manifest_sha,
        "total_entries": len(rows),
        "eligible_images": len(eligible),
        "excluded_images": len(excluded),
        "eligible_by_species": dict(sorted(sp_counts.items())),
        "exclusions_by_reason": dict(sorted(ex_counts.items())),
        "count_distribution": {
            "min": counts[0],
            "p25": counts[len(counts) // 4],
            "median": counts[len(counts) // 2],
            "p75": counts[3 * len(counts) // 4],
            "max": counts[-1],
            "empty_0": sum(1 for c in counts if c == 0),
            "band_1_20": sum(1 for c in counts if 1 <= c <= 20),
            "band_21_99": sum(1 for c in counts if 21 <= c <= 99),
            "band_100_plus": sum(1 for c in counts if c >= 100),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

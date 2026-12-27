# Metadata-Only Audit: Rodrigues et al. (Figshare `20109377` v2)

**Status:** **SEALED** as the strictly unseen prospective confirmation cohort for Phase 3 (`v0.3.0-protocol`).  
**Audit Method:** ZIP central directory parsed via HTTP Range requests (`118,212` bytes of metadata); **zero image pixels downloaded or inspected**.  
**Frozen Manifest:** [configs/rodrigues-manifest-v1.csv](../configs/rodrigues-manifest-v1.csv)  
**Manifest SHA-256:** `1f96bfb0186c97f0aa52fe8a25d1510736571740f88738fa2fcf9316e788fd08`  
**Audit Script:** [scripts/audit_rodrigues_manifest.py](../scripts/audit_rodrigues_manifest.py)

---

## 1. Source Provenance

- **Publication:** Rodrigues, P. M., Luís, J., & Tavaria, F. K. (2022). *Image analysis semi-automatic system for colony-forming-unit counting*. **Bioengineering**, 9(7), 271. (`10.3390/bioengineering9070271`; CBQF, Faculty of Biotechnology, Universidade Católica Portuguesa).
- **Archive:** Figshare DOI `10.6084/m9.figshare.20109377.v2`
- **File:** `Petri_plates.zip` (`2,261,518,909` bytes; MD5 `469be44f1cb79ba70984321cb13c20c4`)
- **Total ZIP Entries:** `1,252` JPEG images (no subdirectories/non-image files).

---

## 2. Eligibility & Exclusion Accounting (`1,252` → `913` Eligible)

Filenames encode image ID, species (`ecoli`, `saureus`, `paeruginosa` / typo `paureginosa`), assay/dilution metadata, and manual whole-plate colony count. Metadata inspection revealed a sharp right-censoring spike at `300` (`215` single-underscore `_300` entries + `113` double-underscore `__300` entries, corresponding to the standard microbiological `>300` TNTC cutoff; adjacent counts `290–296` and `304–319` occur only `1–3` times each).

| Category | Count | Decision |
|---|---:|---|
| **Eligible countable plates** | **913** | **Included** (`rodrigues_external_test`) |
| Right-censored TNTC (`_300`) | 215 | Excluded (`censored_tntc_300`) |
| Right-censored TNTC (`__300`, sanitized `>300`) | 113 | Excluded (`censored_tntc_double_underscore_300`) |
| Ambiguous `_c` suffix | 4 | Excluded (`ambiguous_suffix_c`) |
| Exact byte-duplicate with conflicting species/count (`IMG_8879`) | 2 | Excluded (`exact_byte_duplicate_label_conflict`) |
| Flagged `contar de novo` ("recount") | 2 | Excluded (`recount_flag_contar_de_novo`) |
| Exact byte-duplicate ambiguous `__2` (`IMG_7778`) | 1 | Excluded (`ambiguous_double_underscore_count`) |
| Flagged `ESTRAGADAS` ("damaged") | 1 | Excluded (`damaged_plate_flag_estragadas`) |
| Flagged `naop` (non-plate) | 1 | Excluded (`non_plate_flag_naop`) |
| **Total** | **1,252** | **913 eligible / 339 excluded** |

---

## 3. Eligible Cohort Composition (`n = 913`)

- **Species balance:** *P. aeruginosa* `377` (`41.3%`), *S. aureus* `304` (`33.3%`), *E. coli* `232` (`25.4%`).
- **Count distribution:** min `0`, IQR `20–83`, median `46`, max `864`.
- **Count bands:** empty (`0`): `2`; `1–20`: `230`; `21–99`: `488`; `100+`: `193`.
- **Grouping caveat:** Filenames contain sequential camera IDs (`IMG_7708`–`IMG_9228`) and coarse assay tags (`dplaca`, `T0`–`T10`) without physical dish IDs; uncertainty intervals are reported at image level with an explicit dependence caveat (matching ADBC).

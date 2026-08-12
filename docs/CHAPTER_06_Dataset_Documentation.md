# Chapter 6: Dataset Documentation

| Navigation | |
|------------|------|
| **Previous** | Chapter 5: Technology Stack |
| **Current** | Chapter 6: Dataset Documentation |
| **Next** | Chapter 7: Data Preprocessing |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `README.md`, `utils/paths.py`, `download_all.py`, preprocessing scripts, training scripts |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code, `data/raw/`, `data/processed/`, `AUDIT_REPORT.md` |

---

## 6.1 Dataset Overview

**Table 6.1:** All datasets in the project, grouped by status.

| Group | Dataset | Type | Count | Labels | Status |
|-------|---------|------|:-----:|--------|:------:|
| **Group 1** | **MEDIC** | Flood/non-flood images | 70,714 | Binary (flood/non-flood) | Active |
| | **FloodNet** | UAV flood imagery | 2,343 | Segmentation + detection | Active |
| | **Sen1Floods11** | Satellite SAR + optical | 446¹ | Binary water masks | Active |
| | **Monpara** | Ground-level flood | 501 | Person boxes (2,072) | Active |
| **Group 2** | **AIFloodSense** | Ground-level flood | 470 | 4-class segmentation | Present — Unused |
| | **WaterV2** | Ground-level water | 2,188 | Binary water masks | Present — Unused |
| **Group 3** | **WorldFloods** | Satellite imagery | ~1,800 | Water segmentation | Registered — No Data |
| | **DeepFlood** | Satellite SAR | — | Water segmentation | Registered — No Data |
| | **SeaDroneSee** | Aerial drone | — | Water segmentation | Registered — No Data |

**Group 1 — Active:** Used by one or more training/evaluation scripts today.
**Group 2 — Present — Unused:** Downloaded and preprocessed but not referenced by any training script.
**Group 3 — Registered — No Data:** Listed in `utils/paths.py` but not present in `data/raw/` — download failed or was never initiated.

¹ Sen1Floods11 has 446 chips on disk (incomplete download) vs. 4,461 published. See §6.4 Known Issues.
---

## 6.2 MEDIC (Active)

| Attribute | Detail |
|-----------|--------|
| **Source** | `crisisnlp.qcri.org` — MEDIC dataset |
| **Download** | `download_all.py:30-35` — `wget` to `data/raw/medic/` |
| **Preprocessing** | `preprocess_medic.py` — splits into `train/`, `val/`, `test/` with `flood/` and `nonflood/` subdirectories |
| **Raw size** | 11 GB, ~71,000 files |
| **Processed size** | 11 GB, ~70,000 files |
| **Format** | JPEG images, 256×256 |
| **Count** | 70,714 images |
| **Splits** | Defined by `train.tsv`, `dev.tsv`, `test.tsv` in raw data; dev renamed to val |
| **Used by** | `train_classifier.py` — reads from `PROCESSED_DIR / "medic"` |
| **Eval by** | None |

> **Note:** The original MEDIC paper release contains 11,513 images. This project uses an expanded set of 71,198 TSV-labeled entries; 484 of these have no corresponding image file on disk, leaving 70,714 usable images.

**Known issues:**
- Class imbalance measured at 12.3:1 non-flood over flood samples. The preprocessing script does not apply class-balancing (see `AUDIT_REPORT.md` §1 line 26).

---

## 6.3 FloodNet (Active)

| Attribute | Detail |
|-----------|--------|
| **Source** | BināLab / FloodNet — `https://engineering.jhu.edu/nsavarga` |
| **Download** | `download_all.py:36-41` — Dropbox URI, extracts `FloodNet-Supervised_v1.0.zip` |
| **Preprocessing** | `preprocess_floodnet.py` — merges train/test splits, binarizes masks, extracts YOLO labels |
| **Raw size** | 25 GB, ~7,000 files |
| **Processed size** | 2.7 GB, ~7,000 files |
| **Format** | RGB JPEG images + 8-bit PNG masks |
| **Count** | 2,343 images |
| **Splits** | Pre-defined: `train/`, `val/`, `test/` (original) → `train/`, `val-seen/`, `val-unseen/` (after preprocessing) |
| **Used by** | `train_segmenter.py` — reads from `PROCESSED_DIR / "floodnet"` |
| **Eval by** | `cross_domain_eval.py` — segmenter eval; `cross_model_eval.py` — victim classifier eval |
| **Victim classifier** | Crop labels derived from FloodNet masks (`README.md:94`) |

**Known issues:**
- 89.5% of masks are entirely empty (no water pixels) — see `AUDIT_REPORT.md` §2 line 37. This is inherent to the dataset; UAV images often do not contain water.
- The original dataset maps water class to label value 3 in some references, but the preprocessing script (`preprocess_floodnet.py:74`) uses `label_img == 1` to extract the water channel. The value-6–9 classes from the original 10-class labels are not handled — they are silently discarded.
- Mask files are stored with pixel values `{0, 255}` (water = 255) — see `AUDIT_REPORT.md` line 37.

---

## 6.4 Sen1Floods11 (Active)

| Attribute | Detail |
|-----------|--------|
| **Source** | `gs://sen1floods11/` (Google Cloud Storage) |
| **Download** | `download_all.py:25-28` — `gsutil` (requires auth) |
| **Preprocessing** | `preprocess_sen1floods11.py` — converts 12-band GeoTIFF to 3-band RGB PNG (VV, VH, VV-VH), binarizes labels, creates train/val/test split |
| **Raw size** | 33 GB, ~20,000 files |
| **Processed size** | 199 MB, 892 files |
| **Format** | Raw: 12-band GeoTIFF (VV, VH, VV-VH combination bands). Processed: 3-channel RGB PNG (VV / VH / VV-VH stacked). |
| **Count** | 446 chips downloaded (4,461 published — incomplete download; WeaklyLabeled/ portion, 31 GB, ~17,536 files, never used by pipeline) |
| **Splits** | Created by `train_test_split(test_size=0.2)` then `train_test_split(test_size=0.25)` on the test slice (80/15/5). Not stratified. |
| **Used by** | `train_segmenter.py` — reads from `PROCESSED_DIR / "sen1floods11"` |
| **Eval by** | None |

**Known issues:**
- **Incomplete download:** Only 446 of 4,461 published HandLabeled chips exist on disk. The S1Hand/ directory has 446 files vs. the expected ~4,461. The WeaklyLabeled portion (31 GB, ~17,536 files) was downloaded but is not used by the preprocessing pipeline. `SegmentationDataset` (`utils/datasets.py:6-19`) performs a silent filesystem scan with no expected-count check — training proceeded on 302 train chips without any warning of the 91.5% shortfall.
- Label value 2 (invalid / cloud pixels) is merged into background (0). These pixels are not masked out but treated as dry land, which adds noise — see `AUDIT_REPORT.md` §3 line 42.
- The 80/15/5 split uses random sampling without stratification, so geographic distribution across splits may be uneven.
- Masks are stored with values `{0, 255}` in PNG (see `AUDIT_REPORT.md` line 42). Training scripts must rescale or apply thresholding.

---

## 6.5 Monpara (Active)

| Attribute | Detail |
|-----------|--------|
| **Source** | Roboflow — `monpara` dataset (person-in-flood detection) |
| **Download** | Extracted directly into `data/processed/monpara/` — no raw archive retention |
| **Preprocessing** | None — data is already in YOLO-format from Roboflow (no `preprocess_monpara.py` exists) |
| **Raw size** | 33 MB, ~1,000 files |
| **Processed size** | 33 MB, ~1,000 files |
| **Format** | JPEG images + TXT YOLO-format labels (`class x_center y_center width height`). Filenames contain Roboflow IDs (e.g., `100_jpeg.rf.e9c972...jpg`). |
| **Count** | 501 images, 2,072 person bounding-box instances |
| **Splits** | Pre-defined: `train/` (351), `valid/` (75), `test/` (75). A `dataset.yaml` file exists in the processed root. |
| **Used by** | `train_detector.py` — reads from `PROCESSED_DIR / "monpara"` using YOLO dataset loader |
| **Eval by** | `cross_domain_eval.py` — detector eval; `cross_model_eval.py` — victim classifier eval |
| **Victim classifier** | Crop labels derived from Monpara YOLO boxes (`README.md:94`) |

**Known issues:**
- Small dataset (501 images) — generalization may be limited.
- No preprocessing script; data is used directly from Roboflow export. Any preprocessing corrections (e.g., binarization, split adjustments) cannot be applied through the standard pipeline.

---

## 6.6 AIFloodSense (Present — Unused)

| Attribute | Detail |
|-----------|--------|
| **Source** | Google Drive — `gdown` download |
| **Download** | `download_all.py:46-52` — `gdown` to `data/raw/aifloodsense/` |
| **Preprocessing** | `preprocess_aifloodsense.py` — splits into `train/` and `test/` with `images/` and `masks/` subdirectories |
| **Raw size** | 112 MB, 947 files |
| **Processed size** | 57 MB, 940 files |
| **Format** | Images + 4-class PNG masks with pixel values `{0, 85, 170, 255}` |
| **Count** | 470 images |
| **Splits** | Pre-defined: `train/` and `test/` |
| **Used by** | None |
| **Eval by** | None |

**Known issues:**
- Masks contain four classes (background, water, vegetation, debris) encoded as `{0, 85, 170, 255}` — they are NOT binary flood masks. Any training script consuming these must apply a mapping to binarize or handle multi-class output. The preprocessing script does not perform binarization — see `AUDIT_REPORT.md` §5 line 75.
- Not referenced by any training or evaluation script. Present in both raw and processed directories but unused in the pipeline.

---

## 6.7 WaterV2 (Present — Unused)

| Attribute | Detail |
|-----------|--------|
| **Source** | Original source uncertain — linked via ADE20K-style filenames (`waterv2_ADE20K_ADE_train_*.png`) |
| **Download** | Present in `data/raw/waterv2/` — not referenced in `download_all.py`; may have been downloaded manually |
| **Preprocessing** | None — no `preprocess_waterv2.py` exists. The `masks/` directory in processed/ appears to be a direct copy or conversion from raw. |
| **Raw size** | 1.9 GB, ~6,800 files |
| **Processed size** | 1.2 GB, ~4,400 files |
| **Format** | RGB PNG images + single-channel grayscale PNG masks (binary water). Typical resolution: 384×251. |
| **Count** | 2,188 images, 2,188 masks |
| **Splits** | None — all data in a single `images/` and `masks/` directory pair |
| **Used by** | None |
| **Eval by** | None |

**Known issues:**
- No preprocessing script; data cannot be regenerated through the pipeline.
- No train/val/test split defined — cannot be directly consumed by a training script without manual partitioning.
- Mentioned in `README.md:68` as "Ground-level water segmentation for fine-tuning" but not integrated into any training or evaluation script. The `.gitignore` in deepflood prevents any git tracking of this dataset, so it is only present on the local filesystem.

---

## 6.8 WorldFloods (Registered — No Data)

| Attribute | Detail |
|-----------|--------|
| **Source** | HuggingFace — `isp-uv-es/WorldFloodsv2` (or Zenodo) |
| **Download** | `download_all.py:19-23` — URL defined but download requires `huggingface-cli` (manual step). The script prints usage instructions rather than automating. |
| **Preprocessing** | `preprocess_worldfloods.py` — exists but has never been run (no raw data to process) |
| **Raw size** | Not present |
| **Processed size** | Not present |
| **Format** | Expected: GeoTIFF or similar satellite imagery |
| **Count** | ~1,800 scenes (reference value) |
| **Splits** | Unknown |
| **Used by** | None |
| **Eval by** | None |

**Known issues:**
- Raw directory `data/raw/worldfloods/` does not exist — see `AUDIT_REPORT.md` §4 line 56. The `preprocess_worldfloods.py` script is verified to read from `RAW_DIR / "worldfloods"` which resolves to an empty path.
- The download step requires manual `huggingface-cli` invocation (`huggingface-cli download --repo-type dataset isp-uv-es/WorldFloodsv2`) and is not automated in `download_all.py`.
- `build_unified_dataset.py:24` includes `worldfloods` in its segmentation dataset list, so the unified dataset feature is also non-functional for this dataset.

---

## 6.9 DeepFlood (Registered — No Data)

| Attribute | Detail |
|-----------|--------|
| **Source** | Figshare |
| **Download** | `download_all.py:43-45` — URL defined; download attempted but produced a 0-byte archive |
| **Preprocessing** | None — no `preprocess_deepflood.py` exists |
| **Raw size** | 0 bytes (`data/raw/deepflood/` contains only an empty zip) |
| **Processed size** | Not present |
| **Format** | Expected: satellite SAR (similar to Sen1Floods11) |
| **Count** | Unknown |
| **Splits** | Unknown |
| **Used by** | None |
| **Eval by** | None |

**Known issues:**
- The download archive is 0 bytes, indicating a failed download. The `.gitignore` explicitly ignores `data/raw/deepflood/` and `data/processed/deepflood/`.
- DeepFlood has its own entry in `utils/paths.py:DATASET_PATHS` but the path is empty. No preprocessing or training scripts reference it.

---

## 6.10 SeaDroneSee (Registered — No Data)

| Attribute | Detail |
|-----------|--------|
| **Source** | Not specified in any download script — only registered in `paths.py` |
| **Download** | None — `download_all.py` has no entry for this dataset |
| **Preprocessing** | None |
| **Raw size** | Not present |
| **Processed size** | Not present |
| **Format** | Unknown |
| **Count** | Unknown |
| **Splits** | Unknown |
| **Used by** | None |
| **Eval by** | None |

**Known issues:**
- Defined in `utils/paths.py:DATASET_PATHS` line 20 as `"seadronessee": {"raw": ..., "processed": ...}` but neither directory exists in `data/`. No download or preprocessing script ever targeted it.
- Appears to be a placeholder or planned addition that was never implemented.

---

## 6.11 Registered Paths

All dataset paths are defined in `utils/paths.py:12-20` under the `DATASET_PATHS` dictionary:

```python
DATASET_PATHS = {
    "medic":        {"raw": RAW_DIR / "medic",        "processed": PROCESSED_DIR / "medic"},
    "floodnet":     {"raw": RAW_DIR / "floodnet",     "processed": PROCESSED_DIR / "floodnet"},
    "worldfloods":  {"raw": RAW_DIR / "worldfloods",  "processed": PROCESSED_DIR / "worldfloods"},
    "sen1floods11": {"raw": RAW_DIR / "sen1floods11", "processed": PROCESSED_DIR / "sen1floods11"},
    "monpara":      {"raw": RAW_DIR / "monpara",      "processed": PROCESSED_DIR / "monpara"},
    "aifloodsense": {"raw": RAW_DIR / "aifloodsense", "processed": PROCESSED_DIR / "aifloodsense"},
    "deepflood":    {"raw": RAW_DIR / "deepflood",    "processed": PROCESSED_DIR / "deepflood"},
    "seadronessee": {"raw": RAW_DIR / "seadronessee", "processed": PROCESSED_DIR / "seadronessee"},
}
```

Eight datasets are registered, but only six have data present: MEDIC, FloodNet, Sen1Floods11, Monpara, AIFloodSense, and WaterV2 (WaterV2 is not registered in `DATASET_PATHS` — it is only present on the filesystem). WorldFloods, DeepFlood, and SeaDroneSee are registered but have no usable data.

---

*End of Chapter 6: Dataset Documentation*

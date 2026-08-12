# Chapter 7: Data Preprocessing

| Navigation | |
|------------|------|
| **Previous** | Chapter 6: Dataset Documentation |
| **Current** | Chapter 7: Data Preprocessing |
| **Next** | Chapter 8: AI Models |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | Preprocessing scripts in `02_data_preprocessing/`, `02_data_preprocessing/AUDIT_REPORT.md`, `utils/transforms.py` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter documents the preprocessing pipeline for each dataset, including data cleaning, format conversion, and known preprocessing bugs.

---

## 7.1 Preprocessing Scripts

| Script | Dataset | Operation |
|--------|---------|-----------|
| `preprocess_medic.py` | MEDIC | Copy to flood/non-flood subdirs |
| `preprocess_floodnet.py` | FloodNet | Extract water masks, copy images |
| `preprocess_worldfloods.py` | WorldFloods | (Not downloaded) |
| `preprocess_sen1floods11.py` | Sen1Floods11 | SAR-to-RGB conversion, min-max norm |
| `preprocess_aifloodsense.py` | AIFloodSense | 4-class mask verification only — no actual preprocessing or binarization (`AUDIT_REPORT.md:89-97`) |
| `build_unified_dataset.py` | All | Unified dataset builder |

## 7.2 MEDIC Preprocessing

Images are copied to `flood/` or `nonflood/` subdirectories based on TSV disaster label (`disaster_types == "flood"`, `preprocess_medic.py:37`). No resize or normalization during preprocessing. The `dev` split is renamed to `val` (`preprocess_medic.py:53`).

No class-balancing check or image validation is performed during preprocessing (`AUDIT_REPORT.md:76`).

## 7.3 Sen1Floods11 Preprocessing

Two-band SAR (VV, VH) converted to 3-band RGB via VV/VH/VV-VH stack (`preprocess_sen1floods11.py:31-37`). Per-channel min-max normalization applied.

**Limitation:** Label value 2 indicates invalid/cloud pixels (`AUDIT_REPORT.md:54`). The script extracts only `label == 1` for water (`preprocess_sen1floods11.py:47`), so invalid pixels silently become background (0), potentially teaching the model that cloudy water areas are non-water.

## 7.4 FloodNet Preprocessing

Binary water mask extracted from multi-class labels at `label_img == 1` (`preprocess_floodnet.py:37`). Raw labels encode a 10-class scheme (values 0–9), but only value 1 corresponds to water (verified in `AUDIT_REPORT.md:38`). Values 6–9 are leftover from the original scheme and are not remapped; they are ignored by the water extraction. Images are preserved at original resolution without resizing or normalization.

89.5% of FloodNet segmentation masks contain zero water pixels (`README.md:64`). These empty masks are filtered out during segmenter training (`train_segmenter.py:23-31`).

## 7.5 Known Bug: Mask Normalization

> **Known Limitation (CRITICAL)**
>
> `02_data_preprocessing/AUDIT_REPORT.md:3-5` — Preprocessing saves mask values as {0, 255}. The training transform at `utils/transforms.py:43` divides by 255.0. If preprocessing runs before the transform fix is applied, the loss function receives {0, 255} instead of {0, 1}. This produces gradient magnitudes 255× larger than expected, severely degrading training.

## 7.6 Mask Value Format Across Segmentation Datasets

All three segmentation preprocessing scripts save masks in the same {0, 255} format, which feeds into the mask normalization bug described in Section 7.5:

| Script | Mask Line | Format | Confirmed By |
|--------|:---------:|:------:|--------------|
| `preprocess_floodnet.py:57` | `water_mask * 255` | {0, 255} | `AUDIT_REPORT.md:11` |
| `preprocess_sen1floods11.py:91` | `water * 255` | {0, 255} | `AUDIT_REPORT.md:12` |
| `preprocess_worldfloods.py:74` | `water_mask * 255` | {0, 255} | `AUDIT_REPORT.md:13` |

AIFloodSense is a special case — its masks are 4-class ({0, 85, 170, 255}) and are not binarized to water/non-water at all (`AUDIT_REPORT.md:93-96`). MEDIC is a classification dataset and has no masks.

## 7.7 Output Structure

All preprocessed data is saved under `data/processed/{dataset_name}/` with `images/` and `masks/` subdirectories for segmentation datasets, and `train/`/`val/`/`test/` subdirectories for classification.

---

*End of Chapter 7: Data Preprocessing*

# COMPLETE DATA PREPROCESSING AUDIT REPORT

**Status update (2026-08-14):**
- **Bug 1 — FIXED (code + retrained weights).** `utils/transforms.py:43,56` now divide masks by 255.0, and `utils/metrics.py` `iou_score` now clamps to [0,1] and defensively normalizes {0,255} targets. The segmenter was **retrained** (`05_training/train_segmenter.py`) with the corrected pipeline: IoU **0.30** on Sen1Floods11 test and **0.52** on FloodNet test (vs ~0.06 for the old weights). See `docs/SENIOR_ML_AUDIT_REPORT.md`.
- **Bug 2 — STILL OPEN.** AIFloodSense has no water-extraction preprocessing; it is (correctly) excluded from training. Do not add it until masks are binarized.
- **Bugs 3–5 — STILL OPEN** (documented limitations, no impact on water-extraction correctness).

## ROOT CAUSE OF 6% IoU: MASK VALUE MISMATCH (CRITICAL)

**All segmentation preprocessing scripts save masks as 0/255, but the training pipeline expects 0/1.**

### Pipeline trace:

| Step | File:Line | Values |
|------|-----------|--------|
| Preprocessing saves masks as | `preprocess_floodnet.py:57` | `water_mask * 255` → PNG with {0, 255} |
| | `preprocess_sen1floods11.py:91` | `water * 255` → PNG with {0, 255} |
| | `preprocess_worldfloods.py:74` | `water_mask * 255` → PNG with {0, 255} |
| Dataset loader reads mask | `utils/datasets.py:27` | `.convert('L')` → PIL grayscale {0, 255} |
| Transform creates tensor | `utils/transforms.py:43` (and :56) | `np.array(mask, dtype=np.int64)` → {0, 255} as long |
| Training casts to float | `train_segmenter.py:59` | `masks.float()` → {0.0, 255.0} |
| DiceBCELoss receives target | `utils/metrics.py:29-30` | `target = target.float()` → {0.0, 255.0} |
| **BCEWithLogitsLoss** | `utils/metrics.py:30` | **Expects [0,1], gets {0,255} → WRONG** |
| **IoU calculation** | `utils/metrics.py:37-41` | `intersection = (pred * target).sum()` with target=255 inflates TP by 255x |

### Effect on IoU:
- `IoU = 255*TP / (TP + FP + 255*FN)`
- If FN > 0: denominator explodes → near 0 IoU
- If FN = 0 (predicts all water): IoU appears 255x inflated
- BCE loss completely broken (negative values observed: -35.7 vs expected 0.83)

---

## SCRIPT-BY-SCRIPT FINDINGS

### 1. preprocess_floodnet.py

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Resize** | None in preprocessing. Raw images 4000×3000. Processed data is 384×384 — actual preprocessing run was DIFFERENT from current script | line 56-57 |
| **Normalization** | None applied | — |
| **Mask generation** | `label_img == 1` extracts water. | line 37 |
| **FloodNet label encoding** | **Value 1 IS water** (verified: 98.7% overlap with ground truth). Raw labels contain values [0,1,2,3,4,5,6,7,8,9] but only value 1 is water. Values 6-9 are leftover 10-class labels not remapped to 6-class scheme | lines 14, 37 |
| **Mask saved as** | `water_mask * 255` → {0, 255} | line 57 |
| **Splits** | Pre-defined train/val/test directories | lines 20-32 |

### 2. preprocess_sen1floods11.py

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Resize** | None — saves at original resolution as PNG | line 90 |
| **Normalization** | Per-channel min-max scaling → [0,255] uint8 (VV, VH, VV-VH) | lines 33-38 |
| **Mask generation** | `label == 1` (labels: 0=non-water, 1=water, 2=invalid) | line 47 |
| **Mask saved as** | `water * 255` → {0, 255} | line 91 |
| **Splits** | 80/15/5 via `train_test_split`, `random_state=42`, NOT stratified. Potential data leakage (same region in train+test) | lines 68-73 |
| **Stem handling** | Uses `img_path.stem` (e.g. `Bolivia_123_S1Hand`) for both image and mask — consistent | lines 88-89 |

### 3. preprocess_sen1floods11.py (extra: label value 2)
- Sen1Floods11 labels have value 2 = "invalid/cloud". The script only extracts `label == 1`, correctly ignoring invalid pixels. However, invalid pixels become "background" (0) in the mask, which may incorrectly teach the model that cloudy water areas are non-water.

### 4. preprocess_worldfloods.py

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Resize** | None | line 73 |
| **Normalization** | 2%-98% percentile clipping per-image → [0,255] uint8 | lines 34-35 |
| **Mask generation** | `mask > 0` — any non-zero = water. Problematic if labels have multi-class values | line 43 |
| **Mask saved as** | `water_mask * 255` → {0, 255} | line 74 |
| **Splits** | 85/15 then 82.4/17.6 within train, `random_state=42`, NOT stratified | lines 61-62 |
| **Data** | Raw data NOT FOUND in `data/raw/worldfloods/` — cannot be processed | — |

### 5. preprocess_medic.py

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Purpose** | Classification (not segmentation) — copies images to flood/nonflood dirs | lines 13-44 |
| **Resize** | None | line 39 |
| **Normalization** | None | — |
| **Masks** | Not applicable (classification task) | — |
| **Splits** | Pre-defined train/dev/test TSV files. `dev` renamed to `val` | lines 49-54 |
| **Issue** | No class balancing check; no image validation | — |

### 6. preprocess_monpara.py

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Purpose** | Object detection — validates YOLO annotations, copies files | lines 30-68 |
| **Resize** | None | line 56 |
| **Normalization** | None | — |
| **Masks** | Not applicable (detection task) | — |
| **Splits** | Pre-defined train/valid/test directories | line 36 |
| **Output dirs** | Named `traint`, `valt`, `testt` (appends 't' to split name) | line 53 |

### 7. preprocess_aifloodsense.py ⚠️ CRITICAL

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Does it preprocess?** | **NO — it only VERIFIES.** Does not generate masks, resize, or normalize | lines 39-56 |
| **Mask values** | {0, 85, 170, 255} — Multi-class mask, NOT binary water/no-water | line 27-30 |
| **Mask type** | 82% of masks have value 85, 44% have value 170, 100% have value 0 and 255 | — |
| **Water extraction** | **NO water extraction logic exists** — raw multi-class masks are used as-is | — |
| **Training impact** | DiceBCELoss receives targets with values 85, 170, 255 — completely wrong | — |

### 8. build_unified_dataset.py

| Check | Finding | File:Line |
|-------|---------|-----------|
| **Method** | Creates symlinks to directories (not individual files) | lines 7-11, 38 |
| **Seg datasets** | floodnet (→fn_), worldfloods (→wf_), sen1floods11 (→s1_) | line 24 |
| **Classification** | medic | line 40 |
| **Detection** | monpara | line 48 |
| **Collision risk** | Medium — directory symlinks keep original filenames, but all datasets' files merge into same namespace | lines 35-38 |

---

## SUMMARY OF ALL BUGS

### Bug 1 (CRITICAL — causes 6% IoU): Mask value range mismatch
- **All 3 segmentation datasets**: masks saved as {0, 255}
- **Training expects**: {0, 1}
- **Fix**: Either divide by 255 in transforms, or save masks as `water_mask` (not `water_mask * 255`)

### Bug 2 (CRITICAL): AIFloodSense not preprocessed
- `preprocess_aifloodsense.py` does NO actual preprocessing
- Masks are raw 4-class {0, 85, 170, 255} not binary water masks
- **Fix**: Needs proper water extraction logic before saving

### Bug 3 (MODERATE): Sen1Floods11 label value 2 = invalid
- Cloud/invalid pixels (value 2) become background (0) instead of being masked out
- **Fix**: Should create ignore index or mask out invalid regions

### Bug 4 (MODERATE): No validation set stratification
- Sen1Floods11 and WorldFloods use random splits without stratification
- Potential class imbalance between train/val/test

### Bug 5 (LOW): FloodNet label files not remapped to 6 classes
- Raw labels still contain values 6-9 from original 10-class scheme
- Doesn't affect water extraction (only value 1 is used), but multi-class labels are inconsistent

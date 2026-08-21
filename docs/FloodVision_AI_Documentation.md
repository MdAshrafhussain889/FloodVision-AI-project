# FloodVision AI — Complete Project Documentation

> Generated from FloodVision AI codebase | Last updated: 2026-08-18

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Data](#2-data)
3. [Model Architectures](#3-model-architectures)
4. [Training Methodology](#4-training-methodology)
5. [Evaluation](#5-evaluation)
6. [Inference Pipeline](#6-inference-pipeline)
7. [Deployment](#7-deployment)
8. [Testing](#8-testing)
9. [Project Structure](#9-project-structure)
10. [Diagrams](#10-diagrams)
11. [Limitations and Future Work](#11-limitations-and-future-work)

---

## 1. Project Overview

### 1.1 Problem Statement

Natural disasters, particularly floods, pose an immediate threat to human life. When floods strike, rescue teams face the critical challenge of identifying and prioritizing victims for evacuation. Manual identification from aerial or drone imagery is slow, error-prone, and cannot scale to the coverage needed in large-scale flood events. There is a need for an automated system that can detect flood scenes, identify water regions, locate persons in distress, and rank them by rescue priority — all in near-real-time.

### 1.2 System Summary

FloodVision AI is an end-to-end AI-powered flood victim detection and rescue prioritization system. It takes a single image as input and runs a 7-stage inference pipeline: flood classification (is this a flood scene?), water segmentation (where is the water?), person detection (who is in the water?), water overlap computation (how much water surrounds each person?), victim labeling (who is a victim?), risk scoring (how urgent is the rescue?), and priority ranking (who gets rescued first?). The system combines four specialized neural networks with a classical computer vision fallback and a weighted risk scoring engine to produce actionable rescue priorities. A web-based frontend allows operators to upload images and view annotated results in real-time.

### 1.3 Key Contributions

1. **Multi-Stage Inference Pipeline**: A 7-stage pipeline that chains classification, segmentation, detection, overlap computation, labeling, and risk scoring into a single inference pass with early exit optimization.

2. **Water-Overlap Proxy Labeling**: A weakly-supervised approach to training the victim classifier using water overlap between person bounding boxes and the segmenter's water mask, eliminating the need for hand-labeled victim data.

3. **Classical Segmentation Fallback**: A blue-dominance + darkness + morphological cleanup fallback that activates when the neural segmenter has low confidence (sigmoid < 0.15), ensuring the pipeline never fails on water segmentation.

4. **Weighted Risk Scoring Engine**: A multi-factor scoring system that combines victim probability (0.35), water overlap (0.30), person size/proximity (0.25), and detector confidence (0.10) with an interaction bonus to produce actionable priority rankings.

5. **End-to-End Web Application**: A full-stack system with a FastAPI backend, React+Tailwind frontend, and GitHub Actions CI/CD pipeline, ready for deployment.

### 1.4 Technology Stack

| Category | Technology | Version |
|----------|-----------|---------|
| Language | Python | 3.9 |
| Deep Learning | PyTorch | 2.6.0+cu124 |
| CUDA | NVIDIA CUDA | 12.4 |
| Segmentation Models | segmentation-models-pytorch | 0.5.0 |
| Object Detection | Ultralytics (YOLO) | 8.4.87 |
| Web Framework | FastAPI | 0.128.8 |
| ASGI Server | Uvicorn | 0.39.0 |
| Frontend Framework | React | 19 |
| CSS Framework | Tailwind CSS | 4 |
| Animation | Framer Motion | 13 |
| Build Tool | Vite | Latest |
| CI/CD | GitHub Actions | - |
| Image Processing | Pillow, OpenCV, NumPy | 11.3.0, 5.0.0, 2.0.2 |
| ML Utilities | scikit-learn, pandas | 1.6.1, 2.3.3 |
| SAR Processing | tifffile | 2024.8.30 |

**Hardware**: GPU with CUDA support (CUDA 12.4). Training scripts detect GPU availability via `torch.cuda.is_available()` and fall back to CPU.

---

## 2. Data

### 2.1 Datasets Used

#### MEDIC (Multi-dataset for Identifying Crisis events)

| Property | Value |
|----------|-------|
| Source | https://crisisnlp.qcri.org/data/medic/MEDIC.tar.gz |
| Raw Size | 11.0 GB |
| Purpose | Binary flood classifier training |
| Splits | Train / Dev (→Val) / Test (pre-existing in TSV) |
| Format | Images + TSV metadata with `disaster_types` column |
| Labels | Binary: `flood` vs `non-flood` based on `disaster_types` |
| Preprocessing | `preprocess_medic.py` — copies images to `flood/` or `non-flood/` subdirs based on TSV label |

#### FloodNet

| Property | Value |
|----------|-------|
| Source | Dropbox direct link |
| Raw Size | 3.0 GB |
| Purpose | Water segmenter training and evaluation |
| Splits | Train / Val / Test (pre-existing in directory structure) |
| Format | JPEG images + PNG semantic labels (6 classes) |
| Classes | `background`, `water`, `building`, `road`, `vegetation`, `vehicle` |
| Water Classes | Class 5 (water) and Class 8 (pool) — class 1 (building-flooded) is excluded |
| Preprocessing | `preprocess_floodnet.py` — extracts binary water masks from semantic labels |
| Output | `data/processed/floodnet/{train,val,test}/images/*.jpg` + `masks/*.png` |

#### MonPara (People Detection in Flood)

| Property | Value |
|----------|-------|
| Source | Roboflow export |
| Purpose | Person detector training + victim classifier crop collection |
| Splits | Train / Val (renamed from `valid`) / Test (pre-existing from Roboflow) |
| Format | JPEG images + YOLO-format TXT labels |
| Classes | 1 class: `person` (class_id = 0) |
| Preprocessing | `preprocess_monpara.py` — validates YOLO labels, copies to processed dir |
| YAML Config | `train: train/images`, `val: val/images`, `test: test/images`, `nc: 1`, `names: ['person']` |

#### Sen1Floods11

| Property | Value |
|----------|-------|
| Source | Google Cloud Storage (`gs://sen1floods11/`) |
| Raw Size | 14.0 GB |
| Purpose | Segmenter training (SAR data) |
| Format | Sentinel-1 SAR `.tif` files (VV/VH polarization) |
| Splits | ~68% train / ~12% val / ~20% test (random split from scratch) |
| Split Method | `train_test_split(test_size=0.2, random_state=42)` then `train_test_split(test_size=0.15, random_state=42)` |
| Preprocessing | `preprocess_sen1floods11.py` — SAR→RGB conversion, binary water mask extraction |
| Limitation | Only 446/4461 chips used (10% subset) |
| SAR→RGB | VV→R, VH→G, (VV-VH)→B, each min-max normalized to [0,255] |

#### Victim Crops (Derived Dataset)

| Property | Value |
|----------|-------|
| Source | MonPara person crops + segmenter water overlap |
| Purpose | Victim classifier training |
| Generation | `collect_victim_crops.py` |
| Labels | Water-overlap proxy: overlap ≥ 0.20 → `victim`, else `notvictim` |
| Input Size | 224×224 with 20% margin padding |
| Split Mapping | MonPara train + Val → classifier Train; MonPara test → classifier Test |
| Timeout | 1-hour hard limit |

### 2.2 Data Preprocessing Pipeline

#### MEDIC Preprocessing (`preprocess_medic.py`)

1. Reads `MEDIC_{split}.tsv` files (train, dev, test)
2. For each row, copies the referenced image to `flood/` if `disaster_types == "flood"`, else `nonflood/`
3. Renames `dev/` split to `val/`
4. Output: `data/processed/medic/{train,val,test}/{flood,nonflood}/`

#### FloodNet Preprocessing (`preprocess_floodnet.py`)

1. Reads semantic label images (PNG with 6 classes)
2. Extracts binary water mask: pixels where class ∈ {5, 8} (water, pool)
3. Multiplies mask by 255 for PNG saving
4. Copies corresponding JPEG images
5. Output: `data/processed/floodnet/{train,val,test}/images/*.jpg` + `masks/*.png`

#### MonPara Preprocessing (`preprocess_monpara.py`)

1. Reads Roboflow YOLO export (`{train,valid,test}/images/*.jpg` + `labels/*.txt`)
2. Validates each label line: exactly 5 floats, class == 0, coords in [0,1], w>0, h>0
3. Renames `valid/` to `val/`
4. Verifies each image with `Image.verify()`
5. Writes `dataset.yaml` for Ultralytics training
6. Output: `data/processed/monpara/{train,val,test}/images/*.jpg` + `labels/*.txt`

#### Sen1Floods11 Preprocessing (`preprocess_sen1floods11.py`)

1. Reads SAR `.tif` files from `HandLabeled/S1Hand/`
2. SAR→RGB conversion:
   - If shape (2, H, W): VV→R, VH→G, (VV-VH)→B, each min-max scaled to [0,255] uint8
   - If shape (3+): take first 3 channels
   - If 2D: stack to 3-channel grayscale
3. Extracts binary water mask from `LabelHand/` labels (label == 1)
4. Random split (no pre-existing splits)
5. Output: `data/processed/sen1floods11/{train,val,test}/images/*.png` + `masks/*.png`

#### Victim Crops Collection (`collect_victim_crops.py`)

1. Loads pretrained segmenter
2. For each MonPara image, generates full-res water mask via segmenter
3. For each person detection (YOLO label), computes water overlap = `water_pixels_in_bbox / total_bbox_pixels`
4. Labels: overlap ≥ 0.20 → `victim`, else `notvictim`
5. Crops person box with 20% margin, pads to square, resizes to 224×224
6. Output: `data/processed/victim_crops/{train,test}/{victim,notvictim}/*.jpg` + `meta.csv`

### 2.3 Dataset Limitations

- **Sen1Floods11**: Only 10% of chips used (446/4461) due to computational constraints
- **Victim Crops**: Labels are weakly-supervised proxy labels, not hand-annotated
- **Domain Gap**: Training images (aerial/satellite) differ from deployment images (ground-level)
- **Class Imbalance**: Flood scenes are minority class in MEDIC; victim detections are rare in MonPara

---

## 3. Model Architectures

### 3.1 Flood Classifier

| Property | Value |
|----------|-------|
| Architecture | EfficientNetV2-Small (primary) |
| Baseline | ResNet-18 |
| Input | 224×224 RGB image |
| Output | 2-class softmax (flood, non-flood) |
| Pretrained | ImageNet (IMAGENET1K_V1) |
| Loss Function | FocalLoss (α=0.25, γ=2.0) |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-2) |
| Scheduler | CosineAnnealingLR (T_max=50) |
| Batch Size | 32 |
| Max Epochs | 50 |
| Early Stopping | Patience=10, monitor=F1 |
| Gradient Clipping | max_norm=1.0 |
| Training Data | MEDIC (binary flood/non-flood) |
| Eval Metric | Macro F1 |

**FocalLoss Formula** (from `utils/metrics.py:9-20`):
```
ce_loss = CrossEntropy(inputs, targets, weight=class_weights)
pt = exp(-ce_loss)
focal_loss = α × (1 - pt)^γ × ce_loss
return mean(focal_loss)
```

**Class Weight Computation** (from `utils/transforms.py`):
```
weights = 1.0 / (class_counts + 1e-6)
weights = weights / sum(weights) × num_classes
```

### 3.2 Water Segmenter

| Property | Value |
|----------|-------|
| Architecture | UNet + EfficientNet-B4 encoder (primary) |
| Baseline | DeepLabV3+ + ResNet-50 encoder |
| Input | 384×384 RGB image |
| Output | 1-channel water mask (sigmoid) |
| Pretrained | ImageNet encoder weights |
| Loss Function | DiceBCELoss (dice=0.5, bce=0.5) |
| Optimizer | AdamW (lr=1e-4) |
| Scheduler | CosineAnnealingLR (T_max=80) |
| Batch Size | 8 |
| Max Epochs | 80 |
| Early Stopping | Patience=15, monitor=mean IoU |
| Gradient Clipping | max_norm=1.0 |
| Training Data | Sen1Floods11 + FloodNet (multi-source) |
| Eval Metric | Mean IoU |
| Mask Filtering | Removed all-zero masks via `filter_nonempty_masks()` |

**DiceBCELoss Formula** (from `utils/metrics.py:23-36`):
```
bce = BCEWithLogitsLoss(pred, target)
pred_prob = sigmoid(pred)
intersection = sum(pred_prob × target)
dice = 1 - (2 × intersection + 1) / (sum(pred_prob) + sum(target) + 1)
return 0.5 × bce + 0.5 × dice
```

### 3.3 Person Detector

| Property | Value |
|----------|-------|
| Architecture | YOLO11m (primary) |
| Baseline | YOLO11n |
| Framework | Ultralytics |
| Input | 640×640 (letterboxed) |
| Output | Bounding boxes + confidence scores |
| Pretrained | Yes (COCO) |
| Optimizer | AdamW |
| Learning Rate | lr0=1e-4, lrf=1e-5 |
| Momentum | 0.937 |
| Weight Decay | 5e-4 |
| Batch Size | 16 |
| Max Epochs | 200 |
| Early Stopping | Patience=30 |
| Warmup Epochs | 3 |
| Scheduler | Cosine LR (`cos_lr=True`) |
| Augmentations | Mosaic=1.0, Mixup=0.1, Copy-paste=0.1 |
| Training Data | MonPara (person detection) |
| Eval Metric | mAP50 |

### 3.4 Victim Classifier

| Property | Value |
|----------|-------|
| Architecture | ResNet-18 |
| Input | 224×224 RGB person crop |
| Output | 2-class softmax (victim, not-victim) |
| Pretrained | None (random initialization) |
| Loss Function | FocalLoss (α=0.25, γ=2.0) |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-2) |
| Scheduler | CosineAnnealingLR (T_max=50) |
| Batch Size | 32 |
| Max Epochs | 50 |
| Early Stopping | Patience=10, monitor=F1 |
| Training Data | Victim crops (water-overlap proxy labels) |
| Label Threshold | water_overlap ≥ 0.20 → VICTIM |
| Eval Metric | Macro F1 |

### 3.5 Model Architecture Comparison Table

| Model | Architecture | Encoder/Backbone | Input Size | Output | Loss Function | Pretrained |
|-------|-------------|------------------|------------|--------|---------------|------------|
| Classifier | EfficientNetV2-S | - | 224×224 | 2 classes | FocalLoss(α=0.25, γ=2.0) | ImageNet |
| Classifier | ResNet-18 | - | 224×224 | 2 classes | FocalLoss(α=0.25, γ=2.0) | ImageNet |
| Segmenter | UNet | EfficientNet-B4 | 384×384 | 1 channel | DiceBCELoss(0.5, 0.5) | ImageNet |
| Segmenter | DeepLabV3+ | ResNet-50 | 384×384 | 1 channel | DiceBCELoss(0.5, 0.5) | ImageNet |
| Detector | YOLO11m | CSPDarknet | 640×640 | boxes + conf | YOLO built-in | COCO |
| Detector | YOLO11n | CSPDarknet | 640×640 | boxes + conf | YOLO built-in | COCO |
| Victim Classifier | ResNet-18 | - | 224×224 | 2 classes | FocalLoss(α=0.25, γ=2.0) | None |

### 3.6 Risk Scoring Engine

**Formula** (from `utils/prioritization.py:39-50`):

```
score = VICTIM_PROB_WEIGHT × victim_probability
      + WATER_OVERLAP_WEIGHT × water_overlap
      + PERSON_SIZE_WEIGHT × person_size
      + DETECTOR_CONFIDENCE_WEIGHT × detector_confidence

if victim_probability > INTERACTION_VICTIM_THRESHOLD
   AND water_overlap > INTERACTION_WATER_THRESHOLD:
    score += INTERACTION_BONUS / 100

return min(score, 1.0) × 100
```

**Weights and Thresholds** (from `utils/prioritization.py:10-30`):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `VICTIM_PROB_WEIGHT` | 0.35 | Weight for victim probability |
| `WATER_OVERLAP_WEIGHT` | 0.30 | Weight for water overlap ratio |
| `PERSON_SIZE_WEIGHT` | 0.25 | Weight for person size (proximity proxy) |
| `DETECTION_CONFIDENCE_WEIGHT` | 0.10 | Weight for YOLO detection confidence |
| `INTERACTION_BONUS` | 10.0 | Points added for high victim + high water |
| `INTERACTION_VICTIM_THRESHOLD` | 0.5 | Threshold for interaction bonus |
| `INTERACTION_WATER_THRESHOLD` | 0.5 | Threshold for interaction bonus |
| `CRITICAL_THRESHOLD` | 70 | Score ≥ 70 → CRITICAL |
| `HIGH_THRESHOLD` | 50 | Score ≥ 50 → HIGH |
| `MEDIUM_THRESHOLD` | 30 | Score ≥ 30 → MEDIUM |

**Priority Levels and Colors**:

| Level | Threshold | Color |
|-------|-----------|-------|
| CRITICAL | score ≥ 70 | #7c0000 |
| HIGH | score ≥ 50 | #dc2626 |
| MEDIUM | score ≥ 30 | #f59e0b |
| LOW | score < 30 | #16a34a |

**Note**: `flood_probability` is explicitly excluded from scoring (documented as redundant with the classifier gate — if the image isn't flood, the pipeline exits early).

---

## 4. Training Methodology

### 4.1 Training Configuration

| Parameter | Classifier | Segmenter | Detector | Victim Classifier |
|-----------|-----------|-----------|----------|-------------------|
| Device | CUDA / CPU | CUDA / CPU | CUDA / CPU | CUDA / CPU |
| Seed Management | `utils/seeding.py` | `utils/seeding.py` | `utils/seeding.py` | `utils/seeding.py` |
| Deterministic Mode | Yes | Yes | Yes | Yes |
| cuDNN Benchmark | Disabled | Disabled | Disabled | Disabled |

**Reproducibility** (from `utils/seeding.py:8-18`):
```python
os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### 4.2 Baseline Comparison Matrix

All baselines are trained via `run_baselines.py` with the following configuration:

| Parameter | Value |
|-----------|-------|
| Seeds | [42, 2024, 7] |
| Classifier Variants | EFV2-S, ResNet-18 |
| Segmenter Variants | UNet-EFB4, DeepLabV3+ |
| Detector Variants | YOLO11m, YOLO11n |
| Checkpoint Naming | `{model}_{arch}_s{seed}_best.pth` |
| Primary Models | EFV2-S (s42), UNet-EFB4 (s42), YOLO11m (s42) |

**Checkpoint Files**:
- Primary classifier: `models/classifier_best.pth`
- Baseline classifiers: `models/classifier_{arch}_s{seed}_best.pth`
- Primary segmenter: `models/segmenter_best.pth`
- Baseline segmenters: `models/segmenter_{arch}_s{seed}_best.pth`
- Primary detector: `models/detector/yolo11m_monpara_v2/weights/best.pt`
- Baseline detectors: `models/detector/{arch}_s{seed}_v2/weights/best.pt`

### 4.3 Pipeline Orchestration

The `run_pipeline.py` orchestrator runs 5 sequential stages via subprocess:

1. **Download**: `python3 01_data_collection/download_all.py`
2. **Preprocess**: Runs all 4 preprocessors in sequence
3. **Train**: Classifier → Segmenter → Detector (sequential)
4. **Evaluate**: Classifier → Segmenter → Detector → Cross-domain → End-to-end
5. **Deploy**: `uvicorn 07_deployment.api:app --host 0.0.0.0 --port 5678`

CLI: `python3 run_pipeline.py --stage {all, download, preprocess, train, evaluate, deploy}`

---

## 5. Evaluation

### 5.1 Evaluation Metrics

| Model Type | Metrics | Source |
|-----------|---------|--------|
| Classifier | Macro F1, AUC, Confusion Matrix, Per-class P/R/F1 | `utils/metrics.py:75-98` |
| Segmenter | Mean IoU, Precision, Recall, F1 | `utils/metrics.py:100-120` |
| Detector | mAP50, mAP50-95, Precision, Recall | Ultralytics built-in |
| End-to-End | Coverage MAE (pp), Coverage RMSE (pp), Flood Gate Recall | `evaluate_end_to_end.py:99-115` |

**IoU Formula** (from `utils/metrics.py:39-48`):
```
pred = (sigmoid(pred) > 0.5).float()
if target.max() > 1.5: target = (target > 0.5).float()  # legacy mask normalization
intersection = sum(pred × target)
union = sum(pred) + sum(target) - intersection
return (intersection + 1e-6) / (union + 1e-6)
```

**Precision/Recall/F1 Formula** (from `utils/metrics.py:51-59`):
```
pred_bin = (sigmoid(pred) > 0.5).float()
tp = sum(pred_bin × target)
fp = sum(pred_bin × (1 - target))
fn = sum((1 - pred_bin) × target)
precision = tp / (tp + fp + 1e-6)
recall = tp / (tp + fn + 1e-6)
f1 = 2 × precision × recall / (precision + recall + 1e-6)
```

### 5.2 Primary Model Results

*Source: `frontend/src/data/results.json`*

#### Flood Classifier (EfficientNetV2-Small)

| Split | Macro F1 | Majority F1 | AUC |
|-------|----------|-------------|-----|
| Test | 0.8804 | 0.9780 | 0.9667 |
| Val | 0.8671 | 0.9724 | 0.9526 |

**Test Confusion Matrix**:

|  | Predicted: Non-Flood | Predicted: Flood |
|--|---------------------|-----------------|
| **Actual: Non-Flood** | 1,124 | 191 |
| **Actual: Flood** | 433 | 13,892 |

**Test Per-Class Metrics**:

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| Non-Flood (0) | 0.7219 | 0.8548 | 0.7827 |
| Flood (1) | 0.9864 | 0.9698 | 0.9780 |

#### Water Segmenter (UNet + EfficientNet-B4)

| Split | Mean IoU | Precision | Recall | F1 | Samples |
|-------|----------|-----------|--------|-----|---------|
| Test | 0.7584 | 0.8510 | 0.8325 | 0.8206 | 229 |
| Val | 0.7311 | 0.8392 | 0.8152 | 0.7968 | 265 |

#### Person Detector (YOLO11m)

| Split | mAP50 | mAP50-95 | Precision | Recall |
|-------|-------|----------|-----------|--------|
| Test | 0.8702 | 0.5766 | 0.8251 | 0.8342 |
| Val | 0.8386 | 0.5778 | 0.8667 | 0.7457 |

### 5.3 Baseline Comparison

*Source: `frontend/src/data/results.json` (secondary models) + `evaluate_baselines.py`*

#### Classifier Baseline

| Variant | Macro F1 | AUC | Δ (vs Primary) |
|---------|----------|-----|----------------|
| EFV2-S (Primary, seed 42) | 0.8804 | 0.9667 | - |
| ResNet-18 (baseline) | 0.9650 (AUC) | - | see results.json |

#### Segmenter Baseline

| Variant | IoU | F1 | Δ (vs Primary) |
|---------|-----|-----|----------------|
| UNet-EFB4 (Primary, seed 42) | 0.7584 | 0.8206 | - |
| DeepLabV3+ (baseline) | 0.8005 (F1) | - | see results.json |

#### Detector Baseline

| Variant | mAP50 | Precision | Recall | Δ (vs Primary) |
|---------|-------|-----------|--------|----------------|
| YOLO11m (Primary, seed 42) | 0.8702 | 0.8251 | 0.8342 | - |
| YOLO11n (baseline) | 0.8185 (P) | 0.8185 | 0.7818 | see results.json |

### 5.4 End-to-End Evaluation

*Source: `results.json` (end_to_end_1786870413) + `evaluate_end_to_end.py`*

| Parameter | Value |
|-----------|-------|
| Images Evaluated | 60 |
| Sampling Seed | 42 |
| Errors | 0 |
| Coverage MAE | 9.63 percentage points |
| Coverage RMSE | 22.37 percentage points |
| Flood-Gated Images | 19/60 |
| GT-Flooded Images (>1% water) | 23/60 |
| Flood Gate Recall | 82.6% (19/23) |

### 5.5 Ablation Studies

#### Threshold Sweep (`ablation_study.py`)

Evaluated segmentation thresholds [0.3, 0.4, 0.5, 0.6, 0.7] on FloodNet test split, measuring pixel-level IoU/Precision/Recall/F1.

**Note**: The deployment threshold was later lowered to 0.10 (`SEGMENTATION_THRESHOLD` in `config.py`) after discovering the model's sigmoid outputs were often below 0.50.

#### Victim Classifier ON vs OFF (`victim_ablation.py`)

Risk-score delta from the victim classifier:

| Configuration | Risk Score | Delta |
|--------------|------------|-------|
| Disabled (victim_prob=0.5) | [computed] | - |
| Enabled (victim_prob=0.82) | [computed] | [delta] |

Scenario: water_overlap=0.8, detector_confidence=0.9, person_size=0.5.

#### Victim Recall Study (`victim_recall_study.py`)

Three approaches compared on MonPara test images:

| Approach | Method | Description |
|----------|--------|-------------|
| A | Classifier | victim_prob > 0.50 |
| B | Rule-based | water_overlap ≥ 0.20 |
| C | None | All detections labeled PERSON |

Ground truth: proxy_victim = (water_overlap ≥ 0.20) — same definition used to create training labels.

**Recommendation**: Rule-based approach (B) wins when recall is equal or better and F1 is within 5%, as it is simpler, model-independent, and has lower latency.

#### Cross-Domain Evaluation (`cross_domain_eval.py`)

| Transfer | Source → Target | Metric | Value |
|----------|----------------|--------|-------|
| Classifier | MEDIC → FloodNet | Mean p(flood) | [computed] |
| Segmenter | Sen1Floods11 → FloodNet | Mean IoU | [computed] |
| Detector | MonPara → FloodNet | Avg detections/image | [computed] |

### 5.6 Results Summary Tables

#### Primary Model Results (IEEE-ready)

| Model | Variant | Metric | Test Score |
|-------|---------|--------|------------|
| Classifier | EFV2-S | Macro-F1 | 0.8804 |
| Classifier | EFV2-S | AUC | 0.9667 |
| Segmenter | UNet-EFB4 | IoU | 0.7584 |
| Segmenter | UNet-EFB4 | F1 | 0.8206 |
| Detector | YOLO11m | mAP50 | 0.8702 |
| Detector | YOLO11m | Precision | 0.8251 |
| Detector | YOLO11m | Recall | 0.8342 |
| End-to-End | Full Pipeline | Coverage MAE | 9.63 pp |
| End-to-End | Full Pipeline | Coverage RMSE | 22.37 pp |
| End-to-End | Full Pipeline | Flood Gate Recall | 82.6% |

---

## 6. Inference Pipeline

### 6.1 Pipeline Architecture

*Source: `07_deployment/pipeline.py`*

The inference pipeline runs 7 stages sequentially:

| Stage | Name | Model/Method | Input | Output |
|-------|------|-------------|-------|--------|
| 1 | Input | - | RGB PIL Image | Image tensor |
| 2 | Classification | EfficientNetV2-S | 224×224 tensor | `is_flood`, `flood_prob` |
| 3 | Segmentation | UNet-B4 / Classical fallback | 384×384 tensor | Water mask + coverage % |
| 4 | Detection | YOLO11m | Original image | Person bounding boxes |
| 5 | Water Overlap | bbox-mask intersection | Boxes + mask | `water_ratio` per person |
| 6 | Victim Labeling | Rule: water_ratio ≥ 0.20 | Water ratios | `is_victim` per person |
| 7 | Risk Score | Weighted scoring engine | VictimFactors | Risk score + priority |

**Early Exit**: If Stage 2 classifies `is_flood = False`, the pipeline returns immediately without running Stages 3-7.

### 6.2 Classical Segmentation Fallback

*Source: `07_deployment/pipeline.py:161-215`*

When the segmenter's maximum sigmoid output is below 0.15, the classical fallback activates:

1. **Blue dominance**: `B - (R + G) / 2 > 10`
2. **Darkness**: `brightness < 170` (mean of R, G, B)
3. **Blue > Red**: `B > R`
4. **Morphological cleanup**: Close (2 iterations) + Open (1 iteration) with 7×7 elliptical kernel
5. **Connected component filtering**: `min_area = max(256, 0.5% of total pixels)`
6. **Speckle removal**: `min_area = max(64, 0.01% of total pixels)`

### 6.3 Thresholds and Configuration

*Source: `07_deployment/config.py`*

| Parameter | Value | Description |
|-----------|-------|-------------|
| `CLASSIFICATION_THRESHOLD` | 0.50 | Min flood probability to proceed |
| `SEGMENTATION_THRESHOLD` | 0.10 | Sigmoid threshold for water mask |
| `DETECTION_CONFIDENCE` | 0.50 | Min YOLO confidence for detection |
| `DETECTION_IOU` | 0.50 | YOLO NMS IoU threshold |
| `MAX_IMAGE_BYTES` | 10,485,760 (10 MB) | Max upload image size |
| `MAX_VIDEO_BYTES` | 52,428,800 (50 MB) | Max upload video size |
| `MAX_IMAGE_PIXELS` | 50,000,000 | Decompression bomb guard |
| `MAX_VIDEO_FRAMES` | 1,000 | Max video frames processed |
| `ALLOWED_IMAGE_FORMATS` | jpeg, jpg, png, webp, bmp, tiff,tif | |
| `ALLOWED_VIDEO_FORMATS` | mp4, mov, avi, mkv, webm | |
| `CORS_ORIGINS` | localhost:5173, localhost:3456 | Dev server origins |

### 6.4 Annotation System

*Source: `07_deployment/annotation.py`*

| Property | Victim | Safe |
|----------|--------|------|
| Border Color | #ff2020 | #eab308 |
| Border Width | 4px | 3px |
| Inner Border | #ff8888, 2px, inset 3px | - |
| Label Format | `VICTIM \| {conf}% conf` | `SAFE \| {conf}% conf` |
| Font | DejaVuSans-Bold | DejaVuSans-Bold |
| Font Size | `max(26, min(72, min(w,h) × 0.075))` | Same |
| Text Color | #ffffff (white) | #ffffff (white) |

### 6.5 Water Overlap Computation

*Source: `07_deployment/pipeline.py:256-263`*

```python
def compute_water_overlap(bbox, mask_np, img_w, img_h):
    # Map bbox coordinates to mask coordinates
    mx1 = max(0, min(int(x1 * mask_w / img_w), mask_w - 1))
    # ... (similar for my1, mx2, my2)
    bbox_region = mask_np[my1:my2+1, mx1:mx2+1]
    return float(bbox_region.sum()) / max(bbox_region.size, 1)
```

**Three-Layer Clamping**:
1. **Computation**: `max(0, min(..., mask_size - 1))` — coordinate clamping
2. **Serialization**: `round(water_ratio, 4)` — JSON-safe precision
3. **Frontend**: `Math.min(1, Math.max(0, waterOverlap))` — display clamping

---

## 7. Deployment

### 7.1 API Design

*Source: `07_deployment/api.py`*

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/api/health` | GET | None | System status, device, model availability |
| `/api/inference` | POST | Bearer token | Image upload → full pipeline result |
| `/api/inference/video` | POST | Bearer token | Video upload → frame-by-frame results |

**Request/Response Format**:

- **Image Inference**: `multipart/form-data` with `file` field
- **Video Inference**: `multipart/form-data` with `file` field; extracts ~1 FPS
- **Response**: JSON with classification, segmentation, detection, and prioritization results
- **Authentication**: `Authorization: Bearer {FLOODVISION_API_TOKEN}` header

**Video Processing**:
- Frame extraction: `max(1, int(fps))` — approximately 1 frame per second
- Each frame: `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` → PIL Image → `run_pipeline()`
- Max frames: 1,000

### 7.2 Frontend Application

*Source: `frontend/`*

| Property | Value |
|----------|-------|
| Framework | React 19 |
| CSS | Tailwind CSS 4 |
| Animation | Framer Motion 13 |
| Icons | Lucide React |
| Build Tool | Vite |
| Bundle Size | ~506 KB (after recharts removal) |

**Pages**:

| Page | Description |
|------|-------------|
| Home | Hero section, capability cards, horizontal pipeline flow, deployment stats |
| Analyze | Image/Video/Webcam upload, processing overlay, annotated results, detection cards |
| Research | Model performance panels with toggle-aware data, gauge charts, confusion matrices |
| Pipeline | 7-stage vertical flow with glassmorphism cards, animated connectors, progressive disclosure |

**API Integration** (`frontend/src/api/client.js`):
- Base URL: Vite proxy → `localhost:5678`
- Endpoints: `POST /api/inference`, `POST /api/inference/video`, `GET /api/health`

### 7.3 Deployment Configuration

| Parameter | Value |
|-----------|-------|
| Backend Host | 0.0.0.0 |
| Backend Port | 5678 |
| Frontend Port | 3456 |
| Vite Dev Server | localhost:5173 |
| Proxy Target | localhost:5678 |
| Models Loaded | 4 (classifier, segmenter, detector, victim_classifier) |

**CORS Configuration**:
```python
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3456",
    "http://127.0.0.1:3456",
]
```

### 7.4 CI/CD

*Source: `.github/workflows/ci.yml`*

| Property | Value |
|----------|-------|
| Trigger | Push to `main`, Pull requests |
| Runner | `ubuntu-latest` |
| Python Version | 3.9 |
| PyTorch (CI) | CPU-only wheels |
| Test Command | `python -m pytest tests/ -q` |
| Environment Variable | `CI=1` |

---

## 8. Testing

### 8.1 Test Suite

| Property | Value |
|----------|-------|
| Framework | pytest |
| Total Tests | 55 |
| All Passing | Yes |

### 8.2 Test Files

| File | Tests | Description |
|------|-------|-------------|
| `tests/test_api.py` | ~12 | API endpoint validation, upload limits, auth |
| `tests/test_pipeline.py` | ~12 | Pipeline integration, model loading, error handling |
| `tests/test_metrics.py` | ~12 | Loss functions, IoU, precision/recall/F1 |
| `tests/test_prioritization.py` | ~10 | Risk scoring, priority levels, edge cases |
| `tests/test_transforms.py` | ~9 | Data augmentation, normalization, mask binarization |

---

## 9. Project Structure

### 9.1 Directory Layout

```
Flood_Research_Project/
├── 01_data_collection/          # Dataset downloaders
│   └── download_all.py          # Unified downloader for all 4 datasets
├── 02_data_preprocessing/       # Format conversion and splitting
│   ├── preprocess_medic.py      # MEDIC TSV → flood/non-flood
│   ├── preprocess_floodnet.py   # FloodNet semantic → binary water masks
│   ├── preprocess_monpara.py    # MonPara YOLO validation + copy
│   ├── preprocess_sen1floods11.py # SAR → RGB conversion
│   └── collect_victim_crops.py  # Weakly-supervised victim crop generation
├── 05_training/                 # Model training scripts
│   ├── train_classifier.py      # Flood classifier (EFV2-S / ResNet-18)
│   ├── train_segmenter.py       # Water segmenter (UNet / DeepLabV3+)
│   ├── train_detector.py        # Person detector (YOLO11m / YOLO11n)
│   ├── train_victim_classifier.py # Victim classifier (ResNet-18)
│   └── run_baselines.py         # Baseline training orchestrator
├── 06_evaluation/               # Metrics, baselines, ablations
│   ├── evaluate_classifier.py   # Classifier evaluation
│   ├── evaluate_segmenter.py    # Segmenter evaluation
│   ├── evaluate_detector.py     # Detector evaluation
│   ├── evaluate_baselines.py    # Side-by-side baseline comparison
│   ├── evaluate_end_to_end.py   # Full pipeline evaluation
│   ├── ablation_study.py        # Threshold sweep + victim contribution
│   ├── victim_ablation.py       # Victim classifier ON/OFF ablation
│   ├── victim_recall_study.py   # Three-approach recall comparison
│   └── cross_domain_eval.py     # Cross-dataset generalization
├── 07_deployment/               # API, pipeline, config
│   ├── pipeline.py              # Shared inference pipeline (single source of truth)
│   ├── api.py                   # FastAPI server
│   ├── config.py                # Production configuration
│   └── annotation.py            # Detection label drawing
├── utils/                       # Shared utilities
│   ├── metrics.py               # Loss functions + evaluation metrics
│   ├── prioritization.py        # Risk scoring engine
│   ├── transforms.py            # Data augmentation transforms
│   ├── datasets.py              # Segmentation dataset class
│   ├── paths.py                 # Path constants
│   ├── results.py               # Results persistence
│   └── seeding.py               # Reproducibility
├── tests/                       # 55 pytest tests
│   ├── test_api.py
│   ├── test_pipeline.py
│   ├── test_metrics.py
│   ├── test_prioritization.py
│   └── test_transforms.py
├── frontend/                    # React application
│   ├── src/
│   │   ├── App.jsx              # Router + layout
│   │   ├── pages/
│   │   │   ├── Home.jsx         # Landing page
│   │   │   ├── Analyze.jsx      # Image/video analysis
│   │   │   ├── Research.jsx     # Model performance
│   │   │   └── Pipeline.jsx     # Pipeline visualization
│   │   ├── components/
│   │   │   ├── ui/              # Reusable UI components
│   │   │   └── layout/          # Navbar, footer, page wrapper
│   │   ├── api/client.js        # API integration
│   │   └── data/results.json    # Model evaluation results
│   ├── vite.config.js           # Build + proxy config
│   └── package.json             # Dependencies
├── .github/workflows/ci.yml    # GitHub Actions CI/CD
├── run_pipeline.py              # End-to-end orchestrator
├── requirements.txt             # Python dependencies (pinned)
├── data/                        # Raw + processed datasets
├── models/                      # Trained checkpoints
└── results/                     # Evaluation outputs
```

### 9.2 Key Files

| File | Description |
|------|-------------|
| `07_deployment/pipeline.py` | Single source of truth for the inference pipeline |
| `07_deployment/api.py` | FastAPI web server with image/video endpoints |
| `07_deployment/config.py` | All deployment thresholds and configuration |
| `utils/prioritization.py` | Risk scoring formula and priority assignment |
| `utils/metrics.py` | FocalLoss, DiceBCELoss, IoU, P/R/F1 evaluation |
| `utils/transforms.py` | Data augmentation for classifier and segmenter |
| `frontend/src/data/results.json` | Complete evaluation results for all models |
| `run_pipeline.py` | End-to-end orchestration (download → deploy) |
| `05_training/run_baselines.py` | Baseline training matrix (seeds × architectures) |
| `02_data_preprocessing/collect_victim_crops.py` | Weakly-supervised victim label generation |

---

## 10. Diagrams

### Figure 1: High-Level System Architecture

```mermaid
flowchart TD
    subgraph Data["Data Sources"]
        MEDIC["MEDIC<br/>11GB<br/>Flood/Non-flood"]
        FloodNet["FloodNet<br/>3GB<br/>Water masks"]
        MonPara["MonPara<br/>YOLO boxes<br/>Person detection"]
        S1Floods["Sen1Floods11<br/>446/4461 chips<br/>SAR → RGB"]
    end

    subgraph Training["Model Training"]
        Classifier["Classifier<br/>EFV2-S<br/>Binary flood"]
        Segmenter["Segmenter<br/>UNet-B4<br/>Water mask"]
        Detector["Detector<br/>YOLO11m<br/>Person boxes"]
        Victim["Victim Classifier<br/>ResNet-18<br/>Proxy labels"]
    end

    subgraph Eval["Evaluation"]
        Baselines["Baselines<br/>ResNet18 / DeepLab / YOLO11n"]
        Ablations["Ablations<br/>Threshold sweep<br/>ON/OFF study"]
        E2E["End-to-End<br/>Coverage MAE<br/>Gate Recall"]
    end

    subgraph Deploy["Deployment"]
        API["FastAPI<br/>:5678"]
        Frontend["React+Tailwind<br/>:3456"]
    end

    MEDIC --> Classifier
    FloodNet --> Segmenter
    S1Floods --> Segmenter
    MonPara --> Detector
    MonPara --> Victim

    Classifier --> Baselines
    Segmenter --> Baselines
    Detector --> Baselines
    Classifier --> E2E
    Segmenter --> E2E
    Detector --> E2E
    Victim --> Ablations

    E2E --> API
    API --> Frontend
```

*Caption: High-level system architecture showing data flow from raw datasets through training, evaluation, and deployment.*

---

### Figure 2: Inference Pipeline Flow

```mermaid
flowchart TD
    A["Stage 1: Input Image<br/>(RGB PIL)"] --> B{"Stage 2: Classification<br/>EFV2-S<br/>flood_prob ≥ 0.50?"}
    B -->|No flood| C["Early Exit:<br/>Not a flood scene"]
    B -->|Flood detected| D{"Stage 3: Segmentation<br/>sigmoid ≥ 0.15?"}
    D -->|Yes: Model path| E["UNet-B4<br/>Binary mask at threshold 0.10"]
    D -->|No: Fallback| F["Classical:<br/>Blue-dom + Darkness<br/>+ Morphological cleanup"]
    E --> G["Stage 4: Detection<br/>YOLO11m<br/>conf=0.50, iou=0.50"]
    F --> G
    G --> H["Stage 5: Water Overlap<br/>bbox ∩ mask intersection<br/>water_ratio = overlap%"]
    H --> I{"Stage 6: Victim Label<br/>water_ratio ≥ 0.20?"}
    I -->|Yes| J["Label: VICTIM<br/>Red annotation"]
    I -->|No| K["Label: SAFE<br/>Yellow annotation"]
    J --> L["Stage 7: Risk Score<br/>0.35×victim + 0.30×water<br/>+ 0.25×size + 0.10×conf<br/>+ interaction bonus"]
    K --> L
    L --> M["Priority: CRITICAL/HIGH/MEDIUM/LOW"]
```

*Caption: 7-stage inference pipeline flow with early exit at Stage 2 and classical fallback at Stage 3.*

---

### Figure 3: Training Data Flow

```mermaid
flowchart LR
    subgraph Datasets
        MEDIC["MEDIC<br/>flood/non-flood"]
        FloodNet["FloodNet<br/>images + masks"]
        S1Floods["Sen1Floods11<br/>SAR → RGB"]
        MonPara["MonPara<br/>YOLO boxes"]
    end

    subgraph Models
        Classifier["Classifier<br/>EFV2-S"]
        Segmenter["Segmenter<br/>UNet-B4"]
        Detector["Detector<br/>YOLO11m"]
        Victim["Victim Classifier<br/>ResNet-18"]
    end

    subgraph Derived
        VictimCrops["Victim Crops<br/>overlap ≥ 0.20"]
    end

    MEDIC -->|"binary labels"| Classifier
    FloodNet -->|"water masks"| Segmenter
    S1Floods -->|"SAR→RGB, masks"| Segmenter
    MonPara -->|"YOLO boxes"| Detector
    MonPara -->|"person crops"| VictimCrops
    Segmenter -->|"water overlap"| VictimCrops
    VictimCrops -->|"proxy labels"| Victim
```

*Caption: Training data flow showing how each dataset feeds into specific models, including weakly-supervised victim crop collection.*

---

### Figure 4: Deployment Architecture

```mermaid
flowchart TD
    User["User<br/>Browser"] --> Frontend["Frontend<br/>React + Tailwind<br/>port 3456"]
    Frontend -->|"Vite proxy<br/>/api/*"| Backend["Backend<br/>FastAPI + Uvicorn<br/>port 5678"]
    Backend --> Auth{"Auth Check<br/>Bearer Token"}
    Auth -->|"Valid"| Pipeline["Pipeline<br/>run_pipeline()"]
    Auth -->|"Invalid"| Reject["401 Unauthorized"]
    Pipeline --> C["Classifier<br/>EFV2-S"]
    Pipeline --> S["Segmenter<br/>UNet-B4"]
    Pipeline --> D["Detector<br/>YOLO11m"]
    Pipeline --> V["Victim Classifier<br/>ResNet-18"]
    Pipeline -->|"JSON response"| Backend
    Backend -->|"Result"| Frontend
    Frontend -->|"Annotated image<br/>+ detection cards"| User
```

*Caption: Deployment architecture showing the full request flow from browser to API to inference pipeline.*

---

### Figure 5: Risk Score Formula

```mermaid
flowchart LR
    VP["Victim Probability<br/>× 0.35"] --> RS["Risk Score<br/>(0–100)"]
    WO["Water Overlap<br/>× 0.30"] --> RS
    PS["Person Size<br/>× 0.25"] --> RS
    DC["Detector Conf<br/>× 0.10"] --> RS
    VP -->|"vp > 0.5 AND<br/>wo > 0.5"| IB["Interaction Bonus<br/>+10 pts"]
    WO --> IB
    IB --> RS
    RS --> PL{"Priority Level"}
    PL -->|"≥ 70"| CR["CRITICAL<br/>#7c0000"]
    PL -->|"≥ 50"| HI["HIGH<br/>#dc2626"]
    PL -->|"≥ 30"| ME["MEDIUM<br/>#f59e0b"]
    PL -->|"< 30"| LO["LOW<br/>#16a34a"]
```

*Caption: Risk scoring engine showing weighted inputs, interaction bonus, and priority level thresholds.*

---

### Figure 6: Data Preprocessing Flow

```mermaid
flowchart TD
    subgraph MEDIC["MEDIC"]
        M1["MEDIC TSV files"] --> M2["preprocess_medic.py"]
        M2 -->|"disaster_types == flood"| M3["flood/ non-flood/"]
    end

    subgraph FloodNet["FloodNet"]
        F1["Semantic labels<br/>(6 classes)"] --> F2["preprocess_floodnet.py"]
        F2 -->|"classes 5,8 → water"| F3["Binary water masks"]
    end

    subgraph MonPara["MonPara"]
        MP1["Roboflow YOLO export"] --> MP2["preprocess_monpara.py"]
        MP2 -->|"valid/ → val/<br/>Label validation"| MP3["Validated YOLO boxes"]
    end

    subgraph S1Floods["Sen1Floods11"]
        S1["SAR .tif files<br/>(VV, VH)"] --> S2["preprocess_sen1floods11.py"]
        S2 -->|"VV→R, VH→G<br/>(VV-VH)→B<br/>split 68/12/20"| S3["RGB images + masks"]
    end
```

*Caption: Data preprocessing flow for each dataset showing format conversions and label extraction.*

---

### Figure 7: Evaluation Methodology

```mermaid
flowchart TD
    subgraph Models["Trained Models"]
        C["Classifier<br/>classifier_best.pth"]
        S["Segmenter<br/>segmenter_best.pth"]
        D["Detector<br/>yolo11m/weights/best.pt"]
    end

    subgraph EvalScripts["Evaluation Scripts"]
        EC["evaluate_classifier.py"]
        ES["evaluate_segmenter.py"]
        ED["evaluate_detector.py"]
        EB["evaluate_baselines.py"]
        E2E["evaluate_end_to_end.py"]
    end

    subgraph Metrics["Metrics"]
        CM["Confusion Matrix<br/>Macro F1, AUC"]
        IOU["IoU, P, R, F1"]
        MAP["mAP50, P, R"]
    end

    subgraph Results["Results"]
        RJ["results.json"]
        FE["Frontend Display"]
    end

    C --> EC
    S --> ES
    D --> ED
    C --> EB
    S --> EB
    D --> EB
    C --> E2E
    S --> E2E
    D --> E2E

    EC --> CM
    ES --> IOU
    ED --> MAP
    EB --> CM
    EB --> IOU
    EB --> MAP
    E2E --> RJ

    CM --> RJ
    IOU --> RJ
    MAP --> RJ
    RJ --> FE
```

*Caption: Evaluation methodology showing how trained models feed into evaluation scripts, produce metrics, and aggregate into results.json for frontend display.*

---

## 11. Limitations and Future Work

### 11.1 Known Limitations

1. **Dataset Limitations**: Sen1Floods11 uses only a 10% subset (446/4461 chips) due to computational constraints, potentially limiting the segmenter's generalization.

2. **Victim Classifier Labels**: The victim classifier is trained on weakly-supervised proxy labels (water overlap ≥ 0.20), not hand-annotated ground truth. The victim recall study recommends removing the classifier from the labeling path and using the rule-based approach instead.

3. **Domain Gap**: Training data (aerial/satellite imagery from MEDIC, FloodNet, Sen1Floods11) differs significantly from deployment scenarios (ground-level drone imagery), causing the segmenter to sometimes produce low-confidence outputs.

4. **Classical Fallback Limitations**: The blue-dominance fallback may misclassify blue buildings, swimming pools, or sky reflections as water.

5. **No Real-Time Streaming**: The current system processes individual images or pre-recorded videos; there is no live video stream support.

6. **No Cross-Domain Detector Evaluation**: The detector is trained and evaluated on MonPara only; its performance on aerial flood imagery (FloodNet) is not formally benchmarked.

### 11.2 Future Directions

1. **Larger Dataset Usage**: Utilize the full Sen1Floods11 dataset (4461 chips) and incorporate WorldFloods (76GB) for segmenter training.

2. **Real-Time Video Streaming**: Add WebSocket-based live video processing for drone feeds.

3. **Multi-Spectral Input**: Incorporate SAR polarization channels directly rather than converting to RGB, preserving more water detection information.

4. **Edge Deployment**: Optimize models via quantization or pruning for deployment on edge devices (drones, mobile).

5. **Hand-Annotated Victim Data**: Create a properly labeled victim dataset to replace the proxy labels and improve victim classifier accuracy.

6. **Confidence Calibration**: Add temperature scaling or Platt calibration to improve the reliability of probability outputs from the classifier and segmenter.

---

*Document generated from FloodVision AI codebase. All metrics sourced from `frontend/src/data/results.json` and source code. Last updated: 2026-08-18.*

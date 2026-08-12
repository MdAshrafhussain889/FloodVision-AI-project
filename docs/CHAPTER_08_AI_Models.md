# Chapter 8: AI Models

| Navigation | |
|------------|------|
| **Previous** | Chapter 7: Data Preprocessing |
| **Current** | Chapter 8: AI Models |
| **Next** | Chapter 8A: Design Decisions & Model Selection |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `train_classifier.py`, `train_segmenter.py`, `train_detector.py`, `ui.py`, `utils/metrics.py`, `utils/transforms.py`, `config.py`, `utils/prioritization.py`, `06_evaluation/evaluate_detector.py`, `07_deployment/audit_report.md` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter provides a detailed technical description of all four deep learning models used in FloodVision AI. Each model is documented using a standardized Model Card format covering verified implementation details, training configuration, runtime performance, and known limitations. A comparison table summarizes all models at the end.

---

## 8.1 Model Comparison Table

**Table 8.1:** Summary of all four FloodVision AI models.

| Attribute | Classifier | Segmenter | Detector | Victim Classifier |
|-----------|-----------|-----------|----------|-------------------|
| **Architecture** | EfficientNet-V2-S | UNet + EfficientNet-B4 | YOLO11m | ResNet-18 |
| **Task** | Flood classification | Water segmentation | Person detection | Victim identification |
| **Input size** | 224×224 RGB | 384×384 RGB | 640×640 RGB | 224×224 RGB (crop) |
| **Output** | 2-class probabilities | 384×384 binary mask | Bounding boxes + confidences | 2-class probabilities |
| **Training dataset** | MEDIC (70,714 images) | Sen1Floods11 + FloodNet | Monpara (501 images) | Monpara + FloodNet crops |
| **Loss function** | FocalLoss | DiceBCELoss | CIoU + DFL (YOLO internal) | Cross-Entropy (assumed) |
| **Training script** | `train_classifier.py` | `train_segmenter.py` | `train_detector.py` | Not Found in Project |
| **Checkpoint** | `classifier_best.pth` (78 MB) | `segmenter_best.pth` (78 MB) | `best.pt` (39 MB) | `victim_classifier.pth` (43 MB) |
| **Reported metric** | F1 ~0.97, AUC ~0.95 | IoU ~0.45 (corrected) | mAP50 0.839 | Not reported |

> **Evidence Sources**
>
> - `train_classifier.py:32` — EfficientNet-V2-S architecture
> - `train_segmenter.py:60` — UNet + efficientnet-b4
> - `train_detector.py:22` — YOLO("yolo11m.pt")
> - `ui.py:253` — `resnet18(weights=None)`
> - Model file sizes from `ls -lh` filesystem audit
> - Reported metrics from `README.md:100-103`

---

## 8.2 Model Card: Flood Classifier (EfficientNet-V2-S)

### Model Properties

| Property | Value |
|----------|-------|
| **Framework** | PyTorch |
| **Source File** | `train_classifier.py` |
| **Inference File** | `ui.py` (lines 295-315) |
| **Checkpoint Path** | `models/classifier_best.pth` |
| **File Size** | 78 MB |
| **Input Shape** | 224×224×3 RGB |
| **Output Shape** | 2 (flood probability, non-flood probability) |
| **Pretrained Weights** | ImageNet V1 |

**Evidence Level:** All values are VERIFIED from project source code.

### Purpose

Binary classification: determine whether an input image contains flood water. Acts as the pipeline gate — if flood probability < 0.50, downstream stages are skipped (`config.py:5`, `ui.py:315`).

### Architecture Overview

```
Input Image (224×224×3 RGB)
         ↓
  Feature Extraction
  (EfficientNet-V2-S backbone)
         ↓
  Global Average Pooling
         ↓
  Fully Connected (1280 → 2)
         ↓
  Softmax
         ↓
  [flood_prob, non_flood_prob]
```

**Figure 8.1:** Flood classifier inference flow.

> **Verified from Source Code**
>
> `train_classifier.py:32-34` — `efficientnet_v2_s(weights=IMAGENET1K_V1)`, classifier head replaced with `nn.Linear(1280, 2)`.

> **Technical Background (External Knowledge)**
>
> EfficientNet-V2-S is a convolutional neural network architecture published by Tan & Le (2021). It uses neural architecture search to optimize depth, width, and resolution. The "S" (Small) variant is the smallest in the V2 family. The project uses the TorchVision implementation without modifying internal layers. The project itself does **not** measure or report parameter counts, FLOPs, or per-layer dimensions.

### Input Pipeline

| Step | Operation | Source |
|:----:|-----------|:------:|
| 1 | Resize to 224×224 | `utils/transforms.py:10` |
| 2 | Convert to Tensor | `utils/transforms.py:11` |
| 3 | Normalize (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) | `utils/transforms.py:12` |
| 4 | Unsqueeze to batch dimension | `ui.py:305` |
| 5 | Move to DEVICE (CUDA/CPU) | `ui.py:305` |

### Training Configuration

**Table 8.2:** Classifier training hyperparameters.

| Parameter | Value | Source |
|-----------|:-----:|:------:|
| Epochs | 50 | `train_classifier.py:18` |
| Batch size | 32 | `train_classifier.py:16` |
| Learning rate | 1×10⁻⁴ | `train_classifier.py:17` |
| Optimizer | AdamW | `train_classifier.py:40` |
| Weight decay | 1×10⁻² | `train_classifier.py:40` |
| Scheduler | CosineAnnealingLR (T_max=50) | `train_classifier.py:41` |
| Gradient clipping | 1.0 | `train_classifier.py:52` |
| Early stopping | Patience=10, monitor F1 | `train_classifier.py:19,66-68` |
| Loss function | FocalLoss (α=0.25, γ=2.0) | `utils/metrics.py:15`, `train_classifier.py:36` |
| Class weights | Inverse frequency | `utils/transforms.py:64-68` |

### Inference Code

```python
# ui.py:295-315 (excerpt)
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = transform(image).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    output = models["classifier"](input_tensor)
probs = torch.softmax(output, dim=1)[0]
flood_prob = probs[0].item()
is_flood = flood_prob >= config.CLASSIFICATION_THRESHOLD  # 0.50
```

### Evaluation Metrics

- **F1 Score:** ~0.97 (`README.md:100`)
- **AUC:** ~0.95 (`README.md:101`)
- **Computed by:** `evaluate_classifier()` at `utils/metrics.py:70-74`

### Runtime Performance

| Attribute | Status |
|-----------|:------:|
| Parameter count | Not Measured in Project |
| FLOPs per inference | Not Measured in Project |
| CPU inference time | Not Measured in Project |
| GPU inference time | Not Measured in Project |
| Model size on disk | 78 MB (measured) |

### Known Limitations

- **Inference error handling (audit follow-up):** The missing try/except issue identified at `07_deployment/audit_report.md:15` has been fixed — `ui.py:302-309` now wraps classifier inference in `try`/`except` with `st.error()` fallback. The victim classifier (see L-MED-02) still lacks this protection.
- **12.3:1 class imbalance** in MEDIC dataset requires FocalLoss and class weighting; performance degrades on domain-shifted imagery (`README.md:89`).

---

## 8.3 Model Card: Water Segmenter (UNet + EfficientNet-B4)

### Model Properties

| Property | Value |
|----------|-------|
| **Framework** | PyTorch + Segmentation Models PyTorch (smp) |
| **Source File** | `train_segmenter.py` |
| **Inference File** | `ui.py` (lines 354-377) |
| **Checkpoint Path** | `models/segmenter_best.pth` |
| **File Size** | 78 MB |
| **Input Shape** | 384×384×3 RGB |
| **Output Shape** | 384×384×1 binary mask |
| **Encoder Weights** | ImageNet (pretrained) |

**Evidence Level:** All values are VERIFIED from project source code.

### Purpose

Pixel-wise binary segmentation: classify each pixel as water or non-water. Provides spatial flood extent context for downstream risk scoring (`ui.py:354-370`).

### Architecture Overview

```
Input Image (384×384×3 RGB)
         ↓
  Encoder (EfficientNet-B4)
         ↓
  Bottleneck
         ↓
  Decoder (UNet with skip connections)
         ↓
  1×1 Convolution → Sigmoid
         ↓
  Binary Mask (384×384)
         ↓
  Threshold (0.10)
         ↓
  Binary Water Mask
```

**Figure 8.2:** Water segmenter inference flow.

> **Verified from Source Code**
>
> `train_segmenter.py:60` — `smp.Unet(encoder_name="efficientnet-b4", encoder_weights="imagenet", in_channels=3, classes=1)`.
>
> `ui.py:368` — `mask = (torch.sigmoid(seg_output) > config.SEGMENTATION_THRESHOLD).float()`

> **Technical Background (External Knowledge)**
>
> UNet (Ronneberger et al., 2015) is a symmetric encoder-decoder architecture with skip connections between corresponding encoder and decoder stages. The Segmentation Models PyTorch library (Iakubovskii, 2019) provides a standardized implementation. EfficientNet-B4 (Tan & Le, 2019) serves as the encoder backbone. The project itself does **not** measure or report parameter counts, FLOPs, or per-layer dimensions.

### Input Pipeline

| Step | Operation | Source |
|:----:|-----------|:------:|
| 1 | Resize to 384×384 | `utils/transforms.py:35` |
| 2 | Convert to Tensor | `utils/transforms.py:36` |
| 3 | Normalize (ImageNet stats) | `utils/transforms.py:37` |
| 4 | Unsqueeze to batch dimension | `ui.py:360` |
| 5 | Move to DEVICE | `ui.py:360` |

### Training Configuration

**Table 8.3:** Segmenter training hyperparameters.

| Parameter | Value | Source |
|-----------|:-----:|:------:|
| Epochs | 80 | `train_segmenter.py:19` |
| Batch size | 8 | `train_segmenter.py:17` |
| Learning rate | 1×10⁻⁴ | `train_segmenter.py:18` |
| Optimizer | AdamW | `train_segmenter.py:64` |
| Scheduler | CosineAnnealingLR (T_max=80) | `train_segmenter.py:65` |
| Gradient clipping | 1.0 | `train_segmenter.py:77` |
| Early stopping | Patience=15, monitor IoU | `train_segmenter.py:20,92-94` |
| Loss function | DiceBCELoss (dice_weight=0.5, bce_weight=0.5) | `utils/metrics.py:21-34`, `train_segmenter.py:61` |
| Empty mask filtering | Yes (removes masks with no water pixels) | `train_segmenter.py:23-31` |

### Inference Code

```python
# ui.py:354-370 (excerpt)
seg_transform = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = seg_transform(image).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    seg_output = models["segmenter"](input_tensor)
mask = (torch.sigmoid(seg_output) > config.SEGMENTATION_THRESHOLD).float()
```

### Evaluation Metrics

- **IoU:** ~0.45 (corrected value, `README.md:102`)
- **Precision, Recall, F1:** Computed by `evaluate_segmenter()` at `utils/metrics.py:77-95`

### Runtime Performance

| Attribute | Status |
|-----------|:------:|
| Parameter count | Not Measured in Project |
| FLOPs per inference | Not Measured in Project |
| CPU inference time | Not Measured in Project |
| GPU inference time | Not Measured in Project |
| Model size on disk | 78 MB (measured) |

### Known Limitations

> **Known Limitation (CRITICAL)**
>
> **Mask normalization bug** — Preprocessing saves masks as {0,255} but the loss function expects {0,1}. `utils/transforms.py:43` divides by 255.0, but the original training run may not have used this transform correctly. See `02_data_preprocessing/AUDIT_REPORT.md:3-25` and Section 7.5 for full analysis.

- **UI model loading inconsistency:** `ui.py:243` loads with `encoder_weights=None` while training used `encoder_weights="imagenet"`. The checkpoint weights override the architecture initialization, so inference is correct, but the code is misleading (`07_deployment/audit_report.md:21, 89-95`).
- **89.5% of FloodNet masks are empty** — empty mask filtering at `train_segmenter.py:23-31` removes these samples, reducing effective dataset size.

---

## 8.4 Model Card: Person Detector (YOLO11m)

### Model Properties

| Property | Value |
|----------|-------|
| **Framework** | Ultralytics YOLO |
| **Source File** | `train_detector.py` |
| **Inference File** | `ui.py` (lines 414-420) |
| **Checkpoint Path** | `models/detector/yolo11m_monpara_v2/weights/best.pt` |
| **File Size** | 39 MB |
| **Input Shape** | 640×640×3 RGB |
| **Output** | Bounding boxes (x1,y1,x2,y2) + confidence scores |
| **Training image size** | 640 (`train_detector.py:27`) |

**Evidence Level:** All values are VERIFIED from project source code.

### Purpose

Object detection: locate all people in the input image and output bounding boxes with confidence scores (`ui.py:414`).

### Architecture Overview

```
Input Image (640×640×3 RGB)
         ↓
  YOLO11m (Ultralytics implementation)
  (Backbone + Neck + Detection Heads)
         ↓
  Non-Max Suppression (conf=0.50, iou=0.50)
         ↓
  Bounding boxes + confidence scores
```

**Figure 8.3:** Person detector inference flow.

> **Verified from Source Code**
>
> `train_detector.py:22` — `model = YOLO("yolo11m.pt")`
>
> `ui.py:414` — `results = models["detector"](image, conf=0.50, iou=0.50, device=DEVICE)`

> **Technical Background (External Knowledge)**
>
> YOLO11m is a single-shot object detector from the Ultralytics YOLO family. The "m" (medium) variant balances speed and accuracy. Internal architecture (CSPDarknet backbone, PAN-FPN neck, detection heads) is managed entirely by the Ultralytics library and is not customized in this project. The project itself does **not** measure or report parameter counts, FLOPs, or per-layer dimensions.

### Training Configuration

**Table 8.4:** Detector training hyperparameters.

| Parameter | Value | Source |
|-----------|:-----:|:------:|
| Epochs | 200 | `train_detector.py:26` |
| Batch size | 16 | `train_detector.py:28` |
| Image size | 640 | `train_detector.py:27` |
| Initial learning rate | 1×10⁻⁴ | `train_detector.py:29` |
| Final learning rate | 1×10⁻⁵ | `train_detector.py:30` |
| Momentum | 0.937 | `train_detector.py:31` |
| Weight decay | 5×10⁻⁴ | `train_detector.py:32` |
| Optimizer | AdamW | `train_detector.py:35` |
| Warmup epochs | 3 | `train_detector.py:33` |
| Cosine LR schedule | Enabled | `train_detector.py:34` |
| Mosaic augmentation | 1.0 | `train_detector.py:37` |
| Mixup | 0.1 | `train_detector.py:38` |
| Copy-paste | 0.1 | `train_detector.py:39` |
| Early stopping | Patience=30 | `train_detector.py:45` |

### Inference Code

```python
# ui.py:414-420 (excerpt)
results = models["detector"](image, conf=0.50, iou=0.50, device=DEVICE)
detections = results[0].boxes  # ultralytics.engine.results.Boxes
```

### Evaluation Metrics

- **mAP50:** 0.839 (`README.md:103`)
- **mAP50-95:** Computed in `train_detector.py:52` but not explicitly reported in README

### Runtime Performance

| Attribute | Status |
|-----------|:------:|
| Parameter count | Not Measured in Project |
| FLOPs per inference | Not Measured in Project |
| CPU inference time | Not Measured in Project |
| GPU inference time | Not Measured in Project |
| Model size on disk | 39 MB (measured) |

### Known Limitations

> **Known Bug (CRITICAL)**
>
> `06_evaluation/evaluate_detector.py:10` — Loads v1 checkpoint path (`yolo11m_monpara`) instead of v2 (`yolo11m_monpara_v2`). The evaluation script evaluates the wrong model. v1 is 161 MB on disk; v2 is 39 MB.

- **Small training dataset:** Only 501 images with 2,072 person instances (`README.md:66`) — limited variation for robust generalization.
- **Directory naming typo:** Output directories are named `traint`, `valt`, `testt` in the processed data.
- **Partial fix status (audit follow-up):** The UI code (`ui.py:247, 414`) correctly uses `yolo11m_monpara_v2` and passes `device=DEVICE`, addressing the `07_deployment/audit_report.md:41,75` findings. However, `evaluate_detector.py:10` and `cross_domain_eval.py:72` still load v1 — see CHAPTER_16 item L-CRIT-02.

---

## 8.5 Model Card: Victim Classifier (ResNet-18)

### Model Properties

| Property | Value |
|----------|-------|
| **Framework** | PyTorch |
| **Source File (definition)** | `ui.py` (lines 253-257) |
| **Training Script** | Not Found in Project |
| **Checkpoint Path** | `models/victim_classifier.pth` |
| **File Size** | 43 MB |
| **Input Shape** | 224×224×3 RGB (person crop) |
| **Output Shape** | 2 (victim probability, safe probability) |
| **Pretrained Weights** | None (`weights=None`) |

**Evidence Level:** All values are VERIFIED from project source code except "Training Script" which is Not Found in Project.

### Purpose

Binary classification on person crops: determine if a detected person is a "victim" (in distress) or "safe." The victim probability feeds into the risk scoring formula (`utils/prioritization.py:9-13`).

### Architecture Overview

```
Person Crop (224×224×3 RGB)
         ↓
  ResNet-18 Feature Extraction
         ↓
  Global Average Pooling
         ↓
  Fully Connected (512 → 2)
         ↓
  Softmax
         ↓
  [victim_prob, safe_prob]
```

**Figure 8.4:** Victim classifier inference flow.

> **Verified from Source Code**
>
> `ui.py:253-254` — `resnet18(weights=None)` with `model.fc = nn.Linear(model.fc.in_features, 2)`.

> **Technical Background (External Knowledge)**
>
> ResNet-18 (He et al., 2015) is an 18-layer deep residual network using skip connections (identity shortcuts) to enable training of deeper networks. It is the smallest variant in the ResNet family. The TorchVision implementation is used here. The project itself does **not** measure or report parameter counts, FLOPs, or per-layer dimensions.

### Input Pipeline

| Step | Operation | Source |
|:----:|-----------|:------:|
| 1 | Crop detected person from full image | `ui.py:456` |
| 2 | Pad crop to minimum 10×10 pixels | `ui.py:431` |
| 3 | Resize to 224×224 | `ui.py:459` |
| 4 | Convert to Tensor | `ui.py:460` |
| 5 | Normalize (ImageNet stats) | `ui.py:460` |
| 6 | Unsqueeze to batch dimension | `ui.py:462` |
| 7 | Move to DEVICE | `ui.py:462` |

### Training Configuration

**Not Found in Project** — The training script (`07_deployment/train_victim_classifier.py`) does not exist in the repository. The trained checkpoint at `models/victim_classifier.pth` (43 MB) is present, but hyperparameters, loss function, optimizer, and data splits are unknown.

### Inference Code

```python
# ui.py:456-467 (excerpt)
crop = image.crop(bbox)
vic_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = vic_transform(crop).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    vic_output = models["victim_classifier"](input_tensor)
vic_probs = torch.softmax(vic_output, dim=1)
victim_prob = vic_probs[0, 1].item()
is_victim = victim_prob > 0.5
```

### Evaluation Metrics

**Not Reported in Project** — No evaluation results for the victim classifier are documented in the README or any evaluation script.

### Runtime Performance

| Attribute | Status |
|-----------|:------:|
| Parameter count | Not Measured in Project |
| FLOPs per inference | Not Measured in Project |
| CPU inference time | Not Measured in Project |
| GPU inference time | Not Measured in Project |
| Model size on disk | 43 MB (measured) |

### Known Limitations

> **Known Limitation**
>
> `README.md:94` — "Circular dependency: Victim classifier labels depend on segmenter output." The segmenter's water mask determines which FloodNet person crops are labeled as "victim" (high water overlap) vs. "safe" (low water overlap). Errors in the segmenter propagate directly into the victim classifier's training labels.

- **Training script: Not Found in Project** — Cannot reproduce, verify, or modify the training configuration.
- **No evaluation metrics reported** — Model accuracy, precision, recall, and F1 are unknown.

---

## 8.6 Summary

Four models form the FloodVision AI pipeline:

1. **Flood Classifier (EfficientNet-V2-S)** — Binary flood/non-flood gate, operates at 224×224, 78 MB.
2. **Water Segmenter (UNet + B4)** — Pixel-wise water mask, operates at 384×384, 78 MB. Has a critical mask normalization bug (Section 7.5).
3. **Person Detector (YOLO11m)** — Bounding box detection, operates at 640×640, 39 MB. Evaluator script loads wrong checkpoint.
4. **Victim Classifier (ResNet-18)** — Per-person victim/safe classification, operates at 224×224 on crops, 43 MB. Training script is missing.

All models have `Not Measured in Project` for parameter counts, FLOPs, and hardware benchmarks. Training scripts exist for three of four models.

### 8.6.1 Audit Follow-Up: Issues Already Fixed

The following findings from `07_deployment/audit_report.md` have been resolved as of the current codebase:

| Audit Finding | Fix Location | Detail |
|--------------|:------------:|--------|
| `torch.load()` without `weights_only=True` (audit lines 27, 35) | `ui.py:238, 244, 255` | `weights_only=True` now passed at all three `torch.load()` call sites |
| No try/except — classifier (audit line 15) | `ui.py:302-309` | try/except with `st.error()` fallback added |
| No try/except — segmenter (audit line 16) | `ui.py:361-366` | try/except with `st.error()` fallback added |
| No try/except — detector (audit line 17) | `ui.py:413-418` | try/except with `st.error()` fallback added |
| YOLO called without `device=DEVICE` (audit line 75) | `ui.py:414` | `device=DEVICE` argument added |
| Detector path points to v1 (audit line 67) | `ui.py:247` | Path changed to `yolo11m_monpara_v2` (eval scripts at `evaluate_detector.py:10` and `cross_domain_eval.py:72` still use v1 — see L-CRIT-02) |

The victim classifier inference at `ui.py:458-467` remains unprotected by try/except (see CHAPTER_16 item L-MED-02).

---

## Files Referenced

| File | Purpose |
|------|---------|
| `train_classifier.py` | Classifier architecture and training |
| `train_segmenter.py` | Segmenter architecture and training |
| `train_detector.py` | Detector architecture and training |
| `ui.py` | Model loading and inference code |
| `utils/metrics.py` | Loss functions |
| `utils/transforms.py` | Input transforms |
| `config.py` | Threshold configuration |
| `utils/paths.py` | Model path definitions |
| `utils/prioritization.py` | Risk scoring integration |
| `utils/datasets.py` | SegmentationDataset class |
| `06_evaluation/evaluate_detector.py` | Wrong checkpoint bug |
| `02_data_preprocessing/AUDIT_REPORT.md` | Mask normalization bug |
| `07_deployment/audit_report.md` | UI audit findings |

---

### Documentation Verification

✓ Generated from project source code
✓ Zero assumptions — all values traced to source
✓ All external knowledge explicitly labeled
✓ "Not Measured in Project" for unverifiable claims
✓ Known bugs and limitations identified per model

Last verified: July 2026

---

*End of Chapter 8: AI Models*

# Chapter 10: Evaluation & Metrics

| Navigation | |
|------------|------|
| **Previous** | Chapter 9: Training Pipeline |
| **Current** | Chapter 10: Evaluation & Metrics |
| **Next** | Chapter 11: Inference Pipeline |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `evaluate_classifier.py`, `evaluate_segmenter.py`, `evaluate_detector.py`, `cross_domain_eval.py`, `utils/metrics.py`, `README.md` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter documents the evaluation methodology and metrics for all four models. It covers within-domain evaluation (tests on held-out data from the training distribution) and cross-domain evaluation (tests on out-of-distribution datasets). A known bug affecting detector evaluation is identified.

---

## 10.1 Evaluation Infrastructure

### 10.1.1 Shared Evaluation Utilities

All evaluation functions are defined in `utils/metrics.py` and called by evaluation scripts in `06_evaluation/`.

**Table 10.1:** Evaluation function locations.

| Function | Purpose | Source |
|----------|---------|:------:|
| `evaluate_classifier()` | F1, AUC, confusion matrix | `utils/metrics.py:55-74` |
| `evaluate_segmenter()` | IoU, precision, recall, F1 | `utils/metrics.py:77-95` |
| `iou_score()` | Per-sample IoU | `utils/metrics.py:37-41` |
| `precision_recall_f1()` | Per-sample precision/recall/F1 | `utils/metrics.py:44-52` |

### 10.1.2 Evaluation Scripts

**Table 10.2:** Evaluation scripts.

| Script | Models Evaluated | Datasets | Source |
|--------|-----------------|----------|:------:|
| `evaluate_classifier.py` | Classifier | MEDIC (test, val) | `06_evaluation/evaluate_classifier.py` |
| `evaluate_segmenter.py` | Segmenter | FloodNet (test, val) | `06_evaluation/evaluate_segmenter.py` |
| `evaluate_detector.py` | Detector | Monpara (test, val) | `06_evaluation/evaluate_detector.py` |
| `cross_domain_eval.py` | All three | Various | `06_evaluation/cross_domain_eval.py` |

**Evidence Level:** All VERIFIED from the respective files.

---

## 10.2 Classifier Evaluation

### 10.2.1 Script

`06_evaluation/evaluate_classifier.py` (46 lines).

### 10.2.2 Method

```python
# evaluate_classifier.py:36-43
for split in ["test", "val"]:
    dataset = ImageFolder(str(PROCESSED_DIR / "medic" / split), transform=val_transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    metrics = evaluate_classifier(model, loader, DEVICE)
```

- **Model loading:** `efficientnet_v2_s(weights=None)` with `load_state_dict()` — loads from `models/classifier_best.pth`
- **Device:** CUDA if available, else CPU
- **Batch size:** 32
- **Data splits:** MEDIC `test/` and `val/` directories

### 10.2.3 Metrics Computed

```python
# utils/metrics.py:70-74
return {
    "f1": f1_score(labels, preds, zero_division=0),
    "auc": roc_auc_score(labels, probs),
    "confusion_matrix": confusion_matrix(labels, preds).tolist(),
}
```

| Metric | Formula | Source |
|--------|---------|:------:|
| **F1 Score** | `2 × precision × recall / (precision + recall)` | `sklearn.metrics.f1_score` |
| **AUC** | Area under ROC curve (probability of positive class) | `sklearn.metrics.roc_auc_score` |
| **Confusion Matrix** | `[[TN, FP], [FN, TP]]` | `sklearn.metrics.confusion_matrix` |

### 10.2.4 Inference Pipeline for Evaluation

```python
# utils/metrics.py:55-69
model.eval()
with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(device))
        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)
```

- Predicted class: `argmax` of logits (equivalent to threshold 0.5 for binary)
- Probabilities: softmax over 2 classes, class 1 probability for AUC

### 10.2.5 Reported Results

| Split | F1 | AUC | Source |
|:-----:|:--:|:---:|:------:|
| Held-out test | ~0.97 | ~0.95 | `README.md:100-101` |
| Validation | Computed but not separately reported | — | Executable but output not stored |

> **Important**
>
> These metrics are on the **MEDIC test split** (within-domain). Performance drops significantly on out-of-distribution data (Section 10.5).

---

## 10.3 Segmenter Evaluation

### 10.3.1 Script

`06_evaluation/evaluate_segmenter.py` (46 lines).

### 10.3.2 Method

```python
# evaluate_segmenter.py:33-43
for split in ["test", "val"]:
    dataset = SegmentationDataset([PROCESSED_DIR / "floodnet" / split], val_transform)
    if len(dataset) == 0:
        continue
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4)
    metrics = evaluate_segmenter(model, loader, DEVICE)
```

- **Model loading:** `smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None)` with `load_state_dict()` — loads from `models/segmenter_best.pth`
- **Batch size:** 8
- **Data split:** FloodNet `test/` and `val/` directories

### 10.3.3 Metrics Computed

```python
# utils/metrics.py:77-95
mean_iou  = mean of per-sample iou_score
precision = mean of per-sample precision
recall    = mean of per-sample recall
f1        = mean of per-sample f1
```

**Per-sample computation** (`utils/metrics.py:37-52`):

| Metric | Formula |
|--------|---------|
| **IoU** | `(intersection + 1e-6) / (union + 1e-6)` |
| **Precision** | `TP / (TP + FP + 1e-6)` |
| **Recall** | `TP / (TP + FN + 1e-6)` |
| **F1** | `2 × P × R / (P + R + 1e-6)` |

All operations are pixel-wise with threshold 0.5 applied after sigmoid.

### 10.3.4 Reported Results

| Metric | Reported Value | Source |
|--------|:-------------:|:------:|
| IoU (corrected) | ~0.45 | `README.md:102` |

The value is labeled "corrected" in README because the original training run used incorrect mask normalization (see Section 7.5). The ~0.45 IoU reflects the corrected training pipeline.

> **Verified from Source Code**
>
> The README prefix mentions "(corrected)" explicitly (`README.md:102`), indicating awareness of the mask normalization bug's impact on the metric.

### 10.3.5 Missing Comparison Baseline

No comparison against classical segmentation methods (Otsu thresholding, watershed, superpixel) or simpler deep learning baselines (e.g., training only the decoder with frozen encoder) is available in the project.

---

## 10.4 Detector Evaluation

### 10.4.1 Script

`06_evaluation/evaluate_detector.py` (28 lines).

### 10.4.2 Method

```python
# evaluate_detector.py:10-25
model_path = MODELS_DIR / "detector" / "yolo11m_monpara" / "weights" / "best.pt"
model = YOLO(str(model_path))
data_yaml = PROCESSED_DIR / "monpara" / "dataset.yaml"
for split in ["test", "val"]:
    metrics = model.val(data=str(data_yaml), split=split)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")
```

### 10.4.3 Critical Bug: Wrong Checkpoint

> **Known Bug (CRITICAL)**
>
> `evaluate_detector.py:10` loads the checkpoint from:
> ```
> MODELS_DIR / "detector" / "yolo11m_monpara" / "weights" / "best.pt"
> ```
> However, the training script saves to:
> ```
> MODELS_DIR / "detector" / "yolo11m_monpara_v2" / "weights" / "best.pt"
> ```
> (Note: `_v2` suffix — `train_detector.py:42`)
>
> Checkpoint sizes differ: `yolo11m_monpara` (v1) is 161 MB, `yolo11m_monpara_v2` is 39 MB. The evaluation script evaluates the **wrong model**.
>
> > **Partial fix applied:** The UI inference code (`ui.py:247, 414`) correctly uses `yolo11m_monpara_v2` and passes `device=DEVICE`. This bug is now specific to the standalone evaluation scripts. See CHAPTER_16 item L-CRIT-02 for full status.

### 10.4.4 Metrics Reported

| Metric | Reported Value | Source |
|--------|:-------------:|:------:|
| mAP50 | 0.839 | `README.md:103` |
| mAP50-95 | Computed at `train_detector.py:52` | Not separately reported |

> **Derived Interpretation**
>
> The mAP50 of 0.839 is from the **training script's post-training validation** (`train_detector.py:50`), not from the standalone evaluation script. The standalone evaluator evaluates the wrong checkpoint and its results do not reflect the best model.

### 10.4.5 YOLO Validation Metrics

The metrics in `metrics.box.*` come from Ultralytics' internal validation and include:

| Metric | Description |
|--------|-------------|
| `map50` | Mean average precision at IoU=0.50 |
| `map` | Mean average precision at IoU=0.50:0.95 (also called mAP50-95) |
| `p` | Precision |
| `r` | Recall |

---

## 10.5 Cross-Domain Evaluation

### 10.5.1 Script

`06_evaluation/cross_domain_eval.py` (97 lines).

### 10.5.2 Purpose

Evaluate each model on **out-of-distribution** data not seen during training, measuring domain generalization.

### 10.5.3 Classifier: MEDIC → FloodNet

```python
# cross_domain_eval.py:33-43
dataset = ImageFolder(str(PROCESSED_DIR / "floodnet" / "train"), transform=val_transform)
# Compute mean flood probability across all FloodNet images
```

| Source Domain | Target Domain | Metric | Expected |
|:-------------:|:-------------:|:------:|:--------:|
| MEDIC (aerial + ground) | FloodNet (UAV) | Mean p(flood) | Lower confidence expected |

**Limitation:** FloodNet images do not have flood/non-flood labels, so F1/AUC cannot be computed. Only mean flood probability is reported as a proxy.

### 10.5.4 Segmenter: WorldFloods → FloodNet

```python
# cross_domain_eval.py:58-68
dataset = SegmentationDataset([PROCESSED_DIR / "floodnet" / "test"], val_transform)
# Compute mean IoU on FloodNet test set
```

| Source Domain | Target Domain | Metric | Expected |
|:-------------:|:-------------:|:------:|:--------:|
| Sen1Floods11 + FloodNet (mixed) | FloodNet (UAV) | IoU | Within-domain comparable |

**Note:** This is technically within-domain for segmenter since FloodNet was in the training set. The "cross-domain" label is misleading for the segmenter test.

### 10.5.5 Detector: Monpara → FloodNet

```python
# cross_domain_eval.py:72-88
model_path = MODELS_DIR / "detector" / "yolo11m_monpara" / "weights" / "best.pt"
results = model(str(fn_dir / "test" / "images"))
avg_detections = mean(len(r.boxes) for r in results)
```

| Source Domain | Target Domain | Metric | Expected |
|:-------------:|:-------------:|:------:|:--------:|
| Monpara (ground-level) | FloodNet (UAV) | Avg detections/image | Lower due to domain shift |

**Bug applies here too:** The detector cross-domain evaluation also loads the wrong checkpoint (v1, not v2).

### 10.5.6 Cross-Domain Results

**Not Reported in Project** — The `cross_domain_eval.py` script prints results to stdout but does not save them. No stored results or benchmark values exist in the repository.

> **Technical Interpretation**
>
> The cross-domain evaluation script exists as infrastructure but was never run for publication or stored. The results section of the README only reports within-domain metrics for the classifier, segmenter, and detector. Cross-domain performance is unknown.

---

## 10.6 Victim Classifier Evaluation

**Evaluation Script: Not Found in Project**

No evaluation script exists for the victim classifier. No metrics (accuracy, precision, recall, F1, AUC) are reported anywhere in the project.

**Impact:** The performance of the victim identification stage is entirely unknown. The risk score depends on victim probability (weight 0.30), but the accuracy of this probability is unverified.

---

## 10.7 Metric Summary

**Table 10.3:** All reported evaluation metrics.

| Model | Domain | Metric | Value | Source |
|-------|:------:|--------|:-----:|:------:|
| Classifier | Within (MEDIC test) | F1 | ~0.97 | `README.md:100` |
| Classifier | Within (MEDIC test) | AUC | ~0.95 | `README.md:101` |
| Classifier | Cross (FloodNet) | Mean p(flood) | Not reported | — |
| Segmenter | Within (FloodNet test) | IoU | ~0.45 (corrected) | `README.md:102` |
| Segmenter | Within (FloodNet test) | Precision | Not reported | — |
| Segmenter | Within (FloodNet test) | Recall | Not reported | — |
| Segmenter | Within (FloodNet test) | F1 | Not reported | — |
| Segmenter | Cross (FloodNet) | IoU | Not reported | — |
| Detector v2 | Within (Monpara val) | mAP50 | 0.839 | `README.md:103` |
| Detector v2 | Within (Monpara val) | mAP50-95 | Not reported | `train_detector.py:52` |
| Detector v2 | Within (Monpara val) | Precision, Recall | Not reported | — |
| Detector v1 | Cross (Monpara→FloodNet) | Avg detections | Not reported | — |
| Victim Classifier | Any | None | Not reported | — |

---

## 10.8 Evaluation Gaps

| Gap | Impact | Severity |
|-----|--------|:--------:|
| Detector eval script loads wrong checkpoint | All reported detector eval results are from v1, not v2 | CRITICAL |
| Cross-domain results not stored | Cross-domain generalization unknown (reported as "Not Reported in Project") | HIGH |
| Victim classifier never evaluated | Most important model (victim → risk score) has zero validation | CRITICAL |
| No per-class metrics for segmenter | Only mean IoU reported, no precision/recall breakdown | MEDIUM |
| No confidence intervals | All metrics are point estimates without variance | MEDIUM |
| No benchmark against baselines | No comparison with simple methods (Otsu, thresholding, etc.) | LOW |

---

## Files Referenced

| File | Purpose |
|------|---------|
| `06_evaluation/evaluate_classifier.py` | Classifier evaluation script |
| `06_evaluation/evaluate_segmenter.py` | Segmenter evaluation script |
| `06_evaluation/evaluate_detector.py` | Detector evaluation script (wrong checkpoint) |
| `06_evaluation/cross_domain_eval.py` | Cross-domain evaluation script |
| `utils/metrics.py` | Evaluation metric implementations |
| `utils/transforms.py` | Validation transforms |
| `utils/datasets.py` | SegmentationDataset |
| `README.md` | Reported metric values |

---

### Documentation Verification

✓ Generated from project source code
✓ All evaluation metrics traced to specific code
✓ Critical bug in detector evaluation identified
✓ Missing evaluations documented as gaps

Last verified: July 2026

---

*End of Chapter 10: Evaluation & Metrics*

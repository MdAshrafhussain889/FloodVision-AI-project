# Chapter 22: Appendices

| Navigation | |
|------------|------|
| **Previous** | Chapter 21: Developer Guide |
| **Current** | Chapter 22: Appendices |
| **Next** | (none — final chapter) |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | All project files |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

## Appendix A: Glossary

| Term | Definition |
|------|------------|
| **AUC** | Area Under the ROC Curve — measures classifier's ability to distinguish classes across thresholds |
| **Backbone** | Feature extraction network (e.g., EfficientNet-B4 encoder in UNet) |
| **BCE** | Binary Cross-Entropy — per-pixel classification loss for segmentation |
| **Bounding Box** | Rectangle (x1,y1,x2,y2) around a detected person |
| **CIoU** | Complete IoU — YOLO's bounding box regression loss considering overlap, distance, and aspect ratio |
| **Checkpoint** | Saved model weights file (`.pth` or `.pt`) |
| **Cosine Annealing** | Learning rate schedule that decays following a cosine curve |
| **Dice Loss** | Region-based loss measuring overlap between prediction and ground truth |
| **DFL** | Distribution Focal Loss — YOLO's loss for bounding box distribution |
| **F1 Score** | Harmonic mean of precision and recall: `2 × P × R / (P + R)` |
| **FLOPs** | Floating Point Operations — measure of computational complexity |
| **FocalLoss** | Loss that down-weights well-classified examples, focusing on hard examples |
| **FPN** | Feature Pyramid Network — multi-scale feature extraction |
| **IoU** | Intersection over Union — overlap metric: `intersection / union` |
| **mAP** | mean Average Precision — standard object detection metric |
| **mAP50** | mAP at IoU threshold 0.50 |
| **mAP50-95** | mAP averaged over IoU thresholds 0.50 to 0.95 (step 0.05) |
| **MBConv** | Mobile Inverted Bottleneck Convolution — building block of EfficientNet |
| **NMS** | Non-Maximum Suppression — post-processing to remove duplicate detections |
| **PAN-FPN** | Path Aggregation Network — YOLO's feature pyramid for multi-scale detection |
| **SAR** | Synthetic Aperture Radar — satellite imaging through clouds |
| **Sigmoid** | Activation function mapping logits to [0,1] probability |
| **SMP** | Segmentation Models PyTorch — library for segmentation architectures |
| **Softmax** | Activation function converting logits to probability distribution |
| **UNet** | Symmetric encoder-decoder architecture with skip connections for segmentation |
| **YOLO** | You Only Look Once — single-shot object detector family |
| **Ultralytics** | Library providing YOLO implementation and training utilities |

---

## Appendix B: File Inventory

| File | Lines | Purpose |
|------|:-----:|---------|
| `01_data_collection/download_all.py` | — | Dataset download orchestration |
| `02_data_preprocessing/preprocess_medic.py` | — | MEDIC preprocessing |
| `02_data_preprocessing/preprocess_floodnet.py` | — | FloodNet preprocessing |
| `02_data_preprocessing/preprocess_worldfloods.py` | — | WorldFloods preprocessing |
| `02_data_preprocessing/preprocess_sen1floods11.py` | — | Sen1Floods11 preprocessing |
| `02_data_preprocessing/preprocess_aifloodsense.py` | — | AIFloodSense preprocessing |
| `02_data_preprocessing/build_unified_dataset.py` | — | Unified dataset builder |
| `02_data_preprocessing/AUDIT_REPORT.md` | — | Mask normalization audit |
| `05_training/train_classifier.py` | 73 | Classifier training |
| `05_training/train_segmenter.py` | 103 | Segmenter training |
| `05_training/train_detector.py` | 55 | Detector training |
| `06_evaluation/evaluate_classifier.py` | 46 | Classifier evaluation |
| `06_evaluation/evaluate_segmenter.py` | 46 | Segmenter evaluation |
| `06_evaluation/evaluate_detector.py` | 28 | Detector evaluation (bugged) |
| `06_evaluation/cross_domain_eval.py` | 97 | Cross-domain evaluation |
| `07_deployment/ui.py` | 631 | Streamlit application |
| `07_deployment/ui_helpers.py` | 186 | Charts and HTML report |
| `07_deployment/config.py` | 9 | Threshold configuration |
| `07_deployment/audit_report.md` | — | UI audit findings |
| `utils/paths.py` | 21 | Directory path definitions |
| `utils/transforms.py` | 68 | Data augmentation and transforms |
| `utils/metrics.py` | 95 | Loss functions and evaluation |
| `utils/datasets.py` | 28 | SegmentationDataset class |
| `utils/prioritization.py` | 80 | Risk scoring engine |
| `run_pipeline.py` | 70 | Pipeline orchestrator |
| `requirements.txt` | 9 | Python dependencies |
| `README.md` | 111 | Project overview |

---

## Appendix C: Configuration Reference

All thresholds are defined in `07_deployment/config.py:5-9`:

| Parameter | Value | Default | Used In |
|-----------|:-----:|:-------:|---------|
| `CLASSIFICATION_THRESHOLD` | 0.50 | 0.50 | `ui.py:315` |
| `SEGMENTATION_THRESHOLD` | 0.10 | 0.10 | `ui.py:363` |
| `DETECTION_CONFIDENCE` | 0.50 | 0.50 | `ui.py:414` |
| `DETECTION_IOU` | 0.50 | 0.50 | `ui.py:414` |
| `VICTIM_WATER_OVERLAP` | 0.10 | 0.10 | (unused in current code) |

---

## Appendix D: Dataset Summary

| Dataset | Type | Images | Labels | Used For |
|---------|------|:------:|--------|----------|
| **MEDIC** | Flood/non-flood | 70,714 | Binary class | Classifier training |
| **FloodNet** | UAV flood | 2,343 | Segmentation + detection | Segmenter + Victim training |
| **Sen1Floods11** | Satellite SAR | 446¹ | Segmentation | Segmenter training |
| **Monpara** | Ground flood | 501 | Bounding boxes (2,072 persons) | Detector training |
| **AIFloodSense** | Ground flood | 470 | 4-class segmentation | Verification only |
| **WorldFloods** | Satellite | ~1,800 | Segmentation | Not downloaded |

¹ Incomplete download: 446 of 4,461 published chips available. See §6.4 Known Issues.

---

## Appendix E: Bug Reference

| ID | Bug | File:Line | Severity |
|:--:|-----|:---------:|:--------:|
| B01 | Mask normalization mismatch | `utils/transforms.py:43` vs preprocessing | CRITICAL |
| B02 | Detector evaluator wrong checkpoint path | `evaluate_detector.py:10` | CRITICAL |
| B03 | Victim classifier training script missing | `07_deployment/train_victim_classifier.py` | CRITICAL |
| B04 | Victim label circular dependency | `README.md:94` | CRITICAL |
| B05 | Segmenter UI load inconsistency | `ui.py:243` | MEDIUM |
| B06 | Missing try/except for victim classifier | `ui.py:456-467` | MEDIUM |
| B07 | No random seed in training | All training scripts | MEDIUM |

---

## Appendix F: References

### Frameworks & Libraries

- PyTorch: https://pytorch.org
- TorchVision: https://github.com/pytorch/vision
- Segmentation Models PyTorch: https://github.com/qubvel/segmentation_models.pytorch
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics
- Streamlit: https://streamlit.io

### Architectures

- EfficientNetV2: Tan, M., & Le, Q. V. (2021). EfficientNetV2: Smaller Models and Faster Training. ICML.
- UNet: Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.
- ResNet: He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
- YOLO: Ultralytics (2024). YOLO11. https://docs.ultralytics.com

### Loss Functions

- Focal Loss: Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. ICCV.
- AdamW: Loshchilov, I., & Hutter, F. (2017). Decoupled Weight Decay Regularization. ICLR.

### Datasets

- MEDIC: https://github.com/brdev421/MEDIC
- FloodNet: https://github.com/BinaLab/FloodNet-Supervised_v1.0
- Sen1Floods11: https://github.com/cloudtostreet/Sen1Floods11
- Monpara: https://universe.roboflow.com/monpara/monpara

---

## Files Referenced

All project files — this chapter is a comprehensive reference.

---

### Documentation Verification

✓ Generated from project source code
✓ Glossary verified against codebase terminology
✓ File inventory verified against filesystem

Last verified: July 2026

---

*End of Chapter 22: Appendices*

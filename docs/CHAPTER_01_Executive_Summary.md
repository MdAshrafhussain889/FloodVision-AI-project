# Chapter 1: Executive Summary

| Navigation | |
|------------|------|
| **Previous** | — |
| **Current** | Chapter 1: Executive Summary |
| **Next** | Chapter 2: Introduction |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | All project files |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

FloodVision AI is a multi-model computer vision system for detecting flood victims and prioritizing rescue operations. It processes a single RGB image through four sequential deep learning models:

1. **Flood Classifier** (EfficientNet-V2-S) — Determines if the image contains flood water.
2. **Water Segmenter** (UNet + EfficientNet-B4) — Generates a pixel-wise water mask.
3. **Person Detector** (YOLO11m) — Detects people and outputs bounding boxes.
4. **Victim Classifier** (ResNet-18) — Classifies each person as victim or safe.

A weighted risk score (0–100) combines five factors to produce a rescue priority ranking.

The system achieves F1 ≈ 0.97 (flood classification), IoU ≈ 0.45 (water segmentation), and mAP50 = 0.839 (person detection). The victim classifier has no reported metrics. Two critical bugs (mask normalization, wrong checkpoint in detector evaluator) require attention.

The project is a **research prototype — not for operational use**. All outputs require human verification.

---

*End of Chapter 1: Executive Summary*

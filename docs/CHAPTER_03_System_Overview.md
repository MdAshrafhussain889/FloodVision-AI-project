# Chapter 3: System Overview

| Navigation | |
|------------|------|
| **Previous** | Chapter 2: Introduction |
| **Current** | Chapter 3: System Overview |
| **Next** | Chapter 4: Project Structure |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `ui.py`, all Python files |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

## 3.1 High-Level Architecture

The system processes images through a sequential pipeline with conditional branching:

```mermaid
flowchart TD
    A[Input Image] --> B[Flood Classifier<br/>EfficientNet-V2-S]
    B --> C{Flood detected?}
    C -->|No| D[Stop]
    C -->|Yes| E[Water Segmenter<br/>UNet + EfficientNet-B4]
    E --> F[Person Detector<br/>YOLO11m]
    F --> G[For each detection:]
    G --> H[Victim Classifier<br/>ResNet-18]
    H --> I[Risk Scoring<br/>Weighted formula]
    I --> J[Priority Ranking]
```

**Figure 3.1:** High-level system architecture.

## 3.2 Data Flow

| Stage | Input | Output | Model | Threshold |
|:-----:|-------|--------|-------|:---------:|
| 1 | Image (RGB) | flood_prob | EfficientNet-V2-S | 0.50 |
| 2 | Image (RGB) | Binary mask | UNet + B4 | 0.10 |
| 3 | Image (RGB) | Bounding boxes | YOLO11m | 0.50/0.50 |
| 4 | Person crop | victim_prob | ResNet-18 | 0.50 |
| 5 | 5 factors | Risk score | Formula | — |

## 3.3 Key Design Decisions

- **Sequential pipeline** enables per-stage specialization and independent training
- **Pipeline gating** (classifier) saves compute on non-flood images
- **Risk score** combines five weighted factors (Section 14.2)

---

*End of Chapter 3: System Overview*

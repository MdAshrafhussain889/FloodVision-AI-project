# Chapter 20: User Manual

| Navigation | |
|------------|------|
| **Previous** | Chapter 19: Installation Guide |
| **Current** | Chapter 20: User Manual |
| **Next** | Chapter 21: Developer Guide |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `07_deployment/ui.py`, `07_deployment/ui_helpers.py`, `07_deployment/config.py` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter provides instructions for using the FloodVision AI web application.

---

## 20.1 Starting the Application

```bash
streamlit run 07_deployment/ui.py
```

The application opens in your default web browser at `http://localhost:8501`.

---

## 20.2 Interface Overview

```
 ┌─────────────────────────────────────────────────────┐
 │  FloodVision AI ─ AI-Powered Flood Victim Detection  │
 │  v3.0.0   CUDA   4/4 Models                          │
 ├─────────────┬───────────────────────────────────────┤
 │             │                                        │
 │  SIDEBAR    │     Pipeline Visualization             │
 │             │     [Upload]→[Classify]→[Segment]→... │
 │  Input      │                                        │
 │  Source     │     Results Display Area               │
 │  (Upload /  │     1. Flood Classification            │
 │   Webcam /  │     2. Water Segmentation              │
 │   Sample)   │     3. Person Detection                │
 │             │     4. Rescue Prioritization           │
 │  Model Info │     5. Summary                         │
 │  System     │                                        │
 │  Stats      │                                        │
 └─────────────┴───────────────────────────────────────┘
```

---

## 20.3 Input Selection

### Upload Image

1. In the sidebar, select **Upload Image**
2. Click **Browse files** and select a JPG/JPEG/PNG image
3. The pipeline runs automatically

### Webcam

1. In the sidebar, select **Webcam**
2. Click **Take Photo** to capture an image
3. The pipeline runs automatically

### Sample Dataset

1. In the sidebar, select **Sample Dataset**
2. Choose an image from the FloodNet test set dropdown
3. The pipeline runs automatically

---

## 20.4 Reading the Results

### Classification Stage

| Element | Meaning |
|---------|---------|
| **Alert box** | Red = flood detected, Green = non-flood |
| **Flood Probability** | Model's confidence that the image contains flood water |
| **Confidence** | max(flood_prob, non_flood_prob) |
| **Uncertainty (Entropy)** | Prediction uncertainty (higher = less confident) |
| **Inference Time** | Time taken for classification |

**If non-flood:** The pipeline stops. Segmentation, detection, and prioritization are skipped.

### Segmentation Stage

| Element | Meaning |
|---------|---------|
| **Overlay Image** | Original image with semi-transparent red water mask |
| **Water Coverage** | Percentage of image covered by water |
| **Bar Chart** | Water vs. Land pixel distribution |

### Detection Stage

| Element | Meaning |
|---------|---------|
| **Annotated Image** | Bounding boxes: Red = victim, Yellow = person |
| **People Detected** | Total number of detected persons |
| **Stranded Victims** | Persons classified as victims |
| **Safe Persons** | Persons classified as safe |
| **Avg Confidence** | Average detection confidence |
| **Histogram** | Distribution of confidence scores |

### Rescue Prioritization Stage

| Element | Meaning |
|---------|---------|
| **Priority Table** | Ranked persons by risk score (most urgent first) |
| **Risk Score** | 0-100 composite of 5 factors |
| **Priority** | CRITICAL (≥80), HIGH (≥60), MEDIUM (≥40), LOW (<40) |
| **Factor Breakdown** | Shows contribution of each factor for top 3 victims |
| **CSV Download** | Export rescue data |

### Summary Stage

| Element | Meaning |
|---------|---------|
| **Timing Metrics** | Per-stage and total inference time |
| **System Stats** | CPU, memory, GPU utilization |
| **HTML Report** | Downloadable self-contained rescue report |
| **CSV Data** | Downloadable rescue prioritization data |

---

## 20.5 Understanding Priority Colors

| Priority | Color | Meaning |
|----------|:-----:|---------|
| CRITICAL | `#7c0000` (dark red) | Immediate rescue required |
| HIGH | `#dc2626` (red) | Urgent rescue |
| MEDIUM | `#f59e0b` (amber) | Monitor |
| LOW | `#16a34a` (green) | Not in immediate danger |

---

## 20.6 Export Features

| Export | Format | Content |
|--------|--------|---------|
| **HTML Report** | `.html` | Input image, all metrics, priority table, timing |
| **CSV Rescue Data** | `.csv` | Ranked detections with all risk factors |

---

## 20.7 System Information

The sidebar displays:

| Information | Source |
|-------------|:------:|
| **Version** | `MODEL_VERSION = "v3.0.0"` |
| **Device** | CUDA or CPU |
| **Models loaded** | X/4 models |
| **CPU usage** | Current CPU percentage |
| **Memory** | Current memory percentage |
| **GPU** | GPU model name (if available) |

---

## Files Referenced

| File | Purpose |
|------|---------|
| `07_deployment/ui.py` | User interface implementation |
| `07_deployment/ui_helpers.py` | Chart and report generation |
| `07_deployment/config.py` | Threshold configuration |

---

### Documentation Verification

✓ Generated from project source code
✓ Every UI feature documented with behavior reference

Last verified: July 2026

---

*End of Chapter 20: User Manual*

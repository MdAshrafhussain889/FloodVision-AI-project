# Chapter 14: Risk Scoring & Prioritization

| Navigation | |
|------------|------|
| **Previous** | Chapter 13: User Interface |
| **Current** | Chapter 14: Risk Scoring & Prioritization |
| **Next** | Chapter 15: Results & Discussion |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `utils/prioritization.py`, `ui.py`, `config.py` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter documents the rescue risk scoring engine. The risk score is a weighted composite of five factors derived from the four model outputs. Priority levels classify each detected person by urgency.

---

## 14.1 The Five Risk Factors

```python
# utils/prioritization.py:21-27
@dataclass
class VictimFactors:
    victim_probability: float    # 0-1, from victim classifier
    water_overlap: float         # 0-1, ratio of water pixels in bbox
    detector_confidence: float   # 0-1, from YOLO
    flood_probability: float     # 0-1, from flood classifier
    person_size: float           # 0-1, normalized bbox area relative to image
```

**Table 14.1:** Risk factor descriptions.

| Factor | Symbol | Range | Source | Description |
|--------|:------:|:-----:|--------|-------------|
| Victim Probability | \(V\) | [0,1] | ResNet-18 victim classifier | Probability that the detected person is a victim (in distress) |
| Water Overlap | \(W\) | [0,1] | Segmentation mask + bbox overlap | Fraction of the person's bounding box covered by water pixels |
| Detector Confidence | \(D\) | [0,1] | YOLO11m confidence score | How confident the detector is that this is a person |
| Flood Probability | \(F\) | [0,1] | EfficientNet-V2-S classifier | Flood probability for the entire image |
| Person Size | \(S\) | [0,1] | Bbox area / image area | Relative size of the detected person in the image |

**Evidence Level:** All VERIFIED from `utils/prioritization.py:9-27` and `ui.py:476-486`.

---

## 14.2 Risk Score Formula

### 14.2.1 Weighted Sum

```python
# utils/prioritization.py:30-38
def compute_risk_score(factors: VictimFactors) -> float:
    score = (
        VICTIM_PROB_WEIGHT     * factors.victim_probability
        + WATER_OVERLAP_WEIGHT * factors.water_overlap
        + DETECTOR_CONFIDENCE_WEIGHT * factors.detector_confidence
        + FLOOD_PROB_WEIGHT    * factors.flood_probability
        + PERSON_SIZE_WEIGHT   * factors.person_size
    )
    return round(score * 100, 1)
```

\[
\text{RiskScore} = 100 \times (0.30V + 0.25W + 0.20D + 0.15F + 0.10S)
\]

**Table 14.2:** Weight assignments.

| Factor | Weight | Rationale |
|--------|:------:|-----------|
| Victim Probability | 0.30 | Not Found in Project — no documented rationale |
| Water Overlap | 0.25 | Not Found in Project — no documented rationale |
| Detector Confidence | 0.20 | Not Found in Project — no documented rationale |
| Flood Probability | 0.15 | Not Found in Project — no documented rationale |
| Person Size | 0.10 | Not Found in Project — no documented rationale |

**Evidence Level (weights):** VERIFIED — values at `prioritization.py:9-13`.
**Evidence Level (rationale):** Not Found in Project — no justification exists in the repository.

### 14.2.2 Score Range

- **Minimum:** 0 (all factors = 0)
- **Maximum:** 100 (all factors = 1)
- **Output:** Rounded to 1 decimal place

---

## 14.3 Priority Levels

```python
# utils/prioritization.py:41-48
def priority_level(score: float) -> str:
    if score >= CRITICAL_THRESHOLD:   # 80
        return "CRITICAL"
    elif score >= HIGH_THRESHOLD:     # 60
        return "HIGH"
    elif score >= MEDIUM_THRESHOLD:   # 40
        return "MEDIUM"
    return "LOW"
```

**Table 14.3:** Priority level thresholds.

| Priority | Threshold | Color | Meaning |
|----------|:---------:|:-----:|---------|
| **CRITICAL** | ≥ 80 | `#7c0000` (dark red) | Immediate rescue required |
| **HIGH** | ≥ 60 | `#dc2626` (red) | Urgent rescue |
| **MEDIUM** | ≥ 40 | `#f59e0b` (amber) | Monitor and rescue soon |
| **LOW** | < 40 | `#16a34a` (green) | Not in immediate danger |

**Evidence Level:** VERIFIED from `prioritization.py:15-18` and `prioritization.py:51-57`.

---

## 14.4 Person Size Computation

```python
# utils/prioritization.py:60-64
def compute_person_size(bbox, image_width: int, image_height: int) -> float:
    x1, y1, x2, y2 = bbox
    bbox_area = (x2 - x1) * (y2 - y1)
    image_area = image_width * image_height
    return min(bbox_area / image_area, 1.0) if image_area > 0 else 0.0
```

- Computes the fraction of the image occupied by the person's bounding box
- Clamped to max 1.0 (in case of overflow)
- Larger persons get higher scores (closer to camera → potentially more visible distress)

---

## 14.5 Risk Score Computation Flow

```mermaid
flowchart TD
    A[YOLO Detection] --> B[Bounding Box]
    B --> C[compute_person_size]
    B --> D[Water Overlap: map bbox<br/>to mask coordinates]
    D --> E[water_ratio]
    C --> F[person_size]
    G[Victim Classifier] --> H[victim_probability]
    I[Flood Classifier] --> J[flood_probability]
    B --> K[detector_confidence]
    
    H --> L[Weight: 0.30]
    E --> M[Weight: 0.25]
    K --> N[Weight: 0.20]
    J --> O[Weight: 0.15]
    F --> P[Weight: 0.10]
    
    L --> Q[compute_risk_score]
    M --> Q
    N --> Q
    O --> Q
    P --> Q
    Q --> R[Score 0-100]
    R --> S{Score >= 80?}
    R --> T{Score >= 60?}
    R --> U{Score >= 40?}
    S -->|Yes| V[CRITICAL]
    T -->|Yes| W[HIGH]
    U -->|Yes| X[MEDIUM]
    R -->|else| Y[LOW]
```

**Figure 14.1:** Risk score computation and priority assignment.

---

## 14.6 Water Overlap Computation

The water overlap factor is computed at `ui.py:448-454` during the detection stage:

```python
mx1 = max(0, min(int(x1 * mask_w / img_w), mask_w - 1))
mx2 = max(0, min(int(x2 * mask_w / img_w), mask_w - 1))
my1 = max(0, min(int(y1 * mask_h / img_h), mask_h - 1))
my2 = max(0, min(int(y2 * mask_h / img_h), mask_h - 1))
bbox_region = mask_np[my1:my2 + 1, mx1:mx2 + 1]
water_ratio = float(bbox_region.sum()) / max(bbox_region.size, 1)
```

- Maps bounding box coordinates from original image dimensions (img_w, img_h) to 384×384 mask dimensions (mask_w, mask_h)
- Extracts the mask region within the mapped bounding box
- Computes `water_ratio = water_pixels / total_pixels_in_bbox`
- If `mask_np` is None (e.g., segmentation failed), `water_ratio` defaults to 0.0 (`ui.py:448`)

---

## 14.7 Score Breakdown Display

For the top 3 highest-risk detections, the UI shows the factor contribution:

```html
Victim Probability: XX.X%  (×0.30)
Water Overlap:      XX.X%  (×0.25)
Detection Confidence: XX.X%  (×0.20)
Flood Probability:  XX.X%  (×0.15)
Person Size:        XX.X%  (×0.10)
Risk Score: XX/100 — LEVEL
```

**Evidence Level:** VERIFIED from `ui.py:577-586`.

---

## 14.8 Rescue Row Data Structure

```python
# utils/prioritization.py:67-80
def build_rescue_row(factors: VictimFactors, victim_id: int) -> dict:
    return {
        "ID": victim_id,
        "Risk Score": score,
        "Priority": level,
        "Color": priority_color(level),
        "Victim Probability": f"{factors.victim_probability:.1%}",
        "Water Overlap": f"{factors.water_overlap:.1%}",
        "Detector Confidence": f"{factors.detector_confidence:.1%}",
        "Flood Probability": f"{factors.flood_probability:.1%}",
        "Person Size": f"{factors.person_size:.1%}",
    }
```

This is used for CSV export and dataframe display in the UI.

---

## 14.9 Design Analysis

### 14.9.1 Interpretation of Weights

> **Derived Interpretation**
>
> The weight distribution prioritizes victim probability (0.30) and water overlap (0.25) — direct indicators of distress — over detector confidence (0.20) and flood probability (0.15). Person size contributes least (0.10). This hierarchy is consistent with a rescue system where victim status is the most important signal and person size is a proxy for distance/proximity.

### 14.9.2 Missing Features

| Feature | Status | Impact |
|---------|:------:|--------|
| **Weight sensitivity analysis** | Not Found in Project | No study of how weight changes affect ranking |
| **Ablation study** | Not Found in Project | No evaluation of removing any factor |
| **Calibration** | Not Found in Project | No evidence that the score maps to actual risk |
| **Temporal factors** | Not Found in Project | No time-since-detection or hazard progression |
| **Spatial clustering** | Not Found in Project | Nearby victims not grouped |

---

## 14.10 Integration Points

| Component | Where Used | Source |
|-----------|-----------|:------:|
| `VictimFactors` | Created per detection at | `ui.py:477-483` |
| `compute_risk_score()` | Called for each detection | `ui.py:484` |
| `priority_level()` | Called for each detection | `ui.py:485` |
| `priority_color()` | HTML report generation | `ui_helpers.py:109` |
| `compute_person_size()` | Called for each detection | `ui.py:476` |
| `build_rescue_row()` | CSV export and dataframe | `ui.py:545`, `ui.py:621` |

---

## Files Referenced

| File | Purpose |
|------|---------|
| `utils/prioritization.py` | Risk scoring engine (weights, formula, priority levels) |
| `07_deployment/ui.py` | Integration of risk scoring in inference pipeline |
| `07_deployment/ui_helpers.py` | Risk score display in HTML report |
| `07_deployment/config.py` | Water overlap threshold for victim labeling |

---

### Documentation Verification

✓ Generated from project source code
✓ Formula, weights, and priority levels fully documented
✓ Weight rationale explicitly noted as undocumented
✓ Integration points traced across the codebase

Last verified: July 2026

---

*End of Chapter 14: Risk Scoring & Prioritization*

# Chapter 13: User Interface

| Navigation | |
|------------|------|
| **Previous** | Chapter 12: Deployment Architecture |
| **Current** | Chapter 13: User Interface |
| **Next** | Chapter 14: Risk Scoring & Prioritization |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `ui.py`, `ui_helpers.py`, `config.py` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter describes the user interface of FloodVision AI. The UI is implemented as a single-page Streamlit application that provides image input, pipeline visualization, results display, and report export.

---

## 13.1 UI Framework

**Streamlit** (≥1.28) is the sole UI framework. The application is a single-page layout defined entirely in `ui.py`.

**Evidence Level:** VERIFIED — `import streamlit as st` at `ui.py:5`.

---

## 13.2 Page Configuration

```python
# ui.py:33
st.set_page_config(page_title="FloodVision AI - Victim Detection System", layout="wide", page_icon=None)
```

| Attribute | Value |
|-----------|-------|
| Page title | "FloodVision AI - Victim Detection System" |
| Layout | Wide |
| Page icon | None |

---

## 13.3 Screen Layout

The UI has two main zones:

```
┌─────────────────────────────────────────────────┐
│ Header (title, version, device, model count)    │
├──────────────┬──────────────────────────────────┤
│              │  Pipeline Visualization           │
│  Sidebar     │  (Progress bar: 6 stages)        │
│              │                                   │
│  Input       │  1. Classification Block          │
│  Source      │     Alert + Bar Chart + Metrics   │
│  Selection   │                                   │
│              │  2. Segmentation Block            │
│  Model Info  │     Overlay Image + Water %       │
│              │                                   │
│  System      │  3. Detection Block               │
│  Stats       │     Annotated Image + Histogram   │
│              │                                   │
│              │  4. Rescue Prioritization Block   │
│              │     Priority Table + CSV Export   │
│              │     Factor Breakdown              │
│              │                                   │
│              │  5. Summary Block                 │
│              │     Timing Metrics + Downloads    │
└──────────────┴──────────────────────────────────┘
```

**Figure 13.1:** UI screen layout.

**Evidence Level:** VERIFIED from code structure at `ui.py:195-631`.

---

## 13.4 Header

```python
# ui.py:181-193
st.markdown(f"""
<div class="main-header">
    <div class="title-group">
        <h1>FloodVision AI</h1>
        <p>AI-Powered Flood Victim Detection & Rescue Prioritization System</p>
    </div>
    <div class="header-meta">
        <span>v{MODEL_VERSION}</span>
        <span>{DEVICE.upper()}</span>
        <span>{n_models}/4 Models</span>
    </div>
</div>
""", unsafe_allow_html=True)
```

| Element | Content | Source |
|---------|---------|:------:|
| Title | "FloodVision AI" | `ui.py:184` |
| Subtitle | "AI-Powered Flood Victim Detection & Rescue Prioritization System" | `ui.py:186` |
| Version | `MODEL_VERSION = "v3.0.0"` | `ui.py:31` |
| Device | CUDA / CPU | `ui.py:189` |
| Model Status | N/4 Models loaded | `ui.py:179,190` |

---

## 13.5 Sidebar

### 13.5.1 Input Source Selection

```python
# ui.py:197
source = st.radio("Source", ["Upload Image", "Webcam", "Sample Dataset"], label_visibility="collapsed")
```

Three input modes:

| Mode | Code | Source |
|------|------|:------:|
| **Upload Image** | `st.file_uploader(...)` | `ui.py:200` |
| **Webcam** | `st.camera_input(...)` | `ui.py:204` |
| **Sample Dataset** | `st.selectbox` from FloodNet test images | `ui.py:208-213` |

### 13.5.2 Model Info Section

```python
# ui.py:221
vic_status = "ResNet-18" if (MODELS_DIR / "victim_classifier.pth").exists() else "Heuristic"
```

Displays model architecture names and victim classifier status (falls back to "Heuristic" if checkpoint is missing).

### 13.5.3 System Stats

```python
# ui.py:151-157
def system_stats():
    cpu = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    gpu_str = ""
    if torch.cuda.is_available():
        gpu_str = f"GPU {torch.cuda.get_device_name(0)[:20]}"
    return cpu, mem.percent, gpu_str
```

Real-time CPU, memory, and GPU information displayed at `ui.py:224-227`.

---

## 13.6 Pipeline Progress Visualization

```python
# ui.py:133-148
def render_progress(active_stage):
    stages = ["Upload", "Classify", "Segment", "Detect", "Victims", "Report"]
```

A 6-stage progress indicator rendered as HTML:

```
[Upload] → [Classify] → [Segment] → [Detect] → [Victims] → [Report]
```

Stages are colored: green (done), dark blue (active), gray (pending).

---

## 13.7 Stage 1: Classification Display

```python
# ui.py:318-331
c1, c2 = st.columns([1, 1])
with c1:
    # Alert box: red for flood, green for non-flood
    # with uncertainty badge
with c2:
    # Bar chart: Flood vs Non-Flood confidence
```

| Component | Type | Content |
|-----------|------|---------|
| Alert box | Custom HTML | "FLOOD DETECTED" (red) or "NON-FLOOD" (green) |
| Uncertainty badge | Custom HTML | "High/Medium Uncertainty" based on max probability |
| Bar chart | Plotly | Flood vs Non-Flood confidence percentages |
| Metrics (4 columns) | Streamlit | Flood Probability, Confidence, Entropy, Inference Time |

---

## 13.8 Stage 2: Segmentation Display

```python
# ui.py:382-393
c1, c2 = st.columns(2)
with c1:
    # Combined image (original + red overlay)
with c2:
    # Water coverage percentage
    # Progress bar
    # Water pixels / Total pixels
```

| Component | Type | Content |
|-----------|------|---------|
| Overlay image | PIL composite | Original image with semi-transparent red water mask |
| Water coverage | Streamlit metric | Percentage of water pixels |
| Progress bar | Streamlit | Visual water coverage |
| Bar chart | Plotly | Water vs Land coverage |

---

## 13.9 Stage 3: Detection Display

```python
# ui.py:504-527
if victim_img:
    st.image(victim_img, caption="Detection Results (Red: Victim / Yellow: Person)")
```

| Component | Type | Content |
|-----------|------|---------|
| Annotated image | Streamlit | Bounding boxes with labels and colors |
| Metrics (4 columns) | Streamlit | People Detected, Stranded Victims, Safe Persons, Avg Confidence |
| Warning | Streamlit | If any detection has confidence < 0.5 |
| Histogram | Plotly | Detection confidence distribution |
| Bar chart | Plotly | Victims vs Safe breakdown |

**Bounding box annotation:**

```python
# ui.py:469-474
color = "#dc2626" if is_victim else "#eab308"     # Red or Yellow
draw.rectangle(bbox, outline=color, width=3)
label = f"{'VICTIM' if is_victim else 'PERSON'} {conf:.2f} [{victim_prob:.2f}]"
draw.text((bbox[0], bbox[1] - 14), label, fill=color)
```

- Red outline + "VICTIM": person classified as victim
- Yellow outline + "PERSON": person classified as safe

---

## 13.10 Stage 4: Rescue Prioritization Display

```python
# ui.py:540-588
sorted_data = sorted(all_detections_data, key=lambda d: d["risk_score"], reverse=True)
```

| Component | Type | Content |
|-----------|------|---------|
| Priority table | Streamlit dataframe | Ranked persons with risk factors and priority level |
| CSV download | Streamlit button | Export rescue data |
| Factor breakdown | Custom HTML | Top 3 victims with per-factor contribution |

**Priority color coding:**

| Priority Level | Color |
|---------------|:-----:|
| CRITICAL | `#7c0000` |
| HIGH | `#dc2626` |
| MEDIUM | `#d97706` |
| LOW | `#16a34a` |

**Factor breakdown display:**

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

## 13.11 Stage 5: Summary Display

```python
# ui.py:596-600
total_time = sum(times.values())
perf_cols = st.columns(len(times) + 1)
for i, (stage, t) in enumerate(times.items()):
    perf_cols[i].metric(f"{stage.title()}", f"{t*1000:.0f} ms")
```

| Component | Type | Content |
|-----------|------|---------|
| Timing metrics | Streamlit | Per-stage and total inference time (ms) |
| System stats | Custom HTML | CPU%, Memory%, GPU, total inferences |
| HTML report | Streamlit download | Full HTML rescue report |
| CSV data | Streamlit download | Rescue prioritization data |

---

## 13.12 HTML Report

Generated by `ui_helpers.py:90-186` (`generate_html_report()`):

```html
<!DOCTYPE html>
<html lang="en">
  <head> ... </head>
  <body>
    <div class="report">
      <h1>FloodVision AI</h1>
      <div class="subtitle">Rescue Report — {timestamp}</div>
      <div class="status">{FLOOD DETECTED / NON-FLOOD}</div>
      <img src="data:image/png;base64,...">

      <div class="metrics">
        Flood Probability, Water Coverage,
        People Detected, Stranded Victims
      </div>

      <h2>Victim Priority</h2>
      <table> ... </table>

      <h2>Performance</h2>
      <table> ... </table>
    </div>
  </body>
</html>
```

The report is a self-contained HTML file with embedded base64 image and inline CSS.

---

## 13.13 UI Styling

Custom CSS is injected via `ui.py:40-129`. Key styling decisions:

| Style | CSS Source |
|-------|:----------:|
| Font | 'Inter' from Google Fonts | `ui.py:43` |
| Background | White (`#ffffff`) | `ui.py:45` |
| Header | Dark blue (`#1b2a4a`) with white text | `ui.py:47-58` |
| Sections | White cards with 1px border, 8px radius | `ui.py:61-67` |
| Progress steps | Green (done), dark blue (active), gray (pending) | `ui.py:86-88` |
| Alert box | Red (flood) or green (non-flood) | `ui.py:91-93` |
| Sidebar | White background with right border | `ui.py:115-116` |
| Responsive | Media query at 768px breakpoint | `ui.py:125-128` |

**Evidence Level:** VERIFIED from `ui.py:40-129`.

---

## 13.14 UI-Files Relationship

| UI Component | Implementation File |
|-------------|:------------------:|
| All main UI elements and pipeline flow | `ui.py` |
| Plotly charts (bar, histogram, pie) | `ui_helpers.py` |
| HTML report generation | `ui_helpers.py` |
| Configuration (thresholds) | `config.py` |
| Risk scoring logic | `utils/prioritization.py` |
| Image transforms | `utils/transforms.py` |
| Model checkpoint paths | `utils/paths.py` |

---

## Files Referenced

| File | Purpose |
|------|---------|
| `07_deployment/ui.py` | Main UI implementation |
| `07_deployment/ui_helpers.py` | Chart and report generation |
| `07_deployment/config.py` | Threshold configuration displayed in UI |
| `utils/prioritization.py` | Risk scoring integrated into UI display |

---

### Documentation Verification

✓ Generated from project source code
✓ Every UI component traced to specific code lines
✓ Layout, styling, and data flow documented
✓ All input modes and output formats described

Last verified: July 2026

---

*End of Chapter 13: User Interface*

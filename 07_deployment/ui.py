from pathlib import Path
import sys
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "07_deployment"))

import streamlit as st
import torch
from PIL import Image
import numpy as np
import pandas as pd
import time
import psutil
import io
import base64

from utils.paths import MODELS_DIR, PROCESSED_DIR
from ui_helpers import bar_chart, histogram_chart, generate_html_report
from utils.prioritization import VictimFactors, build_rescue_row
from pipeline import run_pipeline, load_all_models, DEVICE

MODEL_VERSION = "v3.0.0"

st.set_page_config(page_title="FloodVision AI - Victim Detection System", layout="wide", page_icon=None)

if "inference_count" not in st.session_state:
    st.session_state.inference_count = 0

def load_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        * { font-family: 'Inter', -apple-system, sans-serif; }
        .stApp { background: #ffffff; }

        .main-header {
            background: #1b2a4a;
            padding: 1.25rem 2rem;
            margin: -4rem -4rem 1.25rem -4rem;
            color: white;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .main-header .title-group h1 { font-size: 1.4rem; font-weight: 700; margin: 0; letter-spacing: -0.3px; }
        .main-header .title-group p { font-size: 0.75rem; color: rgba(255,255,255,0.65); margin: 0.15rem 0 0 0; font-weight: 300; }
        .main-header .header-meta { display: flex; gap: 0.75rem; font-size: 0.65rem; color: rgba(255,255,255,0.55); }
        .main-header .header-meta span { background: rgba(255,255,255,0.1); padding: 0.2rem 0.5rem; border-radius: 4px; }

        .section {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
            background: white;
        }
        .section-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: #1b2a4a;
            margin-bottom: 0.75rem;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid #f0f0f0;
        }

        .progress-compact {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.75rem;
            font-size: 0.65rem;
            color: #6b7280;
        }
        .progress-compact .step { padding: 0.15rem 0.5rem; border-radius: 4px; font-weight: 500; white-space: nowrap; }
        .progress-compact .step.done { background: #dcfce7; color: #16a34a; }
        .progress-compact .step.active { background: #1b2a4a; color: white; }
        .progress-compact .step.pending { background: #f3f4f6; color: #9ca3af; }
        .progress-compact .arrow { color: #d1d5db; font-size: 0.7rem; }

        .alert-box { padding: 0.6rem 1rem; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
        .alert-box.flood { background: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }
        .alert-box.nonflood { background: #f0fdf4; color: #16a34a; border: 1px solid #bbf7d0; }

        .uncertainty-badge {
            display: inline-block;
            padding: 0.15rem 0.5rem;
            border-radius: 4px;
            font-size: 0.65rem;
            font-weight: 600;
            margin-left: 0.5rem;
        }
        .uncertainty-badge.high { background: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }
        .uncertainty-badge.medium { background: #fffbeb; color: #d97706; border: 1px solid #fde68a; }
        .uncertainty-badge.low { background: #f0fdf4; color: #16a34a; border: 1px solid #bbf7d0; }

        div[data-testid="stMetricValue"] { font-size: 1.3rem !important; font-weight: 700 !important; }
        div[data-testid="stMetricLabel"] { font-size: 0.65rem !important; font-weight: 500 !important; color: #6b7280 !important; }

        .stProgress > div > div > div > div { background: #1b2a4a; }
        .stButton > button { border-radius: 6px; font-weight: 600; padding: 0.3rem 1.25rem; font-size: 0.8rem; }

        .footer { text-align: center; padding: 1rem 0 0.25rem 0; color: #9ca3af; font-size: 0.65rem; border-top: 1px solid #e5e7eb; margin-top: 1.5rem; }

        section[data-testid="stSidebar"] { background: white; border-right: 1px solid #e5e7eb; }
        section[data-testid="stSidebar"] .stMarkdown h3 { font-size: 0.75rem; font-weight: 600; color: #1b2a4a; }
        hr { margin: 0.75rem 0; border-color: #e5e7eb; }
        .stDataFrame { font-size: 0.75rem; }
        .sidebar-info { font-size: 0.65rem; color: #6b7280; line-height: 1.5; }
        .sidebar-info strong { color: #1b2a4a; }

        .sys-row { display: flex; gap: 1rem; flex-wrap: wrap; font-size: 0.65rem; color: #6b7280; }
        .sys-row .item { display: flex; align-items: center; gap: 0.25rem; }

        @media (max-width: 768px) {
            .main-header { padding: 1rem; margin: -2rem -1rem 1rem -1rem; flex-direction: column; align-items: flex-start; gap: 0.4rem; }
            .main-header .title-group h1 { font-size: 1.15rem; }
        }
    </style>
    """, unsafe_allow_html=True)


def render_progress(active_stage):
    stages = ["Upload", "Classify", "Segment", "Detect", "Victims", "Report"]
    stage_map = {"upload": 0, "classify": 1, "segment": 2, "detect": 3, "victims": 4, "report": 5}
    active_idx = stage_map.get(active_stage, -1)
    parts = []
    for i, label in enumerate(stages):
        if i < active_idx:
            cls = "done"
        elif i == active_idx:
            cls = "active"
        else:
            cls = "pending"
        parts.append(f'<span class="step {cls}">{label}</span>')
        if i < len(stages) - 1:
            parts.append(f'<span class="arrow">→</span>')
    st.markdown(f'<div class="progress-compact">{"".join(parts)}</div>', unsafe_allow_html=True)


def system_stats():
    cpu = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    gpu_str = ""
    if torch.cuda.is_available():
        gpu_str = f"GPU {torch.cuda.get_device_name(0)[:20]}"
    return cpu, mem.percent, gpu_str


def uncertainty_label(prob, threshold=0.15):
    if prob < threshold:
        return '<span class="uncertainty-badge high">High Uncertainty</span>'
    elif prob < threshold * 2:
        return '<span class="uncertainty-badge medium">Medium Uncertainty</span>'
    return ""


def csv_download_link(df, filename, label):
    csv = df.to_csv(index=False)
    return st.download_button(label=label, data=csv, file_name=filename, mime="text/csv")


load_css()

cls_exists = (MODELS_DIR / "classifier_best.pth").exists()
seg_exists = (MODELS_DIR / "segmenter_best.pth").exists()
det_exists = (MODELS_DIR / "detector" / "yolo11m_monpara_v2" / "weights" / "best.pt").exists()
vic_exists = (MODELS_DIR / "victim_classifier.pth").exists()
n_models = sum([cls_exists, seg_exists, det_exists, vic_exists])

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

with st.sidebar:
    st.markdown("### Input")
    source = st.radio("Source", ["Upload Image", "Webcam", "Sample Dataset"], label_visibility="collapsed")
    image = None
    if source == "Upload Image":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
    elif source == "Webcam":
        cam = st.camera_input("Capture from webcam", label_visibility="collapsed")
        if cam:
            image = Image.open(cam).convert("RGB")
    else:
        sample_dir = PROCESSED_DIR / "floodnet" / "test" / "images"
        if sample_dir.exists():
            samples = sorted(sample_dir.glob("*"))
            if samples:
                selected = st.selectbox("Select sample", [s.name for s in samples], label_visibility="collapsed")
                image = Image.open(sample_dir / selected).convert("RGB")

    st.markdown("---")
    st.markdown("### Pipeline")
    st.markdown("<div class='sidebar-info'>1. Flood Classification<br>2. Water Segmentation<br>3. Person Detection<br>4. Rescue Prioritization<br>5. Summary Report</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Model Info")
    vic_status = "ResNet-18" if (MODELS_DIR / "victim_classifier.pth").exists() else "Fallback (equal probability)"
    st.markdown(f"<div class='sidebar-info'><strong>Version:</strong> {MODEL_VERSION}<br><strong>Classifier:</strong> EfficientNet-V2-S<br><strong>Segmenter:</strong> UNet (b4)<br><strong>Detector:</strong> YOLO11m<br><strong>Victim Classifier:</strong> {vic_status}</div>", unsafe_allow_html=True)

    cpu, mem, gpu = system_stats()
    st.markdown("---")
    st.markdown("### System")
    st.markdown(f"<div class='sidebar-info'><strong>CPU:</strong> {cpu}%<br><strong>Memory:</strong> {mem}%<br><strong>{gpu}</strong></div>", unsafe_allow_html=True)

# Load models
@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    return load_all_models()

with st.spinner("Loading AI models..."):
    models = load_models()

if image is None:
    st.markdown("""
    <div class="section" style="text-align:center;padding:2.5rem;">
        <h3 style="color:#6b7280;margin-bottom:0.25rem;font-weight:500;font-size:1rem;">No Image Selected</h3>
        <p style="color:#9ca3af;font-size:0.8rem;">Upload an image or choose from the sample dataset using the sidebar.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>Input Image</div>", unsafe_allow_html=True)
st.image(image, caption="Input Image", width='stretch')
st.markdown("</div>", unsafe_allow_html=True)

times = {}
st.session_state.inference_count += 1

# ── RUN SHARED PIPELINE ──────────────────────────────────────────────────

try:
    result = run_pipeline(
        image,
        classifier=models["classifier"],
        segmenter=models["segmenter"],
        detector=models["detector"],
        victim_classifier=models["victim_classifier"],
    )
except Exception as e:
    st.error(f"Pipeline inference failed: {e}")
    st.stop()

if "error" in result:
    model_name = result["error"].split()[0].title()
    st.error(f"{model_name} model not loaded.")
    st.stop()

classification = result["classification"]
flood_prob = classification["flood_probability"]
is_flood = classification["is_flood"]
times = result["times"]

# ── 1. CLASSIFICATION ─────────────────────────────────────────────────────

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>1. Flood Classification</div>", unsafe_allow_html=True)
render_progress("classify")

c1, c2 = st.columns([1, 1])
with c1:
    if is_flood:
        st.markdown(f'<div class="alert-box flood">FLOOD DETECTED — Probability: {flood_prob:.1%}{uncertainty_label(classification["confidence"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-box nonflood">NON-FLOOD — Probability: {flood_prob:.1%}{uncertainty_label(classification["confidence"])}</div>', unsafe_allow_html=True)
with c2:
    fig = bar_chart(["Flood", "Non-Flood"], [flood_prob * 100, (1 - flood_prob) * 100], "Classification Confidence")
    st.plotly_chart(fig, key="cls_bar")

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Flood Probability", f"{flood_prob:.1%}")
col_b.metric("Confidence", f"{classification['confidence']:.1%}")
col_c.metric("Uncertainty (Entropy)", f"{classification['entropy']:.3f}")
col_d.metric("Inference Time", f"{times['classification']:.0f} ms")

st.markdown("</div>", unsafe_allow_html=True)

if not is_flood:
    st.info("Image classified as non-flood. Skipping segmentation and detection stages.")
    st.stop()

# ── 2. SEGMENTATION ───────────────────────────────────────────────────────

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>2. Water Segmentation</div>", unsafe_allow_html=True)
render_progress("segment")

seg = result["segmentation"]
water_pct = seg["water_coverage_pct"]
water_pixels = seg["water_pixels"]
total_pixels = seg["total_pixels"]
overlay = Image.open(io.BytesIO(base64.b64decode(seg["overlay_image_b64"])))

c1, c2 = st.columns(2)
with c1:
    st.image(overlay, caption="Water Segmentation Overlay", width='stretch')
with c2:
    st.metric("Water Coverage", f"{water_pct:.1f}%")
    st.progress(float(min(water_pct / 100, 1.0)), text="Water Coverage")
    col_x, col_y = st.columns(2)
    col_x.metric("Water Pixels", f"{int(water_pixels):,}")
    col_y.metric("Total Pixels", f"{int(total_pixels):,}")

fig = bar_chart(["Water", "Land"], [water_pct, 100 - water_pct], "Water vs Land Coverage")
st.plotly_chart(fig, key="water_bar")

st.markdown("</div>", unsafe_allow_html=True)

# ── 3. DETECTION ──────────────────────────────────────────────────────────

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>3. Person Detection</div>", unsafe_allow_html=True)
render_progress("detect")

det = result["detection"]
n_detections = det["total_detections"]
n_victims = det["victims"]
n_safe = det["safe"]
confidences = det["confidences"]
persons = det["persons"]
victim_img = Image.open(io.BytesIO(base64.b64decode(det["annotated_image_b64"])))
render_progress("victims")

all_detections_data = []
for p in persons:
    factors = VictimFactors(
        victim_probability=p["victim_probability"],
        water_overlap=p["water_overlap"],
        detector_confidence=p["detector_confidence"],
        flood_probability=flood_prob,
        person_size=p["person_size"],
    )
    all_detections_data.append({
        "bbox": p["bbox"],
        "factors": factors,
        "risk_score": p["risk_score"],
        "priority": p["priority"],
        "is_victim": p["is_victim"],
        "victim_probability": p["victim_probability"],
        "water_ratio": p["water_overlap"],
        "detector_confidence": p["detector_confidence"],
        "person_size": p["person_size"],
    })
victims_data = [d for d in all_detections_data if d["is_victim"]]

st.image(victim_img, caption="Detection Results (Red: Victim / Yellow: Person)", width='stretch')

mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("People Detected", n_detections)
mc2.metric("Stranded Victims", n_victims, delta=n_victims, delta_color="inverse")
mc3.metric("Safe Persons", n_safe)
mc4.metric("Avg Confidence", f"{np.mean(confidences):.2f}" if confidences else "N/A")

if confidences:
    low_conf = sum(1 for c in confidences if c < 0.5)
    if low_conf > 0:
        st.warning(f"{low_conf} detection(s) have low confidence (< 0.5). Predictions may be unreliable.")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        fig = histogram_chart(confidences, "Detection Confidence Distribution", nbins=8)
        st.plotly_chart(fig, key="conf_hist")
    with col_h2:
        categories = ["Victims", "Safe"]
        values = [n_victims, n_safe]
        colors = ["#dc2626", "#16a34a"]
        fig = bar_chart(categories, values, "Detection Breakdown", color=colors)
        st.plotly_chart(fig, key="det_breakdown")
else:
    st.info("No detections in this image.")

st.markdown("</div>", unsafe_allow_html=True)

# ── 4. RESCUE PRIORITIZATION ──────────────────────────────────────────────

if all_detections_data:
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>4. Rescue Prioritization</div>", unsafe_allow_html=True)

    # Sort by risk score descending (most urgent first)
    sorted_data = sorted(all_detections_data, key=lambda d: d["risk_score"], reverse=True)

    rows = []
    for i, d in enumerate(sorted_data):
        f = d["factors"]
        rows.append(build_rescue_row(f, i + 1))
    df = pd.DataFrame(rows)

    def color_priority(val):
        if val == "CRITICAL":
            return "color: #7c0000; font-weight: 700;"
        elif val == "HIGH":
            return "color: #dc2626; font-weight: 700;"
        elif val == "MEDIUM":
            return "color: #d97706; font-weight: 600;"
        return "color: #16a34a; font-weight: 600;"

    styled = df.style.map(color_priority, subset=["Priority"])
    col_t, col_b = st.columns([3, 1])
    with col_t:
        st.dataframe(styled, hide_index=True)
    with col_b:
        csv_download_link(df, f"rescue_priorities_{time.strftime('%Y%m%d_%H%M%S')}.csv", "Download CSV")

    # Explainability section — show factor breakdown for highest-priority victims
    st.markdown("<div style='margin-top:1rem;'><span class='section-title'>Factor Breakdown</span></div>", unsafe_allow_html=True)
    top_n = min(3, len(sorted_data))
    for i in range(top_n):
        d = sorted_data[i]
        f = d["factors"]
        score = d["risk_score"]
        level = d["priority"]
        cols = st.columns([1, 3])
        with cols[0]:
            st.markdown(f"<div style='font-weight:600;font-size:0.9rem;'>Victim #{i+1}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:0.7rem;color:#6b7280;'>{level}</div>", unsafe_allow_html=True)
        with cols[1]:
            st.markdown(f"""
            <div style='font-size:0.75rem;line-height:1.7;'>
                Victim Probability: {f.victim_probability:.1%}  (×{0.30})<br>
                Water Overlap:      {f.water_overlap:.1%}  (×{0.25})<br>
                Detection Confidence: {f.detector_confidence:.1%}  (×{0.20})<br>
                Flood Probability:  {f.flood_probability:.1%}  (×{0.15})<br>
                Person Size:        {f.person_size:.1%}  (×{0.10})<br>
                <strong>Risk Score: {score}/100 — {level}</strong>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ── 5. SUMMARY ────────────────────────────────────────────────────────────

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>5. Summary</div>", unsafe_allow_html=True)
render_progress("report")

total_time = result["total_time_ms"]
perf_cols = st.columns(len(times) + 1)
for i, (stage, t) in enumerate(times.items()):
    perf_cols[i].metric(f"{stage.title()}", f"{t:.0f} ms")
perf_cols[-1].metric("Total", f"{total_time:.0f} ms")

cpu_now, mem_now, gpu_str = system_stats()
st.markdown(f'<div class="sys-row"><span class="item">CPU: {cpu_now}%</span><span class="item">Memory: {mem_now}%</span><span class="item">{gpu_str}</span><span class="item">Inferences: {st.session_state.inference_count}</span></div>', unsafe_allow_html=True)

html_report = generate_html_report(
    image, flood_prob, is_flood, water_pct, n_detections, n_victims,
    victims_data, times, all_detections_data=all_detections_data if all_detections_data else None,
)

r1, r2 = st.columns([1, 1])
with r1:
    st.download_button(
        label="Download Report (HTML)",
        data=html_report,
        file_name=f"floodvision_report_{time.strftime('%Y%m%d_%H%M%S')}.html",
        mime="text/html",
        type="primary",
    )
with r2:
    if all_detections_data:
        df_all = pd.DataFrame([build_rescue_row(d["factors"], i + 1) for i, d in enumerate(all_detections_data)])
        csv_download_link(df_all, f"rescue_data_{time.strftime('%Y%m%d_%H%M%S')}.csv", "Download CSV")

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    FloodVision AI v3.0.0 &mdash; Built with PyTorch / YOLO / UNet / EfficientNet / Streamlit<br>
    Research Prototype &mdash; Not for operational use
</div>
""", unsafe_allow_html=True)

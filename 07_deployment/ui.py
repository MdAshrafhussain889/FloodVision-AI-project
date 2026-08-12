from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, resnet18
from torchvision import transforms as T
import segmentation_models_pytorch as smp
from PIL import Image, ImageDraw
import numpy as np
import pandas as pd
import time
import psutil
import io

from annotation import draw_detection_label
from utils.paths import MODELS_DIR, PROCESSED_DIR
from ui_helpers import img_to_base64, bar_chart, histogram_chart, generate_html_report
from config import (
    CLASSIFICATION_THRESHOLD,
    SEGMENTATION_THRESHOLD,
    DETECTION_CONFIDENCE,
    DETECTION_IOU,
)
from utils.prioritization import (
    VictimFactors, compute_risk_score, priority_level, priority_color,
    compute_person_size, build_rescue_row,
)

MODEL_VERSION = "v3.0.0"

st.set_page_config(page_title="FloodVision AI - Victim Detection System", layout="wide", page_icon=None)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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
    models = {"classifier": None, "segmenter": None, "detector": None, "victim_classifier": None}
    cls_path = MODELS_DIR / "classifier_best.pth"
    if cls_path.exists():
        model = efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
        model.load_state_dict(torch.load(cls_path, map_location=DEVICE, weights_only=True))
        model = model.to(DEVICE).eval()
        models["classifier"] = model
    seg_path = MODELS_DIR / "segmenter_best.pth"
    if seg_path.exists():
        model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
        model.load_state_dict(torch.load(seg_path, map_location=DEVICE, weights_only=True))
        model = model.to(DEVICE).eval()
        models["segmenter"] = model
    det_path = MODELS_DIR / "detector" / "yolo11m_monpara_v2" / "weights" / "best.pt"
    if det_path.exists():
        from ultralytics import YOLO
        models["detector"] = YOLO(str(det_path))
    vic_path = MODELS_DIR / "victim_classifier.pth"
    if vic_path.exists():
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(vic_path, map_location=DEVICE, weights_only=True))
        model = model.to(DEVICE).eval()
        models["victim_classifier"] = model
    return models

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

# ── 1. CLASSIFICATION ─────────────────────────────────────────────────────

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>1. Flood Classification</div>", unsafe_allow_html=True)
render_progress("classify")

is_flood = False
flood_prob = 0.0

if models["classifier"] is None:
    st.error("Classifier model not loaded.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()
else:
    t0 = time.time()
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        try:
            output = models["classifier"](input_tensor)
            probs = torch.softmax(output, dim=1)[0]
            flood_prob = probs[0].item()
            non_flood_prob = probs[1].item()
            entropy = -sum(p * torch.log(p + 1e-8) for p in probs).item()
            max_prob = max(flood_prob, non_flood_prob)
        except Exception as e:
            st.error(f"Classifier inference failed: {e}")
            flood_prob = 0.0
            max_prob = 0.0
            entropy = 0.0
    times["classification"] = time.time() - t0
    is_flood = flood_prob >= CLASSIFICATION_THRESHOLD

    c1, c2 = st.columns([1, 1])
    with c1:
        if is_flood:
            st.markdown(f'<div class="alert-box flood">FLOOD DETECTED — Probability: {flood_prob:.1%}{uncertainty_label(max_prob)}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-box nonflood">NON-FLOOD — Probability: {flood_prob:.1%}{uncertainty_label(max_prob)}</div>', unsafe_allow_html=True)
    with c2:
        fig = bar_chart(["Flood", "Non-Flood"], [flood_prob * 100, (1 - flood_prob) * 100], "Classification Confidence")
        st.plotly_chart(fig, key="cls_bar")

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Flood Probability", f"{flood_prob:.1%}")
    col_b.metric("Confidence", f"{max_prob:.1%}")
    col_c.metric("Uncertainty (Entropy)", f"{entropy:.3f}")
    col_d.metric("Inference Time", f"{times['classification']*1000:.0f} ms")

st.markdown("</div>", unsafe_allow_html=True)

if not is_flood:
    st.info("Image classified as non-flood. Skipping segmentation and detection stages.")
    st.stop()

# ── 2. SEGMENTATION ───────────────────────────────────────────────────────

st.markdown("<div class='section'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>2. Water Segmentation</div>", unsafe_allow_html=True)
render_progress("segment")

mask_np = None
water_pct = 0.0

if models["segmenter"] is None:
    st.error("Segmenter model not loaded.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()
else:
    t0 = time.time()
    seg_transform = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = seg_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        try:
            seg_output = models["segmenter"](input_tensor)
            mask = (torch.sigmoid(seg_output) > SEGMENTATION_THRESHOLD).float()
        except Exception as e:
            st.error(f"Segmenter inference failed: {e}")
            mask = torch.zeros((1, 1, 384, 384), device=DEVICE)
    mask_np = mask[0, 0].cpu().numpy()
    water_pixels = mask_np.sum()
    total_pixels = mask_np.size
    water_pct = water_pixels / total_pixels * 100
    times["segmentation"] = time.time() - t0

    mask_resized = (mask_np * 255).astype(np.uint8)
    mask_img = Image.fromarray(mask_resized).resize(image.size, Image.NEAREST)
    overlay = image.copy().convert("RGBA")
    water_color = Image.new("RGBA", image.size, (37, 99, 235, 140))
    combined = Image.composite(water_color, overlay, mask_img)

    sigmoid_map = torch.sigmoid(seg_output)[0, 0].cpu().numpy()
    sig_max = float(sigmoid_map.max())

    c1, c2 = st.columns(2)
    with c1:
        st.image(combined, caption="Water Segmentation Overlay", width='stretch')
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

victim_img = None
n_detections = 0
victims_data = []

if models["detector"] is None:
    st.error("Detector model not loaded.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()
else:
    t0 = time.time()
    try:
        results = models["detector"](image, conf=DETECTION_CONFIDENCE, iou=DETECTION_IOU, device=DEVICE)
        detections = results[0].boxes
    except Exception as e:
        st.error(f"Detector inference failed: {e}")
        detections = None
    times["detection"] = time.time() - t0
    n_detections = len(detections) if detections is not None else 0

    victim_img = image.copy()
    draw = ImageDraw.Draw(victim_img)
    confidences = []

    # Cache the victim classifier transform
    if "vic_transform" not in st.session_state:
        st.session_state.vic_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    vic_transform = st.session_state.vic_transform

    all_detections_data = []

    if detections is not None and n_detections > 0:
        img_w, img_h = image.size
        mask_h, mask_w = (mask_np.shape[0], mask_np.shape[1]) if mask_np is not None else (0, 0)

        for box in detections:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            bbox = [int(x1), int(y1), int(x2), int(y2)]
            confidences.append(conf)

            water_ratio = 0.0
            if mask_h > 0 and mask_w > 0:
                mx1 = max(0, min(int(x1 * mask_w / img_w), mask_w - 1))
                mx2 = max(0, min(int(x2 * mask_w / img_w), mask_w - 1))
                my1 = max(0, min(int(y1 * mask_h / img_h), mask_h - 1))
                my2 = max(0, min(int(y2 * mask_h / img_h), mask_h - 1))
                bbox_region = mask_np[my1:my2 + 1, mx1:mx2 + 1]
                water_ratio = float(bbox_region.sum()) / max(bbox_region.size, 1)

            victim_prob = 0.0
            is_victim = False
            if models["victim_classifier"] is not None:
                try:
                    crop = image.crop((max(0, bbox[0]), max(0, bbox[1]),
                                       min(img_w, bbox[2]), min(img_h, bbox[3])))
                    if crop.size[0] > 10 and crop.size[1] > 10:
                        input_tensor = vic_transform(crop).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            vic_output = models["victim_classifier"](input_tensor)
                            vic_probs = torch.softmax(vic_output, dim=1)
                            victim_prob = vic_probs[0, 1].item()
                            is_victim = victim_prob > 0.5
                except Exception as e:
                    st.warning("Victim classifier unavailable")
                    victim_prob = 0.5
                    is_victim = False

            label = f"{'VICTIM' if is_victim else 'PERSON'} \u00b7 {round(conf * 100)}%"
            draw_detection_label(draw, bbox, label, is_victim, img_w, img_h)

            person_size = compute_person_size(bbox, img_w, img_h)
            factors = VictimFactors(
                victim_probability=victim_prob,
                water_overlap=water_ratio,
                detector_confidence=float(conf),
                flood_probability=flood_prob,
                person_size=person_size,
            )
            risk_score = compute_risk_score(factors)
            level = priority_level(risk_score)

            all_detections_data.append({
                "bbox": bbox,
                "factors": factors,
                "risk_score": risk_score,
                "priority": level,
                "is_victim": is_victim,
                "victim_probability": victim_prob,
                "water_ratio": water_ratio,
                "detector_confidence": float(conf),
                "person_size": person_size,
            })

    n_victims = sum(1 for d in all_detections_data if d["is_victim"])
    n_safe = n_detections - n_victims
    victims_data = [d for d in all_detections_data if d["is_victim"]]
    render_progress("victims")

    if victim_img:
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

total_time = sum(times.values())
perf_cols = st.columns(len(times) + 1)
for i, (stage, t) in enumerate(times.items()):
    perf_cols[i].metric(f"{stage.title()}", f"{t*1000:.0f} ms")
perf_cols[-1].metric("Total", f"{total_time*1000:.0f} ms")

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

"""FloodVision AI — shared single-image inference pipeline.

Single source of truth for the image -> classification/segmentation/detection/
prioritization path. Used by both the image and video API routes, and by the
Streamlit UI, so behavior (and any future fixes) cannot silently diverge.
"""
import io
import base64
import time

from pathlib import Path
import sys
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "07_deployment"))

import cv2
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, resnet18
from torchvision import transforms as T
import segmentation_models_pytorch as smp
from PIL import Image, ImageDraw, ImageOps
import numpy as np

from config import (
    CLASSIFICATION_THRESHOLD, SEGMENTATION_THRESHOLD,
    DETECTION_CONFIDENCE, DETECTION_IOU,
)
from utils.paths import MODELS_DIR
from utils.prioritization import (
    VictimFactors, compute_risk_score, priority_level, compute_person_size,
)
from annotation import draw_detection_label

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def load_classifier():
    path = MODELS_DIR / "classifier_best.pth"
    if not path.exists():
        return None
    try:
        model = efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"Failed to load classifier: {e}")
        return None


@torch.no_grad()
def load_segmenter():
    path = MODELS_DIR / "segmenter_best.pth"
    if not path.exists():
        return None
    try:
        model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"Failed to load segmenter: {e}")
        return None


def load_detector():
    path = MODELS_DIR / "detector" / "yolo11m_monpara_v2" / "weights" / "best.pt"
    if not path.exists():
        return None
    try:
        from ultralytics import YOLO
        return YOLO(str(path))
    except Exception as e:
        print(f"Failed to load detector: {e}")
        return None


@torch.no_grad()
def load_victim_classifier():
    path = MODELS_DIR / "victim_classifier.pth"
    if not path.exists():
        return None
    try:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"Failed to load victim classifier: {e}")
        return None


def load_all_models():
    """Load all four models. Missing/corrupt weights return None for that model."""
    return {
        "classifier": load_classifier(),
        "segmenter": load_segmenter(),
        "detector": load_detector(),
        "victim_classifier": load_victim_classifier(),
    }

classifier_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
seg_transform = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
vic_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def run_pipeline(pil_image, *, classifier, segmenter, detector, victim_classifier):
    """Run the full pipeline on a single RGB PIL image.

    Returns the standard result dict, or ``{"error": "..."}`` if a required
    model is unavailable.
    """
    img_w, img_h = pil_image.size
    times = {}
    result = {}

    # 1. Classification
    if classifier is None:
        return {"error": "Classifier not loaded"}
    t0 = time.time()
    input_tensor = classifier_transform(pil_image).unsqueeze(0).to(DEVICE)
    output = classifier(input_tensor)
    probs = torch.softmax(output, dim=1)[0]
    flood_prob = probs[0].item()
    non_flood_prob = probs[1].item()
    entropy = -sum(p * torch.log(p + 1e-8) for p in probs).item()
    max_prob = max(flood_prob, non_flood_prob)
    is_flood = flood_prob >= CLASSIFICATION_THRESHOLD
    times["classification"] = time.time() - t0

    result["classification"] = {
        "is_flood": is_flood,
        "flood_probability": round(flood_prob, 4),
        "non_flood_probability": round(non_flood_prob, 4),
        "confidence": round(max_prob, 4),
        "entropy": round(entropy, 4),
        "time_ms": round(times["classification"] * 1000),
    }

    if not is_flood:
        result["times"] = {k: round(v * 1000) for k, v in times.items()}
        result["total_time_ms"] = round(sum(times.values()) * 1000)
        result["image_width"] = img_w
        result["image_height"] = img_h
        return result

    # 2. Segmentation
    if segmenter is None:
        return {"error": "Segmenter not loaded"}
    t0 = time.time()
    input_tensor = seg_transform(pil_image).unsqueeze(0).to(DEVICE)
    seg_output = segmenter(input_tensor)
    sigmoid_map = torch.sigmoid(seg_output)[0, 0].detach().cpu().numpy()
    times["segmentation"] = time.time() - t0

    # Upscale the soft sigmoid to full resolution (bilinear), THEN threshold.
    # Old path: threshold at 384x384 then NEAREST-upscale the binary mask ->
    # blocky, misaligned highlight. New path: crisp, water-aligned edges.
    sigmoid_full = cv2.resize(sigmoid_map, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    mask_np = (sigmoid_full > SEGMENTATION_THRESHOLD).astype(np.uint8)

    # Remove speckles: drop connected components below a minimum area so the
    # highlight is not cluttered by stray false-positive blobs.
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)
    min_area = max(64, int(mask_np.size * 0.0001))
    for i in range(1, n_comp):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask_np[labels == i] = 0

    water_pixels = int(mask_np.sum())
    total_pixels = mask_np.size
    water_pct = water_pixels / total_pixels * 100

    mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8))
    combined = pil_image.copy().convert("RGBA")
    # Solid blue (#3B82F6) on water areas — alpha=255 for fully opaque.
    water_tint = Image.new("RGBA", combined.size, (59, 130, 246, 255))
    combined.paste(water_tint, (0, 0), mask_pil.convert("L"))

    # Draw bright cyan contour outlines around water regions so even small
    # patches are visible at screen resolution.
    contours, _ = cv2.findContours(
        mask_np.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    overlay_arr = np.array(combined)
    cv2.drawContours(overlay_arr, contours, -1, (0, 255, 255, 255), 2)
    combined = Image.fromarray(overlay_arr)

    # Raw binary mask as separate base64 for frontend side-by-side view.
    mask_rgb = Image.fromarray(
        np.stack([mask_np * 255, mask_np * 255, mask_np * 255], axis=-1).astype(np.uint8)
    )

    # Resize overlay and mask for reasonable API payload size (max 1200px).
    max_dim = 1200
    scale = min(max_dim / img_w, max_dim / img_h, 1.0)
    if scale < 1.0:
        resized_w, resized_h = int(img_w * scale), int(img_h * scale)
        combined = combined.resize((resized_w, resized_h), Image.BILINEAR)
        mask_rgb = mask_rgb.resize((resized_w, resized_h), Image.NEAREST)

    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode()

    # Raw binary mask as separate base64 for frontend side-by-side view.
    mask_buf = io.BytesIO()
    mask_rgb.save(mask_buf, format="PNG")
    mask_b64 = base64.b64encode(mask_buf.getvalue()).decode()

    result["segmentation"] = {
        "water_coverage_pct": round(float(water_pct), 2),
        "water_pixels": int(water_pixels),
        "total_pixels": int(total_pixels),
        "max_sigmoid": round(float(sigmoid_full.max()), 4),
        "overlay_image_b64": overlay_b64,
        "mask_image_b64": mask_b64,
        "time_ms": round(times["segmentation"] * 1000),
    }

    # 3. Detection
    if detector is None:
        return {"error": "Detector not loaded"}
    t0 = time.time()
    results = detector(pil_image, conf=DETECTION_CONFIDENCE, iou=DETECTION_IOU, device=DEVICE)
    detections = results[0].boxes if results and len(results) > 0 else None
    times["detection"] = time.time() - t0

    mask_h, mask_w = mask_np.shape[:2]
    draw_img = pil_image.copy()
    draw = ImageDraw.Draw(draw_img)
    persons = []
    confidences = []

    if detections is not None:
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
            if victim_classifier is not None:
                try:
                    crop = pil_image.crop((max(0, bbox[0]), max(0, bbox[1]),
                                           min(img_w, bbox[2]), min(img_h, bbox[3])))
                    if crop.size[0] > 10 and crop.size[1] > 10:
                        input_tensor = vic_transform(crop).unsqueeze(0).to(DEVICE)
                        vic_output = victim_classifier(input_tensor)
                        vic_probs = torch.softmax(vic_output, dim=1)
                        victim_prob = vic_probs[0, 1].item()
                        is_victim = victim_prob > 0.5
                except Exception as e:
                    print(f"Victim classifier failed: {e}")
                    victim_prob = 0.5
                    is_victim = False  # conservative: don't flag as victim on error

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

            persons.append({
                "bbox": bbox,
                "detector_confidence": round(float(conf), 4),
                "is_victim": is_victim,
                "victim_probability": round(victim_prob, 4),
                "water_overlap": round(water_ratio, 4),
                "person_size": round(person_size, 4),
                "risk_score": risk_score,
                "priority": level,
            })

    buf = io.BytesIO()
    draw_img.save(buf, format="PNG")
    detection_b64 = base64.b64encode(buf.getvalue()).decode()

    n_victims = sum(1 for p in persons if p["is_victim"])
    n_safe = len(persons) - n_victims

    result["detection"] = {
        "total_detections": len(persons),
        "victims": n_victims,
        "safe": n_safe,
        "avg_confidence": round(np.mean(confidences), 4) if confidences else 0,
        "confidences": [round(c, 4) for c in confidences],
        "persons": persons,
        "annotated_image_b64": detection_b64,
        "time_ms": round(times["detection"] * 1000),
    }

    # 4. Prioritization
    sorted_persons = sorted(persons, key=lambda p: p["risk_score"], reverse=True)
    result["prioritization"] = {
        "ranked_persons": sorted_persons,
    }

    result["times"] = {k: round(v * 1000) for k, v in times.items()}
    result["total_time_ms"] = round(sum(times.values()) * 1000)
    result["image_width"] = img_w
    result["image_height"] = img_h

    return result

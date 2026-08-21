"""FloodVision AI — shared single-image inference pipeline.

Single source of truth for the image -> classification/segmentation/detection/
prioritization path. Used by both the image and video API routes, so behavior
(and any future fixes) cannot silently diverge.
"""
import io
import os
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
from PIL import ImageDraw
import numpy as np

from config import (
    CLASSIFICATION_THRESHOLD, SEGMENTATION_THRESHOLD,
    DETECTION_CONFIDENCE, DETECTION_IOU, WATER_OVERLAP_BBOX_PADDING,
)
from utils.paths import MODELS_DIR
from utils.prioritization import (
    VictimFactors, compute_risk_score, priority_level, compute_person_size,
)
from annotation import draw_detection_label

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Low-memory mode (small containers, e.g. Render free tier): single torch
# thread pool and optional disabling of the auxiliary victim classifier.
LOW_MEMORY = os.environ.get("FLOODVISION_LOW_MEMORY", "").strip() == "1"
if LOW_MEMORY:
    torch.set_num_threads(1)


def _load_state(path):
    """Load a checkpoint with mmap so tensors are paged from disk on demand
    instead of being fully resident (large RAM saving on small containers)."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


@torch.no_grad()
def load_classifier():
    path = MODELS_DIR / "classifier_best.pth"
    if not path.exists():
        return None
    try:
        model = efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(_load_state(path))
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
        model.load_state_dict(_load_state(path))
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
    if os.environ.get("FLOODVISION_DISABLE_VICTIM", "").strip() == "1":
        print("Victim classifier disabled (FLOODVISION_DISABLE_VICTIM=1)")
        return None
    path = MODELS_DIR / "victim_classifier.pth"
    if not path.exists():
        return None
    try:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(_load_state(path))
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"Failed to load victim classifier: {e}")
        return None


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
    sigmoid_full = cv2.resize(sigmoid_map, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    max_sigmoid = float(sigmoid_full.max())

    # --- Decide detection method ---
    # Model sigmoid peaks above 0.15: trust the neural network mask.
    # Below that: the model hasn't learned this image domain.  Fall back
    # to a classical blue-dominance + darkness detector that works on
    # both aerial and ground-level RGB imagery.
    if max_sigmoid >= 0.15:
        mask_np = (sigmoid_full > SEGMENTATION_THRESHOLD).astype(np.uint8)
        method_used = "model"
    else:
        method_used = "classical"
        img_np = np.array(pil_image).astype(np.float32)
        R, G, B = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
        brightness = (R + G + B) / 3.0

        # Blue dominance: B exceeds avg(R, G) by a margin
        blue_dom = B - (R + G) / 2.0
        # Water is typically darker than surroundings AND blue-ish
        water_core = ((blue_dom > 10) & (brightness < 170) & (B > R)).astype(np.uint8)

        # Morphological cleanup: close small gaps, remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        water_core = cv2.morphologyEx(water_core, cv2.MORPH_CLOSE, kernel, iterations=2)
        water_core = cv2.morphologyEx(water_core, cv2.MORPH_OPEN, kernel, iterations=1)

        # Only keep large connected components — eliminates scattered
        # blue-object false positives (clothing, signs, walls).
        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(
            water_core, connectivity=8
        )
        min_area = max(256, int(water_core.size * 0.005))
        for i in range(1, n_comp):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                water_core[labels == i] = 0
        mask_np = water_core

    # Speckle removal (shared by both paths)
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)
    min_area = max(64, int(mask_np.size * 0.0001))
    for i in range(1, n_comp):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask_np[labels == i] = 0

    water_pixels = int(mask_np.sum())
    total_pixels = mask_np.size
    water_pct = min(water_pixels / total_pixels * 100, 100.0)

    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode()

    result["segmentation"] = {
        "water_coverage_pct": round(float(water_pct), 2),
        "water_pixels": int(water_pixels),
        "total_pixels": int(total_pixels),
        "max_sigmoid": round(max_sigmoid, 4),
        "method": method_used,
        "overlay_image_b64": overlay_b64,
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
                # Dilate the bbox to capture surrounding water that the
                # person is standing/submerged in.  A tight YOLO box around
                # an almost-submerged person's head would miss the water.
                pad_x = (x2 - x1) * WATER_OVERLAP_BBOX_PADDING
                pad_y = (y2 - y1) * WATER_OVERLAP_BBOX_PADDING
                dx1 = max(0.0, x1 - pad_x)
                dy1 = max(0.0, y1 - pad_y)
                dx2 = min(float(img_w), x2 + pad_x)
                dy2 = min(float(img_h), y2 + pad_y)

                mx1 = max(0, min(int(dx1 * mask_w / img_w), mask_w - 1))
                mx2 = max(0, min(int(dx2 * mask_w / img_w), mask_w - 1))
                my1 = max(0, min(int(dy1 * mask_h / img_h), mask_h - 1))
                my2 = max(0, min(int(dy2 * mask_h / img_h), mask_h - 1))
                bbox_region = mask_np[my1:my2 + 1, mx1:mx2 + 1]
                water_ratio = min(float(bbox_region.sum()) / max(bbox_region.size, 1), 1.0)

            victim_prob = 0.0
            if victim_classifier is not None:
                try:
                    crop = pil_image.crop((max(0, bbox[0]), max(0, bbox[1]),
                                           min(img_w, bbox[2]), min(img_h, bbox[3])))
                    if crop.size[0] > 10 and crop.size[1] > 10:
                        input_tensor = vic_transform(crop).unsqueeze(0).to(DEVICE)
                        vic_output = victim_classifier(input_tensor)
                        vic_probs = torch.softmax(vic_output, dim=1)
                        victim_prob = vic_probs[0, 1].item()
                except Exception as e:
                    print(f"Victim classifier failed: {e}")

            # Label based on water overlap (proven 100% recall vs 53% from
            # the classifier on proxy labels).  The classifier output above
            # is still fed into the risk score as an auxiliary signal.
            is_victim = water_ratio >= 0.20

            label = f"{'VICTIM' if is_victim else 'PERSON'} | {round(conf * 100)}% conf"
            draw_detection_label(draw, bbox, label, is_victim, img_w, img_h)

            person_size = compute_person_size(bbox, img_w, img_h)
            factors = VictimFactors(
                victim_probability=victim_prob,
                water_overlap=water_ratio,
                detector_confidence=float(conf),
                flood_probability=flood_prob,
                person_size=person_size,
            )
            risk_score = compute_risk_score(factors, is_victim=is_victim)
            level = priority_level(risk_score)

            persons.append({
                "bbox": bbox,
                "detector_confidence": round(float(conf), 4),
                "is_victim": is_victim,
                "victim_probability": round(victim_prob, 4),
                "water_overlap": round(min(max(water_ratio, 0.0), 1.0), 4),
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

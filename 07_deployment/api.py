from pathlib import Path
import sys
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "07_deployment"))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, resnet18
from torchvision import transforms as T
import segmentation_models_pytorch as smp
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import time
import io
import base64

from utils.paths import MODELS_DIR
from config import (
    CLASSIFICATION_THRESHOLD, SEGMENTATION_THRESHOLD,
    DETECTION_CONFIDENCE, DETECTION_IOU,
)
from utils.prioritization import (
    VictimFactors, compute_risk_score, priority_level, priority_color,
    compute_person_size,
)
from annotation import draw_detection_label

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="FloodVision AI API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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


classifier = load_classifier()
segmenter = load_segmenter()
detector = load_detector()
victim_classifier = load_victim_classifier()

model_status = {
    "classifier": classifier is not None,
    "segmenter": segmenter is not None,
    "detector": detector is not None,
    "victim_classifier": victim_classifier is not None,
}


@app.get("/api/health")
def health():
    loaded = sum(1 for v in model_status.values() if v)
    return {
        "status": "ok",
        "device": DEVICE.upper(),
        "models": model_status,
        "models_loaded": f"{loaded}/4",
    }


@app.post("/api/inference")
async def inference(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    image = ImageOps.exif_transpose(image).convert("RGB")
    times = {}

    # 1. Classification
    if classifier is None:
        raise HTTPException(503, "Classifier model not loaded")
    t0 = time.time()
    input_tensor = classifier_transform(image).unsqueeze(0).to(DEVICE)
    output = classifier(input_tensor)
    probs = torch.softmax(output, dim=1)[0]
    flood_prob = probs[0].item()
    non_flood_prob = probs[1].item()
    entropy = -sum(p * torch.log(p + 1e-8) for p in probs).item()
    max_prob = max(flood_prob, non_flood_prob)
    is_flood = flood_prob >= CLASSIFICATION_THRESHOLD
    times["classification"] = time.time() - t0

    result = {
        "classification": {
            "is_flood": is_flood,
            "flood_probability": round(flood_prob, 4),
            "non_flood_probability": round(non_flood_prob, 4),
            "confidence": round(max_prob, 4),
            "entropy": round(entropy, 4),
            "time_ms": round(times["classification"] * 1000),
        }
    }

    if not is_flood:
        result["times"] = {k: round(v * 1000) for k, v in times.items()}
        return result

    # 2. Segmentation
    if segmenter is None:
        raise HTTPException(503, "Segmenter model not loaded")
    t0 = time.time()
    input_tensor = seg_transform(image).unsqueeze(0).to(DEVICE)
    seg_output = segmenter(input_tensor)
    mask = (torch.sigmoid(seg_output) > SEGMENTATION_THRESHOLD).float()
    mask_np = mask[0, 0].detach().cpu().numpy()
    water_pixels = mask_np.sum()
    total_pixels = mask_np.size
    water_pct = water_pixels / total_pixels * 100
    sigmoid_map = torch.sigmoid(seg_output)[0, 0].detach().cpu().numpy()
    times["segmentation"] = time.time() - t0

    mask_resized = (mask_np * 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_resized).resize(image.size, Image.NEAREST)
    combined = image.copy().convert("RGBA")
    water_tint = Image.new("RGBA", combined.size, (37, 99, 235, 140))
    combined.paste(water_tint, (0, 0), mask_pil.convert("L"))

    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode()

    result["segmentation"] = {
        "water_coverage_pct": round(float(water_pct), 2),
        "water_pixels": int(water_pixels),
        "total_pixels": int(total_pixels),
        "max_sigmoid": round(float(sigmoid_map.max()), 4),
        "overlay_image_b64": overlay_b64,
        "time_ms": round(times["segmentation"] * 1000),
    }

    # 3. Detection
    if detector is None:
        raise HTTPException(503, "Detector model not loaded")
    t0 = time.time()
    results = detector(image, conf=DETECTION_CONFIDENCE, iou=DETECTION_IOU, device=DEVICE)
    detections = results[0].boxes if results and len(results) > 0 else None
    times["detection"] = time.time() - t0

    img_w, img_h = image.size
    mask_h, mask_w = mask_np.shape[:2] if mask_np is not None else (0, 0)

    draw_img = image.copy()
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
                    crop = image.crop((max(0, bbox[0]), max(0, bbox[1]),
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


def process_image_frame(pil_image):
    """Run full inference on a single PIL image. Returns the result dict."""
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
        return result

    # 2. Segmentation
    if segmenter is None:
        return {"error": "Segmenter not loaded"}
    t0 = time.time()
    input_tensor = seg_transform(pil_image).unsqueeze(0).to(DEVICE)
    seg_output = segmenter(input_tensor)
    mask = (torch.sigmoid(seg_output) > SEGMENTATION_THRESHOLD).float()
    mask_np = mask[0, 0].detach().cpu().numpy()
    water_pixels = mask_np.sum()
    total_pixels = mask_np.size
    water_pct = water_pixels / total_pixels * 100
    sigmoid_map = torch.sigmoid(seg_output)[0, 0].detach().cpu().numpy()
    times["segmentation"] = time.time() - t0

    mask_resized = (mask_np * 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_resized).resize(pil_image.size, Image.NEAREST)
    combined = pil_image.copy().convert("RGBA")
    water_tint = Image.new("RGBA", combined.size, (37, 99, 235, 140))
    combined.paste(water_tint, (0, 0), mask_pil.convert("L"))

    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    overlay_b64 = base64.b64encode(buf.getvalue()).decode()

    result["segmentation"] = {
        "water_coverage_pct": round(float(water_pct), 2),
        "water_pixels": int(water_pixels),
        "total_pixels": int(total_pixels),
        "max_sigmoid": round(float(sigmoid_map.max()), 4),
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
        "persons": persons,
        "annotated_image_b64": detection_b64,
        "time_ms": round(times["detection"] * 1000),
    }

    sorted_persons = sorted(persons, key=lambda p: p["risk_score"], reverse=True)
    result["prioritization"] = {
        "ranked_persons": sorted_persons,
    }

    result["times"] = {k: round(v * 1000) for k, v in times.items()}
    result["total_time_ms"] = round(sum(times.values()) * 1000)

    return result


@app.post("/api/inference/video")
async def inference_video(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(400, "File must be a video")

    import tempfile
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames == 0:
            raise HTTPException(400, "Could not read video")

        step = max(1, int(fps))  # one frame per second
        frames_out = []
        frame_idx = 0
        t_start = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)

                frame_result = process_image_frame(pil_img)

                # Encode the raw frame as base64 for display
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                raw_b64 = base64.b64encode(buf.getvalue()).decode()

                frames_out.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 1),
                    "image_b64": raw_b64,
                    **frame_result,
                })
            frame_idx += 1

        cap.release()

        return {
            "frames": frames_out,
            "total_frames": total_frames,
            "processed_frames": len(frames_out),
            "total_time_ms": round((time.time() - t_start) * 1000),
            "video_width": width,
            "video_height": height,
            "fps": fps,
        }
    finally:
        Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5678)

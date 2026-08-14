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
import segmentation_models_pytorch as smp
from PIL import Image, ImageOps
import time
import io
import base64

from utils.paths import MODELS_DIR
from pipeline import run_pipeline, DEVICE

app = FastAPI(title="FloodVision AI API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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

    result = run_pipeline(
        image,
        classifier=classifier,
        segmenter=segmenter,
        detector=detector,
        victim_classifier=victim_classifier,
    )

    if "error" in result:
        model_name = result["error"].split()[0].title()
        raise HTTPException(503, f"{model_name} model not loaded")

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

                frame_result = run_pipeline(
                    pil_img,
                    classifier=classifier,
                    segmenter=segmenter,
                    detector=detector,
                    victim_classifier=victim_classifier,
                )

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

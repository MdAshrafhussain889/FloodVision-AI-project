from pathlib import Path
import sys
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "07_deployment"))

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
import time
import io
import base64
import warnings

from pipeline import (
    run_pipeline, DEVICE,
    load_classifier, load_segmenter, load_detector, load_victim_classifier,
)
from config import (
    API_TOKEN, CORS_ORIGINS,
    MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, MAX_IMAGE_PIXELS, MAX_VIDEO_FRAMES,
    ALLOWED_IMAGE_FORMATS, ALLOWED_VIDEO_FORMATS,
)

app = FastAPI(title="FloodVision AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["Authorization", "Content-Type"],
)

_auth = HTTPBearer(auto_error=False)


async def require_auth(credentials: HTTPAuthorizationCredentials = Depends(_auth)):
    """Enforce Bearer token auth when FLOODVISION_API_TOKEN is configured."""
    if not API_TOKEN:
        return
    if credentials is None or credentials.credentials != API_TOKEN:
        raise HTTPException(401, "Invalid or missing API token")

if not API_TOKEN:
    warnings.warn(
        "FLOODVISION_API_TOKEN is not set — the API is running WITHOUT authentication. "
        "Set the env var before exposing it publicly.",
        stacklevel=2,
    )


def _check_upload(file: UploadFile, allowed: set, max_bytes: int, media_prefix: str):
    ext = (file.filename or "").rsplit(".", 1)[-1].lower() if file.filename else ""
    if not file.content_type or not file.content_type.startswith(media_prefix):
        raise HTTPException(400, f"File must be {media_prefix.rstrip('/')}")
    if ext not in allowed:
        raise HTTPException(400, f"File type '.{ext}' not allowed")
    contents = file.file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(413, "File too large")
    return contents


def _load_image(contents: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except Exception:
        raise HTTPException(400, "File is not a valid image")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "Image dimensions too large")
    return ImageOps.exif_transpose(image).convert("RGB")

_models: dict = {}
_initialized = False


def _ensure_models():
    """Lazy-load models on first inference request.

    Keeps process startup light so /api/health responds immediately (Render
    health checks pass before weights are downloaded/loaded), and defers the
    full memory cost until the API is actually used.
    """
    global _initialized
    if _initialized:
        return
    _models["classifier"] = load_classifier()
    _models["segmenter"] = load_segmenter()
    _models["detector"] = load_detector()
    _models["victim_classifier"] = load_victim_classifier()
    _initialized = True


@app.get("/api/health")
def health():
    if _initialized:
        status = {name: model is not None for name, model in _models.items()}
        loaded = sum(status.values())
    else:
        status = {name: False for name in (
            "classifier", "segmenter", "detector", "victim_classifier",
        )}
        loaded = 0
    return {
        "status": "ok",
        "device": DEVICE.upper(),
        "models": status,
        "models_loaded": f"{loaded}/4",
        "initialized": _initialized,
    }


@app.post("/api/inference")
async def inference(file: UploadFile = File(...), _: None = Depends(require_auth)):
    contents = _check_upload(file, ALLOWED_IMAGE_FORMATS, MAX_IMAGE_BYTES, "image/")
    image = _load_image(contents)

    _ensure_models()
    result = run_pipeline(
        image,
        classifier=_models["classifier"],
        segmenter=_models["segmenter"],
        detector=_models["detector"],
        victim_classifier=_models["victim_classifier"],
    )

    if "error" in result:
        model_name = result["error"].split()[0].title()
        raise HTTPException(503, f"{model_name} model not loaded")

    return result


@app.post("/api/inference/video")
async def inference_video(file: UploadFile = File(...), _: None = Depends(require_auth)):
    contents = _check_upload(file, ALLOWED_VIDEO_FORMATS, MAX_VIDEO_BYTES, "video/")

    import tempfile
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames == 0:
            raise HTTPException(400, "Could not read video")
        if total_frames > MAX_VIDEO_FRAMES:
            raise HTTPException(413, f"Video exceeds {MAX_VIDEO_FRAMES} frames")

        step = max(1, int(fps))  # one frame per second
        frames_out = []
        frame_idx = 0
        t_start = time.time()

        _ensure_models()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)

                frame_result = run_pipeline(
                    pil_img,
                    classifier=_models["classifier"],
                    segmenter=_models["segmenter"],
                    detector=_models["detector"],
                    victim_classifier=_models["victim_classifier"],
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

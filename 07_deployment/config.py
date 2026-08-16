"""Production configuration defaults for FloodVision AI.

These values are fixed internally and not exposed in the UI.
Security/API settings are read from the FLOODVISION_* environment variables so
they can be tuned per deployment without code changes.
"""
import os

CLASSIFICATION_THRESHOLD = 0.50
SEGMENTATION_THRESHOLD = 0.50
DETECTION_CONFIDENCE = 0.50
DETECTION_IOU = 0.50

# ── Threshold decisions ─────────────────────────────────────────────────────
# SEGMENTATION_THRESHOLD: sigmoid output is binarized at 0.50. This is the
# calibration-neutral default; a flood map sensitivity/PPV trade-off analysis
# (precision-recall curve on the floodnet test split) is planned in Phase 4 to
# confirm or revisit the value before publication.

# ── API security ──────────────────────────────────────────────────────────
# API requires `Authorization: Bearer <token>` when FLOODVISION_API_TOKEN is
# set. When unset the API runs in open dev mode and logs a warning.
API_TOKEN = os.environ.get("FLOODVISION_API_TOKEN", "").strip()

# Upload limits
MAX_IMAGE_BYTES = 10 * 1024 * 1024          # 10 MB
MAX_VIDEO_BYTES = 50 * 1024 * 1024          # 50 MB
MAX_IMAGE_PIXELS = 50_000_000               # decompression-bomb guard
MAX_VIDEO_FRAMES = 1000                     # don't loop forever on giant files
ALLOWED_IMAGE_FORMATS = {"jpeg", "jpg", "png", "webp", "bmp", "tiff", "tif"}
ALLOWED_VIDEO_FORMATS = {"mp4", "mov", "avi", "mkv", "webm"}

# CORS: comma-separated origins. Default allows the local Streamlit UI only.
DEFAULT_CORS_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]
_cors_env = os.environ.get("FLOODVISION_CORS_ORIGINS", "").strip()
CORS_ORIGINS = [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env else DEFAULT_CORS_ORIGINS

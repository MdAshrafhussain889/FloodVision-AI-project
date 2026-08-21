"""Production configuration defaults for FloodVision AI.

These values are fixed internally and not exposed in the UI.
Security/API settings are read from the FLOODVISION_* environment variables so
they can be tuned per deployment without code changes.
"""
import os

CLASSIFICATION_THRESHOLD = 0.50
SEGMENTATION_THRESHOLD = 0.10
DETECTION_CONFIDENCE = 0.50
DETECTION_IOU = 0.50
WATER_OVERLAP_BBOX_PADDING = 0.30  # dilate bbox by 30% for water overlap

# ── Threshold decisions ─────────────────────────────────────────────────────
# SEGMENTATION_THRESHOLD: sigmoid output is binarized at 0.10.  When the
# model sigmoid peak is ≥ 0.15 this applies; below that, a classical
# blue-dominance fallback is used for out-of-domain images.
#
# WATER_OVERLAP_BBOX_PADDING: dilates each person's bounding box by this
# fraction before computing water overlap.  Captures surrounding water that
# the person is standing/submerged in, which a tight YOLO bbox would miss.
#
# RISK SCORE THRESHOLDS (in utils/prioritization.py):
#   CRITICAL >= 70, HIGH >= 50, MEDIUM >= 30, LOW < 30
# V2 redesign: water_overlap (0.45) dominant, is_victim floor at 35pts,
# interaction bonus on is_victim + water > 0.5 (not classifier-gated).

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

# CORS: comma-separated origins. Defaults allow the Vite dev server and the
# CDAC demo frontend.
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3456",
    "http://127.0.0.1:3456",
]
_cors_env = os.environ.get("FLOODVISION_CORS_ORIGINS", "").strip()
CORS_ORIGINS = [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env else DEFAULT_CORS_ORIGINS

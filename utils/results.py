"""Persist evaluation outputs to results/ for reproducible reporting."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def save_result(name: str, payload: dict) -> Path:
    """Write payload to results/<name>_<timestamp>.json and return the path."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}_{int(time.time())}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path

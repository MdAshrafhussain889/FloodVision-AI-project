"""Download trained model weights from Hugging Face into models/.

Weights are not stored in git (too large for GitHub). They are hosted at:
https://huggingface.co/MDHUSAAINASHRAF/floodvision-weights

Usage:
    python scripts/download_weights.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.paths import MODELS_DIR

REPO_ID = "MDHUSAAINASHRAF/floodvision-weights"

REQUIRED = [
    "classifier_best.pth",
    "segmenter_best.pth",
    "victim_classifier.pth",
    "detector/yolo11m_monpara_v2/weights/best.pt",
]


def main():
    from huggingface_hub import snapshot_download

    print(f"Downloading weights from {REPO_ID} -> {MODELS_DIR}")
    snapshot_download(repo_id=REPO_ID, local_dir=MODELS_DIR)

    missing = [f for f in REQUIRED if not (MODELS_DIR / f).exists()]
    if missing:
        print("ERROR - missing files after download:")
        for f in missing:
            print(f"  {f}")
        sys.exit(1)
    print("All model weights present.")


if __name__ == "__main__":
    main()

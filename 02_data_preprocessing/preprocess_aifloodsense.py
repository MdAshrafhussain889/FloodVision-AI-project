"""
Preprocess AIFloodSense dataset.
470 images, 376 train / 94 test, with water segmentation masks.
Source: Google Drive download -> processed structure.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import shutil
import numpy as np
from PIL import Image
from utils.paths import RAW_DIR, PROCESSED_DIR

AIF_RAW = RAW_DIR / "aifloodsense" / "AIFloodSense"
AIF_PROC = PROCESSED_DIR / "aifloodsense"

def verify_masks():
    issues = []
    for split in ["train", "test"]:
        mask_dir = AIF_PROC / split / "masks"
        if not mask_dir.exists():
            continue
        for m in sorted(mask_dir.iterdir()):
            try:
                mask = np.array(Image.open(m))
                if mask.max() == 0:
                    issues.append(f"{split}/{m.name}: all zeros")
                unique = np.unique(mask)
                water_pixels = (mask == 1).sum()
                total = mask.size
                pct = water_pixels / total * 100
                if water_pixels > 0:
                    print(f"  {split}/{m.name}: {pct:.1f}% water")
            except Exception as e:
                issues.append(f"{split}/{m.name}: {e}")
    return issues

def main():
    print("Verifying AIFloodSense preprocessing...")
    for split in ["train", "test"]:
        img_dir = AIF_PROC / split / "images"
        mask_dir = AIF_PROC / split / "masks"
        n_imgs = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
        n_masks = len(list(mask_dir.glob("*"))) if mask_dir.exists() else 0
        print(f"  {split}: {n_imgs} images, {n_masks} masks")
        assert n_imgs == n_masks, f"Mismatch in {split}: {n_imgs} != {n_masks}"

    issues = verify_masks()
    if issues:
        print(f"\n  Issues ({len(issues)}):")
        for i in issues[:10]:
            print(f"    {i}")
    else:
        print("  All masks valid")
    print("  Done.")

if __name__ == "__main__":
    main()

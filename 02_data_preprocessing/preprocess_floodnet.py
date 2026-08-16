import shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from utils.paths import RAW_DIR, PROCESSED_DIR

FN_RAW = RAW_DIR / "floodnet" / "FloodNet-Supervised_v1.0"
FN_PROC = PROCESSED_DIR / "floodnet"

FLOODNET_CLASSES = ["background", "water", "building", "road", "vegetation", "vehicle"]

SPLIT_MAP = {"train": "train", "val": "val", "test": "test"}
IMG_DIR_MAP = {"train": "train-org-img", "val": "val-org-img", "test": "test-org-img"}
LAB_DIR_MAP = {"train": "train-label-img", "val": "val-label-img", "test": "test-label-img"}

def find_img_mask_pairs():
    pairs = []
    for split in ["train", "val", "test"]:
        img_dir = FN_RAW / split / IMG_DIR_MAP[split]
        lab_dir = FN_RAW / split / LAB_DIR_MAP[split]
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            lab_path = lab_dir / f"{stem}_lab.png"
            if lab_path.exists():
                pairs.append((img_path, lab_path, split))
    return pairs

FLOODNET_WATER_CLASSES = (5, 8)  # 5 = water, 8 = pool (see FLOODNET_CLASSES)


def extract_water_mask(lab_path: Path):
    """Extract the water mask from a FloodNet supervised label.

    The supervised labels encode a 10-class scheme (values 0-9). Water is class
    5 and pool is class 8; class 1 is building-flooded, NOT water. Earlier
    versions of this script compared against ``label_img == 1``, which silently
    produced empty (or building) masks and poisoned segmenter training.
    """
    try:
        label_img = np.array(Image.open(lab_path))
        water_mask = np.isin(label_img, FLOODNET_WATER_CLASSES).astype(np.uint8)
        return water_mask
    except Exception as e:
        print(f"    SKIP {lab_path.name}: {e}")
        return None

def save_water_masks(pairs, split: str):
    out_dir = FN_PROC / split
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    count_with_water, skipped = 0, 0
    for img_path, lab_path, _ in pairs:
        water_mask = extract_water_mask(lab_path)
        if water_mask is None:
            skipped += 1
            continue
        try:
            shutil.copy2(img_path, out_dir / "images" / img_path.name)
            Image.fromarray(water_mask * 255).save(out_dir / "masks" / f"{img_path.stem}.png")
            shutil.copy2(lab_path, out_dir / "labels" / f"{img_path.stem}.png")
        except Exception as e:
            print(f"    SKIP {img_path.name}: {e}")
            skipped += 1
            continue
        if water_mask.sum() > 0:
            count_with_water += 1

    print(f"  {split}: {len(pairs) - skipped} processed, {count_with_water} with water, {skipped} skipped")
    return count_with_water

def main():
    print("Preprocessing FloodNet dataset...")
    for split in ["train", "val", "test"]:
        (FN_PROC / split / "images").mkdir(parents=True, exist_ok=True)
        (FN_PROC / split / "masks").mkdir(parents=True, exist_ok=True)
        (FN_PROC / split / "labels").mkdir(parents=True, exist_ok=True)

    all_pairs = find_img_mask_pairs()
    print(f"  Found {len(all_pairs)} image-mask pairs")

    if len(all_pairs) == 0:
        print("  No data found. Run download scripts first.")
        return

    for split in ["train", "val", "test"]:
        split_pairs = [(img, lab, s) for img, lab, s in all_pairs if s == split]
        save_water_masks(split_pairs, split)

    all_with_water = [p for p in all_pairs if extract_water_mask(p[1]).sum() > 0]
    print(f"  {len(all_with_water)}/{len(all_pairs)} images contain water pixels")
    print("  Done.")

if __name__ == "__main__":
    main()

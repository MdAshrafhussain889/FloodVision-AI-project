from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tifffile
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from utils.paths import RAW_DIR, PROCESSED_DIR

S1_RAW = RAW_DIR / "sen1floods11"
S1_PROC = PROCESSED_DIR / "sen1floods11"

def find_pairs():
    pairs = []
    hand_labeled = S1_RAW / "HandLabeled"
    if hand_labeled.exists():
        s1_dir = hand_labeled / "S1Hand"
        label_dir = hand_labeled / "LabelHand"
        if s1_dir.exists() and label_dir.exists():
            for img_path in sorted(s1_dir.glob("*.tif")):
                stem = img_path.stem.replace("_S1Hand", "_LabelHand")
                label_path = label_dir / f"{stem}.tif"
                if label_path.exists():
                    pairs.append((img_path, label_path))
    return pairs

def extract_rgb(img_path: Path) -> np.ndarray:
    arr = tifffile.imread(img_path)
    if arr.ndim == 3 and arr.shape[0] == 2:
        vv, vh = arr[0], arr[1]
        diff = vv - vh
        rgb = np.stack([
            (vv - vv.min()) / (vv.max() - vv.min() + 1e-8),
            (vh - vh.min()) / (vh.max() - vh.min() + 1e-8),
            (diff - diff.min()) / (diff.max() - diff.min() + 1e-8),
        ], axis=-1)
        return (rgb * 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        return arr[..., :3]
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    return arr

def extract_water_mask(label_path: Path) -> np.ndarray:
    label = tifffile.imread(label_path)
    water = (label == 1).astype(np.uint8)
    return water

def main():
    print("Preprocessing Sen1Floods11 dataset...")
    (S1_PROC / "train" / "images").mkdir(parents=True, exist_ok=True)
    (S1_PROC / "train" / "masks").mkdir(parents=True, exist_ok=True)
    (S1_PROC / "val" / "images").mkdir(parents=True, exist_ok=True)
    (S1_PROC / "val" / "masks").mkdir(parents=True, exist_ok=True)
    (S1_PROC / "test" / "images").mkdir(parents=True, exist_ok=True)
    (S1_PROC / "test" / "masks").mkdir(parents=True, exist_ok=True)

    all_pairs = find_pairs()
    print(f"  Found {len(all_pairs)} image-label pairs")
    if len(all_pairs) == 0:
        print("  No data found.")
        return

    imgs = [p[0] for p in all_pairs]
    labels = [p[1] for p in all_pairs]

    train_imgs, test_imgs, train_labels, test_labels = train_test_split(
        imgs, labels, test_size=0.2, random_state=42
    )
    train_imgs, val_imgs, train_labels, val_labels = train_test_split(
        train_imgs, train_labels, test_size=0.15, random_state=42
    )
    splits = []
    for img, lbl in zip(train_imgs, train_labels):
        splits.append((img, lbl, "train"))
    for img, lbl in zip(val_imgs, val_labels):
        splits.append((img, lbl, "val"))
    for img, lbl in zip(test_imgs, test_labels):
        splits.append((img, lbl, "test"))

    corrupted = 0
    for img_path, label_path, split in splits:
        try:
            rgb = extract_rgb(img_path)
            water = extract_water_mask(label_path)
            stem = img_path.stem
            out_img = S1_PROC / split / "images" / f"{stem}.png"
            out_mask = S1_PROC / split / "masks" / f"{stem}.png"
            Image.fromarray(rgb).save(out_img)
            Image.fromarray(water * 255).save(out_mask)
        except Exception as e:
            print(f"  Skipping corrupted {img_path.name}: {e}")
            corrupted += 1

    print(f"  Processed: {len(splits) - corrupted}, Corrupted skipped: {corrupted}")
    for split_name in ["train", "val", "test"]:
        n = len(list((S1_PROC / split_name / "images").glob("*")))
        print(f"    {split_name}: {n} images")
    print("  Done.")

if __name__ == "__main__":
    main()

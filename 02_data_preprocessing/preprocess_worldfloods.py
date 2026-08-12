import shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from utils.paths import RAW_DIR, PROCESSED_DIR

WF_RAW = RAW_DIR / "worldfloods"
WF_PROC = PROCESSED_DIR / "worldfloods"

def find_scenes():
    scenes = []
    for scene_dir in sorted(WF_RAW.iterdir()):
        if not scene_dir.is_dir():
            continue
        img_path = scene_dir / "img" / "scene.tiff"
        mask_path = scene_dir / "label" / "scene.tiff"
        if img_path.exists() and mask_path.exists():
            scenes.append((scene_dir.name, img_path, mask_path))
    return scenes

def tiff_to_rgb(tiff_path: Path, bands=(0, 1, 2)) -> np.ndarray:
    try:
        img = Image.open(tiff_path)
        arr = np.array(img)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] >= 3:
            arr = arr[..., list(bands)]
        arr = arr.astype(np.float32)
        p2, p98 = np.percentile(arr[arr > 0], (2, 98)) if arr.max() > 0 else (0, 1)
        arr = np.clip((arr - p2) / (p98 - p2 + 1e-6), 0, 1)
        return (arr * 255).astype(np.uint8)
    except Exception as e:
        print(f"    Error reading {tiff_path.name}: {e}")
        return None

def extract_water_mask(mask_path: Path) -> np.ndarray:
    mask = np.array(Image.open(mask_path))
    return (mask > 0).astype(np.uint8)

def main():
    print("Preprocessing WorldFloods dataset...")
    (WF_PROC / "train" / "images").mkdir(parents=True, exist_ok=True)
    (WF_PROC / "train" / "masks").mkdir(parents=True, exist_ok=True)
    (WF_PROC / "val" / "images").mkdir(parents=True, exist_ok=True)
    (WF_PROC / "val" / "masks").mkdir(parents=True, exist_ok=True)
    (WF_PROC / "test" / "images").mkdir(parents=True, exist_ok=True)
    (WF_PROC / "test" / "masks").mkdir(parents=True, exist_ok=True)

    scenes = find_scenes()
    print(f"  Found {len(scenes)} scenes")
    if len(scenes) == 0:
        print("  No data found.")
        return

    scene_names = [s[0] for s in scenes]
    train_names, test_names = train_test_split(scene_names, test_size=0.15, random_state=42)
    train_names, val_names = train_test_split(train_names, test_size=0.176, random_state=42)
    splits = {"train": set(train_names), "val": set(val_names), "test": set(test_names)}

    for name, img_path, mask_path in scenes:
        split = next(s for s, names in splits.items() if name in names)
        rgb = tiff_to_rgb(img_path)
        water_mask = extract_water_mask(mask_path)
        if rgb is None:
            continue
        out_img = WF_PROC / split / "images" / f"{name}.png"
        out_mask = WF_PROC / split / "masks" / f"{name}.png"
        Image.fromarray(rgb).save(out_img)
        Image.fromarray(water_mask * 255).save(out_mask)

    for split, names in splits.items():
        count = len([n for n in names if n in scene_names])
        print(f"  {split}: {count} scenes")
    print("  Done.")

if __name__ == "__main__":
    main()

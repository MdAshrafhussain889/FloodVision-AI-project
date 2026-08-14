import shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from utils.paths import RAW_DIR, PROCESSED_DIR

MONPARA_RAW = RAW_DIR / "monpara" / "final_people_detection_in_flood-1"
MONPARA_PROC = PROCESSED_DIR / "monpara"

# Roboflow exports use `valid`, the training pipeline uses `val`.
SPLIT_RENAME = {"train": "train", "valid": "val", "test": "test"}


def valid_yolo_label(line: str) -> bool:
    parts = line.split()
    if len(parts) != 5:
        return False
    try:
        cls, cx, cy, w, h = (float(p) for p in parts)
    except ValueError:
        return False
    if cls != 0:
        return False
    return all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) and w > 0 and h > 0


def process_split(src_split: str):
    dst_split = SPLIT_RENAME[src_split]
    src_imgs = MONPARA_RAW / src_split / "images"
    src_lbls = MONPARA_RAW / src_split / "labels"
    dst_imgs = MONPARA_PROC / dst_split / "images"
    dst_lbls = MONPARA_PROC / dst_split / "labels"

    if not src_imgs.exists():
        print(f"  SKIP: {src_imgs} not found")
        return

    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_lbls.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    for img_path in sorted(src_imgs.glob("*.jpg")):
        lbl_path = src_lbls / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            skipped += 1
            continue
        try:
            with open(lbl_path) as f:
                lines = f.read().splitlines()
            if not lines or not all(valid_yolo_label(l) for l in lines):
                skipped += 1
                continue
            with Image.open(img_path) as im:
                im.verify()
        except Exception:
            skipped += 1
            continue
        shutil.copy2(img_path, dst_imgs / img_path.name)
        shutil.copy2(lbl_path, dst_lbls / lbl_path.name)
        copied += 1

    print(f"    {src_split} -> {dst_split}: {copied} copied, {skipped} skipped")


def write_dataset_yaml():
    # No `path:` field: ultralytics resolves the dataset root as the parent of
    # the yaml file, keeping the config machine-independent.
    yaml = """train: train/images
val: val/images
test: test/images
nc: 1
names: ['person']
"""
    MONPARA_PROC.mkdir(parents=True, exist_ok=True)
    (MONPARA_PROC / "dataset.yaml").write_text(yaml)
    print("  dataset.yaml written (relative paths)")


def main():
    print("Preprocessing Monpara dataset...")
    if not MONPARA_RAW.exists():
        print(f"  ERROR: raw Roboflow export not found at {MONPARA_RAW}")
        print("  Run 01_data_collection/download_all.py or extract monpara_data.zip first.")
        return
    for src_split in SPLIT_RENAME:
        process_split(src_split)
    write_dataset_yaml()
    print("  Done.")


if __name__ == "__main__":
    main()

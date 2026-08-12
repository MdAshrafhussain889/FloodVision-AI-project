import shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from utils.paths import RAW_DIR, PROCESSED_DIR

MEDIC_RAW = RAW_DIR / "medic"
MEDIC_PROC = PROCESSED_DIR / "medic"


def copy_images(split_name: str):
    tsv_path = MEDIC_RAW / f"MEDIC_{split_name}.tsv"
    if not tsv_path.exists():
        print(f"  SKIP: {tsv_path} not found")
        return

    import csv
    with open(tsv_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)

    flood_dir = MEDIC_PROC / split_name / "flood"
    nonflood_dir = MEDIC_PROC / split_name / "nonflood"
    flood_dir.mkdir(parents=True, exist_ok=True)
    nonflood_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    flood_count = 0
    for row in rows:
        src = MEDIC_RAW / row["image_path"]
        if not src.exists():
            skipped += 1
            continue
        is_flood = row.get("disaster_types", "") == "flood"
        dest = flood_dir / src.name if is_flood else nonflood_dir / src.name
        shutil.copy2(src, dest)
        copied += 1
        if is_flood:
            flood_count += 1

    print(f"    {split_name}: {copied} copied ({flood_count} flood), {skipped} missing")


def main():
    print("Preprocessing MEDIC dataset...")
    for split_name in ["train", "dev", "test"]:
        copy_images(split_name)
    rename_dev = MEDIC_PROC / "dev"
    rename_val = MEDIC_PROC / "val"
    if rename_dev.exists() and not rename_val.exists():
        rename_dev.rename(rename_val)
    print("  Done.")


if __name__ == "__main__":
    main()

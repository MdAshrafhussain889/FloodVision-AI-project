from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.paths import PROCESSED_DIR, UNIFIED_DIR

def symlink_dataset(src: Path, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    dest.symlink_to(src)

def main():
    print("Building unified dataset...")
    (UNIFIED_DIR / "segmentation" / "train" / "images").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "segmentation" / "train" / "masks").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "segmentation" / "val" / "images").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "segmentation" / "val" / "masks").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "segmentation" / "test" / "images").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "segmentation" / "test" / "masks").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "classification").mkdir(parents=True, exist_ok=True)
    (UNIFIED_DIR / "detection").mkdir(parents=True, exist_ok=True)

    seg_datasets = ["floodnet", "worldfloods", "sen1floods11"]
    for ds in seg_datasets:
        src = PROCESSED_DIR / ds
        if not src.exists():
            print(f"  SKIP {ds}: not processed yet")
            continue
        for split in ["train", "val", "test"]:
            for sub in ["images", "masks"]:
                src_path = src / split / sub
                if src_path.exists():
                    prefix_map = {"floodnet": "fn", "worldfloods": "wf", "sen1floods11": "s1"}
                    link_name = f"{prefix_map[ds]}_{split}_{sub}"
                    link_path = UNIFIED_DIR / "segmentation" / split / sub / link_name
                    if not link_path.exists():
                        link_path.symlink_to(src_path, target_is_directory=True)

    for ds in ["medic"]:
        src = PROCESSED_DIR / ds
        if src.exists():
            link_path = UNIFIED_DIR / "classification" / ds
            if not link_path.exists():
                link_path.symlink_to(src)

    for ds in ["monpara"]:
        src = PROCESSED_DIR / ds
        if src.exists():
            link_path = UNIFIED_DIR / "detection" / ds
            if not link_path.exists():
                link_path.symlink_to(src)

    print("  Done.")

if __name__ == "__main__":
    main()

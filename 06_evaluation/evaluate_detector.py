from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.results import save_result

def main():
    print("Evaluating detector...")
    model_path = MODELS_DIR / "detector" / "yolo11m_monpara_v2" / "weights" / "best.pt"
    if not model_path.exists():
        print("  No trained model found.")
        return

    model = YOLO(str(model_path))

    data_yaml = PROCESSED_DIR / "monpara" / "dataset.yaml"

    report = {"model": str(model_path), "splits": {}}
    for split in ["test", "val"]:
        metrics = model.val(data=str(data_yaml), split=split)
        print(f"\n  {split}:")
        print(f"    mAP50: {metrics.box.map50:.4f}")
        print(f"    mAP50-95: {metrics.box.map:.4f}")
        print(f"    Precision: {metrics.box.mp:.4f}")
        print(f"    Recall: {metrics.box.mr:.4f}")
        report["splits"][split] = {
            "map50": metrics.box.map50,
            "map50_95": metrics.box.map,
            "precision": metrics.box.mp,
            "recall": metrics.box.mr,
        }

    saved = save_result("detector", report)
    print(f"\n  Report: {saved}")

if __name__ == "__main__":
    main()

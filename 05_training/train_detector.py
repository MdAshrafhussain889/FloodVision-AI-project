import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.seeding import set_seed

def main():
    parser = argparse.ArgumentParser(description="Train person detector")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--arch", type=str, default="yolo11m", choices=["yolo11m", "yolo11n"],
                        help="YOLO variant (yolo11m=baseline, yolo11n=baseline variant)")
    parser.add_argument("--tag", type=str, default="", help="Optional output tag for baseline runs")
    args = parser.parse_args()
    set_seed(args.seed)

    print(f"Training detector ({args.arch})...")

    data_yaml = PROCESSED_DIR / "monpara" / "dataset.yaml"
    if not data_yaml.exists():
        data_yaml.parent.mkdir(parents=True, exist_ok=True)
        # No `path:` field — ultralytics resolves the dataset root as the
        # parent of this yaml file, keeping the config machine-independent.
        data_yaml.write_text("""train: train/images
val: val/images
test: test/images
nc: 1
names: ['person']
""")

    model = YOLO(f"{args.arch}.pt")

    run_name = args.tag or args.arch
    model.train(
        data=str(data_yaml),
        epochs=200,
        imgsz=640,
        batch=16,
        lr0=1e-4,
        lrf=1e-5,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3,
        cos_lr=True,
        optimizer="AdamW",
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        device="cuda" if __import__("torch").cuda.is_available() else "cpu",
        project=str(MODELS_DIR / "detector"),
        name=f"{run_name}_v2",
        exist_ok=True,
        pretrained=True,
        patience=30,
        seed=args.seed,
        save=True,
        verbose=True,
    )

    val_metrics = model.val(data=str(data_yaml))
    print(f"\n  Final mAP50: {val_metrics.box.map50:.4f}")
    print(f"  Final mAP50-95: {val_metrics.box.map:.4f}")

if __name__ == "__main__":
    main()

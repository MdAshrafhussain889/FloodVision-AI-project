from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.transforms import get_segmentation_transforms
from utils.datasets import SegmentationDataset
from utils.metrics import evaluate_segmenter
from utils.results import save_result

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(path):
    model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()
    return model

def main():
    print("Evaluating segmenter...")
    model_path = MODELS_DIR / "segmenter_best.pth"
    if not model_path.exists():
        print("  No trained model found.")
        return

    model = load_model(model_path)
    _, val_transform = get_segmentation_transforms()

    report = {"model": str(model_path), "splits": {}}
    for split in ["test", "val"]:
        dataset = SegmentationDataset([PROCESSED_DIR / "floodnet" / split], val_transform)
        if len(dataset) == 0:
            continue
        loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, persistent_workers=True)
        metrics = evaluate_segmenter(model, loader, DEVICE)
        print(f"\n  {split}:")
        print(f"    IoU: {metrics['mean_iou']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall: {metrics['recall']:.4f}")
        print(f"    F1: {metrics['f1']:.4f}")
        report["splits"][split] = {k: metrics[k] for k in ("mean_iou", "precision", "recall", "f1", "samples")}

    saved = save_result("segmenter", report)
    print(f"\n  Report: {saved}")

if __name__ == "__main__":
    main()

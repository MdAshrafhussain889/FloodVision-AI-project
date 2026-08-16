from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_v2_s

from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.transforms import get_classifier_transforms
from utils.metrics import evaluate_classifier
from utils.results import save_result

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(path):
    model = efficientnet_v2_s(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()
    return model

def main():
    print("Evaluating classifier...")
    model_path = MODELS_DIR / "classifier_best.pth"
    if not model_path.exists():
        print("  No trained model found.")
        return

    model = load_model(model_path)
    _, val_transform = get_classifier_transforms()

    report = {"model": str(model_path), "splits": {}}
    for split in ["test", "val"]:
        dataset = ImageFolder(str(PROCESSED_DIR / "medic" / split), transform=val_transform)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, persistent_workers=True)
        metrics = evaluate_classifier(model, loader, DEVICE)
        print(f"\n  {split}:")
        print(f"    Macro-F1: {metrics['macro_f1']:.4f}   (majority-class F1: {metrics['f1']:.4f})")
        print(f"    AUC: {metrics['auc']:.4f}")
        for cls_name, cls_idx in sorted(dataset.class_to_idx.items(), key=lambda kv: kv[1]):
            m = metrics["per_class"][cls_idx]
            print(f"    {cls_name} ({cls_idx}): P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}")
        print(f"    Confusion matrix: {metrics['confusion_matrix']}")
        report["splits"][split] = {
            "macro_f1": metrics["macro_f1"],
            "majority_f1": metrics["f1"],
            "auc": metrics["auc"],
            "per_class": metrics["per_class"],
            "confusion_matrix": metrics["confusion_matrix"],
        }

    saved = save_result("classifier", report)
    print(f"\n  Report: {saved}")

if __name__ == "__main__":
    main()

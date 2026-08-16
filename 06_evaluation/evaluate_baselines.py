"""Phase 3: evaluate all trained baseline variants on held-out splits.

Reports a side-by-side table of the deployed models vs the architecture
baselines so the paper can quote mean/std comparisons. Results are appended to
results/baselines_<timestamp>.json via utils.results.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import numpy as np

from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.transforms import get_classifier_transforms, get_segmentation_transforms
from utils.datasets import SegmentationDataset
from utils.metrics import evaluate_classifier, evaluate_segmenter
from utils.results import save_result

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSIFIERS = {
    "efv2s (canonical)": MODELS_DIR / "classifier_best.pth",
    "efv2s s2024": MODELS_DIR / "classifier_efv2s_s2024_best.pth",
    "resnet18 s42": MODELS_DIR / "classifier_resnet18_s42_best.pth",
}

SEGMENTERS = {
    "unet-efb4 (canonical)": MODELS_DIR / "segmenter_best.pth",
    "deeplab-r50 s42": MODELS_DIR / "segmenter_deeplab-r50_s42_best.pth",
}


def make_classifier(path):
    import torchvision
    is_resnet = "resnet18" in path.name
    if is_resnet:
        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    else:
        from torchvision.models import efficientnet_v2_s
        model = efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def make_segmenter(path):
    import segmentation_models_pytorch as smp
    arch = "deeplab-r50" in path.name
    if arch:
        model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1)
    else:
        model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def main():
    report = {"classifiers": {}, "segmenters": {}}
    _, val_transform = get_classifier_transforms()

    for name, path in CLASSIFIERS.items():
        if not path.exists():
            print(f"  skip classifier {name}: missing")
            continue
        model = make_classifier(path)
        for split in ["test", "val"]:
            dataset = ImageFolder(str(PROCESSED_DIR / "medic" / split), transform=val_transform)
            loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, persistent_workers=True)
            m = evaluate_classifier(model, loader, DEVICE)
            report["classifiers"].setdefault(name, {})[split] = {
                "macro_f1": round(m["macro_f1"], 4),
                "majority_f1": round(m["f1"], 4),
                "auc": round(m["auc"], 4),
            }
            print(f"  cls {name:22s} {split}: macroF1={m['macro_f1']:.4f} majF1={m['f1']:.4f} auc={m['auc']:.4f}")

    _, val_transform = get_segmentation_transforms()
    for name, path in SEGMENTERS.items():
        if not path.exists():
            print(f"  skip segmenter {name}: missing")
            continue
        model = make_segmenter(path)
        for split in ["test", "val"]:
            dataset = SegmentationDataset([PROCESSED_DIR / "floodnet" / split], val_transform)
            loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, persistent_workers=True)
            m = evaluate_segmenter(model, loader, DEVICE)
            report["segmenters"].setdefault(name, {})[split] = {
                "iou": round(m["mean_iou"], 4),
                "f1": round(m["f1"], 4),
            }
            print(f"  seg {name:22s} {split}: IoU={m['mean_iou']:.4f} F1={m['f1']:.4f}")

    saved = save_result("baselines", report)
    print(f"\n  Report: {saved}")


if __name__ == "__main__":
    main()

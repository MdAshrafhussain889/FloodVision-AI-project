from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_v2_s
import numpy as np

from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.transforms import get_classifier_transforms, get_segmentation_transforms
from utils.datasets import SegmentationDataset
from utils.metrics import evaluate_segmenter
from utils.results import save_result

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

report = {"mean_flood_prob": None, "segmenter_iou": None, "detector_avg_per_image": None}

def eval_classifier_cross_domain():
    print("\n  Cross-domain: Classifier MEDIC->FloodNet")
    model_path = MODELS_DIR / "classifier_best.pth"
    if not model_path.exists():
        print("    No classifier model")
        return

    model = efficientnet_v2_s(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE).eval()

    _, val_transform = get_classifier_transforms()
    dataset = ImageFolder(str(PROCESSED_DIR / "floodnet" / "train"), transform=val_transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4, persistent_workers=True)

    all_probs = []
    with torch.no_grad():
        for images, _ in loader:
            outputs = model(images.to(DEVICE))
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs[:, 0].cpu())
    probs = torch.cat(all_probs).numpy()
    mean_prob = float(probs.mean())
    report["mean_flood_prob"] = round(mean_prob, 4)
    print(f"    Mean p(flood) on FloodNet: {mean_prob:.4f}")

def eval_segmenter_cross_domain():
    print("\n  Cross-domain: Segmenter WorldFloods->FloodNet")
    model_path = MODELS_DIR / "segmenter_best.pth"
    if not model_path.exists():
        print("    No segmenter model")
        return

    import segmentation_models_pytorch as smp
    model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE).eval()

    _, val_transform = get_segmentation_transforms()
    dataset = SegmentationDataset([PROCESSED_DIR / "floodnet" / "test"], val_transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, persistent_workers=True)

    metrics = evaluate_segmenter(model, loader, DEVICE)
    report["segmenter_iou"] = round(metrics["mean_iou"], 4)
    print(f"    Mean IoU on FloodNet: {metrics['mean_iou']:.4f} "
          f"(n={metrics['samples']}, skipped_empty={metrics['skipped_empty_masks']})")

def eval_detector_cross_domain():
    print("\n  Cross-domain: Detector Monpara->FloodNet")
    model_path = MODELS_DIR / "detector" / "yolo11m_monpara_v2" / "weights" / "best.pt"
    if not model_path.exists():
        print("    No detector model")
        return

    from ultralytics import YOLO
    model = YOLO(str(model_path))

    fn_dir = PROCESSED_DIR / "floodnet"
    if not fn_dir.exists():
        print("    No FloodNet data")
        return

    results = model(str(fn_dir / "test" / "images"))
    det_counts = [len(r.boxes) for r in results]
    avg = float(np.mean(det_counts)) if det_counts else 0
    report["detector_avg_per_image"] = round(avg, 4)
    print(f"    Avg detections/image on FloodNet: {avg:.2f}")

def main():
    print("Cross-domain evaluation:")
    eval_classifier_cross_domain()
    eval_segmenter_cross_domain()
    eval_detector_cross_domain()
    saved = save_result("cross_domain", report)
    print(f"\n  Report: {saved}")

if __name__ == "__main__":
    main()

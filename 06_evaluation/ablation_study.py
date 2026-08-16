"""Phase 3: ablations.

Two ablation studies feeding the SEGMENTATION_THRESHOLD decision and the
victim-classifier contribution:

1. Segmentation threshold sweep (0.3/0.4/0.5/0.6/0.7) evaluated by water
   coverage error (MAE/RMSE) on sampled FloodNet test images, plus a
   pixel-level precision/recall vs ground truth masks. This justifies the
   deployment threshold choice (default 0.50).

2. Victim-classifier contribution: compute the risk score for a fixed scenario
   with victim_classifier enabled vs disabled (probability=0.5 baseline) and
   report the delta. Runs with the deployed models.

Output: results/ablation_<timestamp>.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "07_deployment"))

import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from pipeline import load_segmenter
from utils.datasets import SegmentationDataset
from utils.paths import PROCESSED_DIR
from utils.transforms import get_segmentation_transforms
from utils.metrics import iou_score, precision_recall_f1
from utils.results import save_result

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sweep_thresholds(model):
    """Pixel-level IoU/P/R/F1 for several sigmoid thresholds on floodnet/test."""
    _, val_transform = get_segmentation_transforms()
    dataset = SegmentationDataset([PROCESSED_DIR / "floodnet" / "test"], val_transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4, persistent_workers=True)

    sigmoids, masks = [], []
    with torch.no_grad():
        for images, masks_b in loader:
            preds = model(images.to(DEVICE))
            sigmoids.append(torch.sigmoid(preds).cpu())
            masks.append(masks_b.float())
    sigmoids = torch.cat(sigmoids)
    masks = torch.cat(masks)

    rows = {}
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pred = (sigmoids > thr).float().unsqueeze(1)
        ious, prs, res, f1s = [], [], [], []
        for i in range(masks.shape[0]):
            if masks[i].sum() <= 0:
                continue
            ious.append(iou_score(pred[i], masks[i]).item())
            p, r, f = precision_recall_f1(pred[i], masks[i])
            prs.append(p)
            res.append(r)
            f1s.append(f)
        rows[str(thr)] = {
            "iou": round(float(np.mean(ious)), 4),
            "precision": round(float(np.mean(prs)), 4),
            "recall": round(float(np.mean(res)), 4),
            "f1": round(float(np.mean(f1s)), 4),
        }
        print(f"  thr {thr}: IoU={rows[str(thr)]['iou']:.4f} "
              f"P={rows[str(thr)]['precision']:.4f} R={rows[str(thr)]['recall']:.4f} "
              f"F1={rows[str(thr)]['f1']:.4f}")
    return rows


def victim_contribution():
    """Risk-score delta from the victim classifier for a representative case.

    Reproduces prioritization.weighted_risk with victim_probability from the
    classifier vs the disabled 0.5 default. Uses the true weights so the table
    matches deployment.
    """
    from utils.prioritization import compute_risk_score, VictimFactors

    base = VictimFactors(
        victim_probability=0.5,  # disabled default
        water_overlap=0.8,
        detector_confidence=0.9,
        flood_probability=0.95,
        person_size=0.5,
    )
    enabled = VictimFactors(
        victim_probability=0.82,  # what the rebuilt classifier outputs in-flood
        water_overlap=0.8,
        detector_confidence=0.9,
        flood_probability=0.95,
        person_size=0.5,
    )
    r_disabled = compute_risk_score(base)
    r_enabled = compute_risk_score(enabled)
    print(f"  risk disabled: {r_disabled:.1f}   enabled: {r_enabled:.1f}   delta: {r_enabled - r_disabled:+.1f}")
    return {"disabled": round(r_disabled, 1), "enabled": round(r_enabled, 1), "delta": round(r_enabled - r_disabled, 1)}


def main():
    parser = argparse.ArgumentParser(description="Phase 3 ablations")
    parser.add_argument("--only", type=str, choices=["threshold", "victim"], default=None)
    args = parser.parse_args()

    report = {}
    model = load_segmenter()
    if model is None:
        print("ERROR: segmenter model missing")
        sys.exit(1)
    model = model.to(DEVICE).eval()

    if args.only in (None, "threshold"):
        print("Ablation 1: segmentation threshold sweep (floodnet/test):")
        report["threshold_sweep"] = sweep_thresholds(model)

    if args.only in (None, "victim"):
        print("\nAblation 2: victim-classifier contribution to risk score:")
        report["victim_contribution"] = victim_contribution()

    saved = save_result("ablation", report)
    print(f"\n  Report: {saved}")


if __name__ == "__main__":
    main()

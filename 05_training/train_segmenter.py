import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, Subset
import segmentation_models_pytorch as smp
import numpy as np
from PIL import Image

from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.transforms import get_segmentation_transforms
from utils.datasets import SegmentationDataset
from utils.metrics import DiceBCELoss, evaluate_segmenter
from utils.seeding import set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
LR = 1e-4
EPOCHS = 80
PATIENCE = 15

ARCHITECTURES = {
    "unet-efb4": lambda: smp.Unet(encoder_name="efficientnet-b4", encoder_weights="imagenet", in_channels=3, classes=1),
    "deeplab-r50": lambda: smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet", in_channels=3, classes=1),
}


def filter_nonempty_masks(dataset):
    """Keep only samples where the mask has at least one water pixel (>0)."""
    valid_indices = []
    for i in range(len(dataset)):
        mask_path = dataset.pairs[i][1]
        mask = np.array(Image.open(mask_path).convert("L"))
        if mask.max() > 0:
            valid_indices.append(i)
    return Subset(dataset, valid_indices)


def main():
    parser = argparse.ArgumentParser(description="Train water segmenter")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--arch", type=str, default="unet-efb4", choices=sorted(ARCHITECTURES),
                        help="Architecture (unet-efb4=baseline, deeplab-r50=baseline variant)")
    parser.add_argument("--tag", type=str, default="", help="Optional output tag for baseline runs")
    args = parser.parse_args()
    set_seed(args.seed)

    print(f"Training segmenter ({args.arch})...")

    train_transform, val_transform = get_segmentation_transforms()

    train_dataset = SegmentationDataset([
        PROCESSED_DIR / "sen1floods11" / "train",
        PROCESSED_DIR / "floodnet" / "train",
    ], train_transform)
    print(f"  Raw train samples: {len(train_dataset)}")

    train_dataset = filter_nonempty_masks(train_dataset)
    print(f"  After removing empty masks: {len(train_dataset)}")

    # Validation split: sen1floods11/val, held out from training. The test
    # splits (floodnet/test) are ONLY scored at the end via evaluate_segmenter,
    # never used for early stopping.
    val_dataset = SegmentationDataset([
        PROCESSED_DIR / "sen1floods11" / "val",
    ], val_transform)
    print(f"  Val samples: {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("  No training data found. Run preprocessing first.")
        return

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True) if len(val_dataset) > 0 else None

    model = ARCHITECTURES[args.arch]()
    model = model.to(DEVICE)

    criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_iou = 0
    patience_counter = 0
    for epoch in range(EPOCHS):
        model.train()
        for images, masks in train_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE).float().unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if val_loader:
            metrics = evaluate_segmenter(model, val_loader, DEVICE)
            print(f"  Epoch {epoch+1:2d}: IoU={metrics['mean_iou']:.4f}")

            if metrics["mean_iou"] > best_iou:
                best_iou = metrics["mean_iou"]
                patience_counter = 0
                if args.tag or args.arch != "unet-efb4":
                    out_name = f"segmenter_{args.arch}_{args.tag or 'baseline'}_best.pth"
                else:
                    out_name = "segmenter_best.pth"
                torch.save(model.state_dict(), MODELS_DIR / out_name)
                print(f"    -> saved {out_name}")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        else:
            if epoch % 10 == 0:
                torch.save(model.state_dict(), MODELS_DIR / f"segmenter_epoch{epoch}.pth")
                print(f"  Checkpoint saved")

    print(f"  Best IoU: {best_iou:.4f}")

if __name__ == "__main__":
    main()

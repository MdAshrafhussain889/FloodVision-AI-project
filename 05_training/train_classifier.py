import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

from utils.paths import PROCESSED_DIR, MODELS_DIR
from utils.transforms import get_classifier_transforms, get_class_weight
from utils.metrics import FocalLoss, evaluate_classifier
from utils.seeding import set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 50
PATIENCE = 10

def main():
    parser = argparse.ArgumentParser(description="Train flood classifier")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    set_seed(args.seed)

    print("Training classifier...")
    data_dir = PROCESSED_DIR / "medic"

    train_transform, val_transform = get_classifier_transforms()
    train_dataset = ImageFolder(str(data_dir / "train"), transform=train_transform)
    val_dataset = ImageFolder(str(data_dir / "val"), transform=val_transform)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)

    model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    model = model.to(DEVICE)

    labels = [label for _, label in train_dataset.samples]
    class_weight = get_class_weight(labels).to(DEVICE)
    criterion = FocalLoss(alpha=0.25, gamma=2.0, weight=class_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1 = 0
    patience_counter = 0
    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        metrics = evaluate_classifier(model, val_loader, DEVICE)
        print(f"  Epoch {epoch+1:2d}: F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            patience_counter = 0
            torch.save(model.state_dict(), MODELS_DIR / "classifier_best.pth")
            print("    -> saved")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    print(f"  Best F1: {best_f1:.4f}")

if __name__ == "__main__":
    main()

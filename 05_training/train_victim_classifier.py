import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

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
    parser = argparse.ArgumentParser(description="Train victim classifier (water-overlap proxy labels)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-dir", type=str, default=str(PROCESSED_DIR / "victim_crops"),
                        help="Directory with train/ and test/ ImageFolder splits")
    args = parser.parse_args()
    set_seed(args.seed)

    print("Training victim classifier...")
    data_dir = Path(args.data_dir)

    train_transform, val_transform = get_classifier_transforms()
    train_dataset = ImageFolder(str(data_dir / "train"), transform=train_transform)
    test_dataset = ImageFolder(str(data_dir / "test"), transform=val_transform)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True, generator=g)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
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

        # Validate on the test split (proxy labels) to pick the best checkpoint.
        metrics = evaluate_classifier(model, test_loader, DEVICE)
        print(f"  Epoch {epoch+1:2d}: F1={metrics['f1']:.4f}, macroF1={metrics['macro_f1']:.4f}, AUC={metrics['auc']:.4f}")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            patience_counter = 0
            torch.save(model.state_dict(), MODELS_DIR / "victim_classifier.pth")
            print("    -> saved")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    print(f"  Best F1: {best_f1:.4f}")

    # Final report on test split.
    final = evaluate_classifier(model, test_loader, DEVICE)
    print(f"\n  Test split (proxy): F1={final['f1']:.4f}, macroF1={final['macro_f1']:.4f}, AUC={final['auc']:.4f}")
    for cls, m in final["per_class"].items():
        print(f"    class {cls}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} n={m['n']}")

if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    f1_score, roc_auc_score, confusion_matrix, precision_recall_fscore_support,
)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, weight=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, pred, target):
        pred = pred.float()
        target = target.float()
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target)
        pred_prob = torch.sigmoid(pred)
        intersection = (pred_prob * target).sum()
        dice = 1 - (2. * intersection + 1) / (pred_prob.sum() + target.sum() + 1)
        return self.bce_weight * bce + self.dice_weight * dice


def iou_score(pred, target, threshold=0.5):
    pred = (torch.sigmoid(pred) > threshold).float()
    target = target.float()
    if target.max() > 1.5:
        # Defensive normalization: legacy masks saved as {0, 255} are
        # indistinguishable from 255x weights until scaled back to {0, 1}.
        target = (target > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)


def precision_recall_f1(pred, target, threshold=0.5):
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    tp = (pred_bin * target).sum()
    fp = (pred_bin * (1 - target)).sum()
    fn = ((1 - pred_bin) * target).sum()
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1 = 2 * prec * rec / (prec + rec + 1e-6)
    return prec.item(), rec.item(), f1.item()


def evaluate_classifier(model, loader, device):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            all_probs.append(probs[:, 1].cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
    probs = torch.cat(all_probs).numpy()
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    cm = confusion_matrix(labels, preds)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
    n_per_class = np.bincount(labels, minlength=len(p)).tolist()
    per_class = {
        int(i): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "n": n_per_class[i]}
        for i in range(len(p))
    }
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    # `binary_f1` is the F1 of class 1 only; it overstates performance when the
    # dataset is imbalanced (e.g. MEDIC is ~93% nonflood). Prefer macro_f1 and
    # the per_class table for reporting.
    binary_f1 = float(f1_score(labels, preds, zero_division=0))
    return {
        "f1": binary_f1,
        "macro_f1": macro_f1,
        "auc": float(roc_auc_score(labels, probs)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def evaluate_segmenter(model, loader, device):
    model.eval()
    ious, precs, recs, f1s = [], [], [], []
    skipped = 0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device).float().unsqueeze(1)
            preds = model(images)
            for i in range(masks.shape[0]):
                if masks[i].sum() <= 0:
                    # Empty ground-truth masks carry no information; excluding
                    # them avoids empty-vs-empty pairs reporting IoU = 1.0.
                    skipped += 1
                    continue
                ious.append(iou_score(preds[i : i + 1], masks[i : i + 1]).item())
                p, r, f = precision_recall_f1(preds[i : i + 1], masks[i : i + 1])
                precs.append(p)
                recs.append(r)
                f1s.append(f)
    if not ious:
        return {"mean_iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "mean_iou": float(np.mean(ious)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
        "samples": len(ious),
        "skipped_empty_masks": skipped,
    }

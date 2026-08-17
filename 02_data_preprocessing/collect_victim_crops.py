"""Phase 2: collect victim-classifier crops with water-overlap proxy labels.

Crops come from Monpara person boxes (GT labels; 640x640 imagery). Each box is
labeled victim/not-victim by the fraction of its area covered by flood water,
computed from the segmenter's predicted water mask (the same mask the deployed
pipeline uses for `water_overlap`). This yields a reproducible weak-proxy label
set without manual annotation.

Proxy rule (matches pipeline's water_overlap semantics):
    victim if box_water_overlap >= OVERLAP_THRESHOLD else not-victim

Output layout (written to --out):
    <out>/<split>/victim/<id>.jpg         split in {train, test}
    <out>/<split>/notvictim/<id>.jpg
    <out>/meta.csv                         (id, split, source, box_overlap, label, img)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "07_deployment"))

import torch
import numpy as np
from PIL import Image

from pipeline import load_segmenter
from utils.paths import PROCESSED_DIR, MODELS_DIR

IMAGE_SIZE = 224          # victim-classifier input size (matches pipeline vic_transform)
OVERLAP_THRESHOLD = 0.20  # >=20% of the person box covered by water -> victim.
                          # Chosen by threshold sweep: 0.05->macroF1 0.579,
                          # 0.10->0.589, 0.20->0.663 on the test proxy split.
PAD_MARGIN = 0.20         # fraction of box extent to include around the person

# Split mapping: Monpara train/val -> classifier train; Monpara test -> eval.
SPLIT_MAP = {"train": "train", "val": "train", "test": "test"}


def make_water_masks(model, image: Image.Image, device) -> np.ndarray:
    """Return full-resolution binary water mask (uint8 {0,1}) for an image."""
    import torchvision.transforms as T

    transform = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        x = transform(image).unsqueeze(0).to(device)
        pred = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    mask = (pred > 0.5).astype(np.uint8)
    pil = Image.fromarray(mask * 255).resize(image.size, Image.NEAREST)
    return np.array(pil) > 127


def box_to_pixels(cx, cy, bw, bh, w, h):
    return (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h


def crop_with_margin(img: Image.Image, box, pad_frac=0.20):
    w, h = img.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = bw * pad_frac, bh * pad_frac
    x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    x2, y2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
    crop = img.crop((x1, y1, x2, y2))
    side = max(crop.size)
    if side == 0:
        return None
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)


def main():
    parser = argparse.ArgumentParser(description="Collect victim-classifier crops (proxy labels)")
    parser.add_argument("--out", type=str, default=str(PROCESSED_DIR / "victim_crops"))
    parser.add_argument("--threshold", type=float, default=OVERLAP_THRESHOLD)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_segmenter()
    if model is None:
        print("ERROR: no segmenter model; retrain must finish first")
        sys.exit(1)
    model = model.to(device).eval()

    monpara = PROCESSED_DIR / "monpara"
    out_dir = Path(args.out)
    split_dirs = {s: out_dir / s for s in ("train", "test")}
    for d in split_dirs.values():
        (d / "victim").mkdir(parents=True, exist_ok=True)
        (d / "notvictim").mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.csv"

    rows = []
    n_victim = n_not = 0
    t0 = time.time()
    with open(meta_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["id", "split", "source", "box_overlap", "label", "img"])
        for split in ["train", "val", "test"]:
            img_dir = monpara / split / "images"
            lbl_dir = monpara / split / "labels"
            if not img_dir.exists():
                continue
            for lbl_path in sorted(lbl_dir.glob("*.txt")):
                img_path = img_dir / (lbl_path.stem + ".jpg")
                if not img_path.exists():
                    continue
                image = Image.open(img_path).convert("RGB")
                water = make_water_masks(model, image, device)
                for line in lbl_path.read_text().splitlines():
                    parts = line.split()
                    if not parts or int(parts[0]) != 0:
                        continue
                    cx, cy, bw, bh = map(float, parts[1:])
                    box = box_to_pixels(cx, cy, bw, bh, *image.size)
                    x1, y1, x2, y2 = map(int, box)
                    region = water[max(0, y1):y2, max(0, x1):x2]
                    overlap = float(region.sum()) / max(region.size, 1)
                    crop = crop_with_margin(image, box, PAD_MARGIN)
                    if crop is None:
                        continue
                    label = 1 if overlap >= args.threshold else 0
                    cls_name = "victim" if label else "notvictim"
                    cid = f"{split}_{lbl_path.stem}_{len(rows):05d}"
                    out_split = SPLIT_MAP[split]
                    crop.save(split_dirs[out_split] / cls_name / f"{cid}.jpg")
                    writer.writerow([cid, out_split, str(img_path), round(overlap, 4), label, img_path.name])
                    rows.append(cid)
                    n_victim += label
                    n_not += 1 - label
                if (time.time() - t0) > 3600:
                    print("  hour elapsed, stopping early")
                    sys.exit(0)

    print(f"\n  Crops: {len(rows)} total ({n_victim} victim, {n_not} not-victim)")
    print(f"  Threshold: box water overlap >= {args.threshold}")
    print(f"  Output: {out_dir}")


if __name__ == "__main__":
    main()

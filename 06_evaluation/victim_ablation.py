"""Phase 3: victim-classifier ON vs OFF ablation on the Monpara test split.

Monpara is used instead of FloodNet because the person detector finds
~3 detections/image on Monpara vs ~0.03 on FloodNet. Runs the shared pipeline
twice per image — victim classifier enabled vs disabled (victim_probability
fixed at the 0.5 fallback) — and reports how often the priority decision
changes, the mean risk delta, and whether each change agrees with the
segmenter-predicted water overlap (the same proxy used to train the labels).

Output: results/victim_ablation_<timestamp>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "07_deployment"))

import numpy as np
from PIL import Image

import pipeline as P
from utils.paths import PROCESSED_DIR
from utils.results import save_result


def gt_water_coverage(mask_path: Path) -> float:
    mask = np.array(Image.open(mask_path).convert("L"))
    return float((mask > 127.5).sum()) / mask.size * 100.0


def run_once(image, victim_classifier):
    return P.run_pipeline(
        image,
        classifier=P.load_classifier(),
        segmenter=P.load_segmenter(),
        detector=P.load_detector(),
        victim_classifier=victim_classifier,
    )


def main():
    parser = argparse.ArgumentParser(description="Victim-classifier ON/OFF ablation")
    parser.add_argument("--images-dir", type=str, default=str(PROCESSED_DIR / "monpara" / "test" / "images"))
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Patch the victim classifier OFF by replacing with a fixed-probability stub.
    class OffVictim:
        def __call__(self, x):
            return torch.softmax(torch.tensor([0.5, 0.5]).repeat(x.shape[0], 1).to(x.device), dim=1)

    import torch

    vic_on = P.load_victim_classifier()

    rows = []
    images_dir = Path(args.images_dir)
    images = sorted(images_dir.glob("*.jpg"))
    rng = np.random.default_rng(args.seed)
    sampled = rng.choice(images, size=min(args.max_images, len(images)), replace=False)

    # Silence per-image YOLO progress output.
    import warnings
    warnings.filterwarnings("ignore")

    for idx, img_path in enumerate(sampled):
        stem = img_path.stem
        image = Image.open(img_path).convert("RGB")
        r_on = run_once(image, vic_on)
        r_off = run_once(image, OffVictim())
        if "error" in r_on or "error" in r_off:
            continue
        # Non-flood frames short-circuit the pipeline (no detection/prioritization).
        if "prioritization" not in r_on:
            continue
        on_scores = {tuple(p["bbox"]): p for p in r_on["prioritization"]["ranked_persons"]}
        off_scores = {tuple(p["bbox"]): p for p in r_off["prioritization"]["ranked_persons"]}
        # Water reference: the segmenter's per-box water_overlap (the proxy the
        # victim labels were built from). Monpara has no human water masks.
        for bbox, p in on_scores.items():
            po = off_scores.get(bbox)
            water = p.get("water_overlap", 0.0)
            rows.append({
                "image": stem,
                "bbox": list(bbox),
                "water_overlap": water,
                "risk_on": p["risk_score"],
                "risk_off": po["risk_score"] if po else p["risk_score"],
                "priority_on": p["priority"],
                "priority_off": po["priority"] if po else p["priority"],
            })

    if not rows:
        print("  no persons detected; nothing to ablate")
        return

    changed = sum(1 for r in rows if r["priority_on"] != r["priority_off"])
    risk_deltas = [r["risk_on"] - r["risk_off"] for r in rows]
    # An upgrade (risk_on > risk_off) is correct when the box has water; a
    # downgrade is correct when the box is dry (matching the proxy definition).
    upgrade_correct = 0
    upgrade_total = 0
    downgrade_correct = 0
    downgrade_total = 0
    for r, d in zip(rows, risk_deltas):
        if d > 0:
            upgrade_total += 1
            upgrade_correct += int((r["water_overlap"] or 0) >= 0.2)
        elif d < 0:
            downgrade_total += 1
            downgrade_correct += int((r["water_overlap"] or 0) < 0.2)

    print(f"\n  Victim-classifier ON vs OFF on {len(rows)} detections ({len(sampled)} images):")
    print(f"    Priority decisions changed: {changed}/{len(rows)} ({100*changed/len(rows):.1f}%)")
    print(f"    Mean risk delta: {np.mean(risk_deltas):+.2f}  (median {np.median(risk_deltas):+.2f})")
    if upgrade_total:
        print(f"    Risk upgrades: {upgrade_total} ({upgrade_correct} agree with water proxy = {100*upgrade_correct/upgrade_total:.0f}%)")
    if downgrade_total:
        print(f"    Risk downgrades: {downgrade_total} ({downgrade_correct} agree with dry proxy = {100*downgrade_correct/downgrade_total:.0f}%)")

    report = {
        "images_dir": str(args.images_dir),
        "max_images": args.max_images,
        "seed": args.seed,
        "detections": len(rows),
        "changed_priority": changed,
        "changed_pct": round(100 * changed / len(rows), 2),
        "mean_risk_delta": round(float(np.mean(risk_deltas)), 2),
        "median_risk_delta": round(float(np.median(risk_deltas)), 2),
        "upgrades": {"n": upgrade_total, "proxy_agree": upgrade_correct},
        "downgrades": {"n": downgrade_total, "proxy_agree": downgrade_correct},
        "details": rows,
    }
    saved = save_result("victim_ablation", report)
    print(f"  Report: {saved}")


if __name__ == "__main__":
    main()

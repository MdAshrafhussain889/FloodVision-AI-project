"""End-to-end system evaluation.

Runs the full shared inference pipeline (07_deployment/pipeline.run_pipeline) on
a sampled subset of the FloodNet test split and compares the predicted
`water_coverage_pct` against the ground-truth water coverage from the processed
masks. Replaces ad-hoc manual checks with a reproducible coverage metric.

Output: prints per-image and aggregate stats, and writes a JSON report to
results/end_to_end_<timestamp>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "07_deployment"))

import numpy as np
from PIL import Image

from pipeline import (
    run_pipeline,
    load_classifier, load_segmenter, load_detector, load_victim_classifier,
)
from utils.paths import PROCESSED_DIR


def gt_water_coverage(mask_path: Path) -> float:
    mask = np.array(Image.open(mask_path).convert("L"))
    total = mask.size
    if total == 0:
        return 0.0
    return float((mask > 127.5).sum()) / total * 100.0


def main():
    parser = argparse.ArgumentParser(description="End-to-end system evaluation on FloodNet test")
    parser.add_argument("--max-images", type=int, default=100, help="Max images to sample")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument("--out-dir", type=str, default=str(_ROOT / "results"))
    args = parser.parse_args()

    models = {
        "classifier": load_classifier(),
        "segmenter": load_segmenter(),
        "detector": load_detector(),
        "victim_classifier": load_victim_classifier(),
    }
    missing = [k for k, v in models.items() if v is None]
    if missing:
        print(f"ERROR: missing models: {missing}")
        sys.exit(1)

    test_dir = PROCESSED_DIR / "floodnet" / "test"
    images = sorted((test_dir / "images").glob("*.jpg"))
    if not images:
        print("ERROR: no FloodNet test images found")
        sys.exit(1)

    rng = np.random.default_rng(args.seed)
    sampled = rng.choice(images, size=min(args.max_images, len(images)), replace=False)

    rows = []
    errors = 0
    for img_path in sampled:
        stem = img_path.stem
        mask_path = test_dir / "masks" / f"{stem}.png"
        try:
            image = Image.open(img_path).convert("RGB")
            t0 = time.time()
            result = run_pipeline(image, **models)
            elapsed_ms = (time.time() - t0) * 1000
        except Exception as e:
            print(f"  ERROR {stem}: {e}")
            errors += 1
            continue

        if "error" in result:
            print(f"  ERROR {stem}: {result['error']}")
            errors += 1
            continue

        gt = gt_water_coverage(mask_path) if mask_path.exists() else None
        predicted = result["segmentation"]["water_coverage_pct"] if "segmentation" in result else 0.0
        rows.append({
            "image": stem,
            "is_flood": result["classification"]["is_flood"],
            "flood_probability": result["classification"]["flood_probability"],
            "predicted_coverage_pct": predicted,
            "gt_coverage_pct": gt,
            "time_ms": round(elapsed_ms, 1),
        })

    # Coverage error: only images that passed the flood gate get a segmentation,
    # so GT coverage of 0 (non-flood) is still comparable against predicted 0.
    cov_pred = np.array([r["predicted_coverage_pct"] for r in rows], dtype=float)
    cov_gt = np.array(
        [r["gt_coverage_pct"] if r["gt_coverage_pct"] is not None else 0.0 for r in rows],
        dtype=float,
    )
    diff = cov_pred - cov_gt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    n_flood_gated = sum(1 for r in rows if r["is_flood"])
    flooded_gt = sum(1 for r in rows if (r["gt_coverage_pct"] or 0.0) > 1.0)
    print(f"\n  End-to-end on {len(rows)} FloodNet test images (sampled, seed={args.seed}):")
    print(f"    Coverage MAE : {mae:.2f} pp")
    print(f"    Coverage RMSE: {rmse:.2f} pp")
    print(f"    Flood-gated images: {n_flood_gated}/{len(rows)}")
    print(f"    GT-flooded images (>1% water): {flooded_gt}/{len(rows)}")
    print(f"    Errors: {errors}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"end_to_end_{int(time.time())}.json"
    report = {
        "max_images": args.max_images,
        "seed": args.seed,
        "n_images": len(rows),
        "n_errors": errors,
        "coverage_mae_pp": mae,
        "coverage_rmse_pp": rmse,
        "n_flood_gated": n_flood_gated,
        "n_gt_flooded": flooded_gt,
        "images": rows,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"  Report written: {out_path}")


if __name__ == "__main__":
    main()

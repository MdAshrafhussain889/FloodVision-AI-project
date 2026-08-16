"""Phase 3: run architecture baselines with N seeds each.

Runs the alternative architectures (and the canonical re-trained models with
multiple seeds) so results can be reported as mean +/- std.

Baseline matrix:
  - Classifier:  efv2s (baseline) vs resnet18
  - Segmenter:   unet-efb4 (baseline) vs deeplab-r50
  - Detector:    yolo11m (baseline) vs yolo11n

Each variant is trained for SEEDS seeds and the best-val models land in
models/ with distinct --tag names (seed-suffixed), so the primary model files
(classifier_best.pth, segmenter_best.pth, yolo11m_monpara_v2) are untouched.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CLASSIFIER_ARCHES = ["efv2s", "resnet18"]
SEGMENTER_ARCHES = ["unet-efb4", "deeplab-r50"]
DETECTOR_ARCHES = ["yolo11m", "yolo11n"]
SEEDS = [42, 2024, 7]


PRIMARY = {
    "classifier": ("efv2s", 42),
    "segmenter": ("unet-efb4", 42),
    "detector": ("yolo11m", 42),
}
DEFAULT_SEED = 42


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"FAILED ({result.returncode}): {' '.join(cmd)}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run Phase 3 baseline matrix")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="Seed values")
    parser.add_argument("--only", type=str, choices=["classifier", "segmenter", "detector"],
                        default=None, help="Only run one model family")
    parser.add_argument("--skip-canonical", action="store_true",
                        help="Skip re-training the deployed model (primary arch at seed 42)")
    args = parser.parse_args()

    for seed in args.seeds:
        if args.only in (None, "classifier"):
            for arch in CLASSIFIER_ARCHES:
                if args.skip_canonical and (arch, seed) == PRIMARY["classifier"]:
                    print(f"\nSkipping canonical classifier ({arch}, seed {seed})")
                    continue
                run(["python3", "05_training/train_classifier.py", "--seed", str(seed),
                     "--arch", arch, "--tag", f"s{seed}"])
        if args.only in (None, "segmenter"):
            for arch in SEGMENTER_ARCHES:
                if args.skip_canonical and (arch, seed) == PRIMARY["segmenter"]:
                    print(f"\nSkipping canonical segmenter ({arch}, seed {seed})")
                    continue
                run(["python3", "05_training/train_segmenter.py", "--seed", str(seed),
                     "--arch", arch, "--tag", f"s{seed}"])
        if args.only in (None, "detector"):
            for arch in DETECTOR_ARCHES:
                if args.skip_canonical and (arch, seed) == PRIMARY["detector"]:
                    print(f"\nSkipping canonical detector ({arch}, seed {seed})")
                    continue
                run(["python3", "05_training/train_detector.py", "--seed", str(seed),
                     "--arch", arch, "--tag", f"s{seed}"])

    print("\nPhase 3 baseline matrix complete.")


if __name__ == "__main__":
    main()

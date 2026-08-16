"""
End-to-end pipeline runner.
Orchestrates: download -> preprocess -> train -> evaluate -> deploy
Usage:
  python run_pipeline.py [stage] [--download]
  
Stages:
  all       : full pipeline
  download  : download datasets only
  preprocess: preprocess all downloaded datasets
  train     : train all models
  evaluate  : evaluate all models
  deploy    : launch FastAPI server
"""
import subprocess, sys, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(cmd, desc=None):
    if desc:
        print(f"\n{'='*60}")
        print(f"  {desc}")
        print(f"{'='*60}")
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"  FAILED (exit code {result.returncode})")
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="Flood victim detection pipeline")
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "download", "preprocess", "train", "evaluate", "deploy"])
    parser.add_argument("--download", action="store_true", help="Download datasets")
    args = parser.parse_args()

    if args.stage in ("all", "download") or args.download:
        run("python3 01_data_collection/download_all.py", "Download datasets")

    if args.stage in ("all", "preprocess"):
        run("python3 02_data_preprocessing/preprocess_medic.py", "Preprocess MEDIC")
        run("python3 02_data_preprocessing/preprocess_floodnet.py", "Preprocess FloodNet")
        run("python3 02_data_preprocessing/preprocess_monpara.py", "Preprocess Monpara")
        run("python3 02_data_preprocessing/preprocess_sen1floods11.py", "Preprocess Sen1Floods11")

    if args.stage in ("all", "train"):
        run("python3 05_training/train_classifier.py", "Train classifier (EfficientNetV2-S)")
        run("python3 05_training/train_segmenter.py", "Train segmenter (UNet + EfficientNet-B4)")
        run("python3 05_training/train_detector.py", "Train detector (YOLO11m)")

    if args.stage in ("all", "evaluate"):
        run("python3 06_evaluation/evaluate_classifier.py", "Evaluate classifier")
        run("python3 06_evaluation/evaluate_segmenter.py", "Evaluate segmenter")
        run("python3 06_evaluation/evaluate_detector.py", "Evaluate detector")
        run("python3 06_evaluation/cross_domain_eval.py", "Cross-domain evaluation")
        run("python3 06_evaluation/evaluate_end_to_end.py", "End-to-end evaluation")

    if args.stage in ("all", "deploy"):
        run("uvicorn 07_deployment.api:app --host 0.0.0.0 --port 5678", "Launch FastAPI server")

    print("\nDone.")

if __name__ == "__main__":
    main()

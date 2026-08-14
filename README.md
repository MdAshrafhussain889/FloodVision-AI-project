# FloodVision AI

**AI-Powered Flood Victim Detection & Rescue Prioritization System**

> **Status:** Research Prototype — Not for operational use
> **Version:** v3.0.0

FloodVision AI processes images through a multi-model computer vision pipeline to detect floods, identify stranded people, and prioritize rescue operations. Pre-trained weights for all four models are included in this repository, so the application runs out of the box — no training or GPU required for inference.

---

## Pipeline

```
input image
  → 1. Flood Classifier (EfficientNet-V2-S)   — is there flood water?
  → 2. Water Segmenter   (UNet + EfficientNet-B4) — which pixels are water?
  → 3. Person Detector   (YOLO11m)             — where are the people?
  → 4. Victim Analyzer   (ResNet-18 + Risk Scoring) — who needs rescue first?
```

Each detected person gets a **risk score** (0–100) and a **priority** (LOW / MEDIUM / HIGH / CRITICAL):

```
Risk = 100 × (0.30·VictimProb + 0.25·WaterOverlap + 0.20·DetectorConf + 0.15·FloodProb + 0.10·PersonSize)
```

---

## Quick Start

**Requirements:** Python 3.9+ (CUDA GPU optional — falls back to CPU), Node.js 18+ only if you want the React SPA.

```bash
# 1. Clone and install Python dependencies
git clone https://github.com/MdAshrafhussain889/FloodVision-AI-project.git
cd FloodVision-AI-project
pip install -r requirements.txt

# 2. (Optional, for React frontend) install the SPA dependencies
cd 07_deployment/floodvision-ui && npm install && cd ../..

# 3a. Streamlit web app  → http://localhost:8501
streamlit run 07_deployment/ui.py

# 3b. OR FastAPI backend → http://localhost:5678/docs
python 07_deployment/api.py

# (Optional) require a Bearer token on the API:
FLOODVISION_API_TOKEN=change-me python 07_deployment/api.py

# 3c. OR React dev server → http://localhost:5173  (proxies /api to the backend on 5678)
cd 07_deployment/floodvision-ui && npm run dev
```

The model weights in `models/` are loaded automatically. If a checkpoint is missing or corrupt, the API logs a warning and continues running (the affected stage is skipped).

**API security** (all optional, env-driven): set `FLOODVISION_API_TOKEN` to require `Authorization: Bearer <token>` on `/api/inference*` (health stays public; when unset the API warns and runs open). `FLOODVISION_CORS_ORIGINS` (comma-separated) overrides the default CORS allow-list, which is limited to the local Streamlit UI. Uploads are capped at 10 MB images / 50 MB videos, images at 50 MP, videos at 1000 frames, and only allow-listed formats are accepted.

---

## Datasets

The full training/evaluation data is **84 GB** and is intentionally **not** stored on GitHub. To reproduce training or evaluation, download and preprocess the datasets on your machine:

```bash
# Download raw datasets (MEDIC, FloodNet, Sen1Floods11, Monpara, AIFloodSense, ...)
python 01_data_collection/download_all.py

# Preprocess each dataset (creates data/processed/<name>/)
python 02_data_preprocessing/preprocess_medic.py
python 02_data_preprocessing/preprocess_floodnet.py
python 02_data_preprocessing/preprocess_sen1floods11.py
python 02_data_preprocessing/preprocess_aifloodsense.py
# ...see docs/ for the full list
```

| Dataset | Content | Use |
|---------|---------|-----|
| MEDIC | 70,714 social-media images | Flood classification |
| FloodNet | 2,343 UAV images | Water segmentation |
| Sen1Floods11 | 446 satellite chips (HandLabeled subset) | Water segmentation |
| Monpara | 501 flood images, 2,072 persons | Person detection |
| AIFloodSense | 470 images, 4-class water masks | Segmentation (aux) |

---

## Training & Evaluation

```bash
# Train the three reproducible models
python 05_training/train_classifier.py
python 05_training/train_segmenter.py
python 05_training/train_detector.py

# Evaluate
python 06_evaluation/evaluate_detector.py
python 06_evaluation/cross_domain_eval.py
```

> Note: the victim classifier (`models/victim_classifier.pth`) has no training script in this repo — its weights are provided as-is for the full pipeline to work. See Known Limitations.

**Cross-domain (models trained on one domain, tested on another, `06_evaluation/cross_domain_eval.py`):** classifier `p(flood)` on FloodNet = 0.13, segmenter IoU on FloodNet = 0.52, detector 0.17 det/img on FloodNet — the segmenter transfers well, the classifier and detector do not (MEDIC/UAV → social/ground-level domain gap).

## Core Models

| Model | Architecture | Task | Best Metric |
|-------|-------------|------|-------------|
| Classifier | EfficientNet-V2-S | Flood classification | F1 ~0.97 / AUC ~0.95 |
| Segmenter | UNet + EfficientNet-B4 | Water segmentation | IoU 0.30 (Sen1) / 0.52 (FloodNet) |
| Detector | YOLO11m | Person detection | mAP50 0.839 |
| Victim Classifier | ResNet-18 | Victim identification | — |

---

## Project Structure

```
01_data_collection/    → Dataset download scripts
02_data_preprocessing/ → Data preparation and cleaning
05_training/           → Model training scripts
06_evaluation/         → Model evaluation and cross-domain testing
07_deployment/         → Streamlit UI (ui.py), FastAPI backend (api.py), floodvision-ui/ SPA
utils/                 → Shared utilities (transforms, metrics, datasets, paths, prioritization)
models/                → Pre-trained weights (committed)
docs/                  → Complete documentation (CHAPTER_01–CHAPTER_22)
runs/                  → YOLO evaluation output (local, not committed)
```

---

## Known Limitations

- **Domain gap:** models perform poorly on domain-shifted imagery (aerial ↔ ground-level)
- **Victim classifier:** weights provided but no training script; labels were derived from segmenter output (circular dependency)
- **Mask normalization:** original segmentation training used `{0,255}` masks instead of `{0,1}` — see `docs/CHAPTER_16_Known_Limitations_and_Risks.md`. The preprocessing pipeline (`utils/transforms.py:43`) and the IoU metric (`utils/metrics.py`) are fixed, and the segmenter was **retrained with corrected masks** (IoU 0.30 on Sen1Floods11 test, 0.52 on FloodNet test, vs ~0.06 before).
- **Classifier F1:** the reported F1 (~0.97) is for the majority (nonflood) class. Flood-class F1 is **~0.78** — see `docs/SENIOR_ML_AUDIT_REPORT.md`.
- **Research prototype:** no Docker, no CI, limited tests

---

## Documentation

Full documentation lives in `docs/` (CHAPTER_01–CHAPTER_22), covering data, models, the risk-scoring engine, deployment, ethical considerations, and an installation guide. Start with `docs/CHAPTER_16_Known_Limitations_and_Risks.md` for an honest picture of current gaps.

## License

Research prototype — see repository for details.

## Citation

If using this project in research, please cite this repository.

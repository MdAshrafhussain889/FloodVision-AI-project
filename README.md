# 🌊 FloodVision AI

> End-to-end AI system for flood detection and victim rescue prioritization from aerial/drone imagery.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![React](https://img.shields.io/badge/Frontend-React%2019-61dafb)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c)

FloodVision AI analyzes a single image through a **7-stage inference pipeline** — flood classification → water segmentation → person detection → water-overlap computation → victim labeling → risk scoring → priority ranking — combining four specialized neural networks with a classical CV fallback to tell rescue teams **who needs help first**.

## 🧠 How It Works

```mermaid
flowchart LR
    A[Input Image] --> B{Flood?<br/>EfficientNet-V2-S}
    B -- No --> X[Not a flood scene]
    B -- Yes --> C[Water Segmentation<br/>U-Net + EfficientNet-B4]
    C --> D[Person Detection<br/>YOLO11m]
    D --> E[Water Overlap<br/>per person bbox]
    E --> F[Victim Classification<br/>ResNet-18]
    F --> G[Risk Scoring 0–100<br/>+ Priority Ranking]
```

**Key design decisions:**

- **Early exit** — non-flood images skip all downstream stages
- **Classical fallback** — if the neural segmenter's sigmoid peaks below 0.15, a blue-dominance + morphological-cleanup detector takes over, so segmentation never fails on out-of-domain imagery
- **Weak supervision** — the victim classifier is trained against *water-overlap proxy labels* instead of hand-labeled victim data
- **Risk engine** — weighted score (water overlap dominant at 0.45, victim floor at 35 pts, interaction bonus) mapped to `CRITICAL ≥ 70 · HIGH ≥ 50 · MEDIUM ≥ 30 · LOW < 30`

## 📊 Results Highlights

| Model | Task | Metric |
|---|---|---|
| EfficientNet-V2-S | Flood classification | **0.88 macro-F1** (test) |
| U-Net (EffNet-B4) | Water segmentation | IoU-based eval — see docs |
| YOLO11m | Person detection | fine-tuned on flood imagery |
| ResNet-18 | Victim classification | validated vs proxy labels |

Full evaluation (ablations, cross-domain tests, threshold sweeps): [`docs/FloodVision_AI_Documentation.md`](docs/FloodVision_AI_Documentation.md)

## 📁 Project Structure

```
├── 01_data_collection/     # Dataset download scripts
├── 02_data_preprocessing/  # Per-dataset preprocessing (FloodNet, MEDIC, Sen1Floods11…)
├── 05_training/            # Training entry points (4 models)
├── 06_evaluation/          # Metrics, ablations, cross-domain eval
├── 07_deployment/          # FastAPI backend (api.py, pipeline.py, config.py)
├── frontend/               # React 19 + Vite + Tailwind web app
├── models/                 # Trained weights (downloaded, not in git)
├── scripts/
│   └── download_weights.py # Pull weights from Hugging Face
├── tests/                  # Pytest suite (pipeline, API, prioritization…)
├── utils/                  # Shared: risk scoring, transforms, datasets, paths
└── run_pipeline.py         # Orchestrator: download → preprocess → train → evaluate → deploy
```

Model weights are hosted on Hugging Face ([`MDHUSAAINASHRAF/floodvision-weights`](https://huggingface.co/MDHUSAAINASHRAF/floodvision-weights)) — too large for git.

## 🚀 Quickstart

### 1. Download model weights (~238 MB)

```bash
pip install huggingface-hub
python scripts/download_weights.py
```

### 2. Run the backend

```bash
pip install -r requirements.txt
cd 07_deployment
uvicorn api:app --host 0.0.0.0 --port 5678
# Health check: http://localhost:5678/api/health
```

### 3. Run the frontend

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (proxies /api → :5678 in dev)
```

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status + which models are loaded |
| `POST` | `/api/inference` | Analyze an image (jpg/png/webp/bmp/tiff ≤ 10 MB) |
| `POST` | `/api/inference/video` | Frame-by-frame video analysis (mp4/mov/avi/mkv/webm ≤ 50 MB) |

Auth: send `Authorization: Bearer <token>` when `FLOODVISION_API_TOKEN` is configured; unset = open dev mode.

## ☁️ Deployment (single URL)

| Piece | Platform | Notes |
|---|---|---|
| Backend | [Render](https://render.com) | Blueprint in `render.yaml`; downloads weights at build; lazy-loads models |
| Frontend | [Vercel](https://vercel.com) | `vercel.json` proxies `/api/*` to Render → **one public URL**, no CORS pain |

## 🧪 Tests

```bash
pytest tests/
```

## 🙏 Data Credits

Trained on [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), [MEDIC](https://arxiv.org/abs/2111.00508), [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), and custom flood imagery.

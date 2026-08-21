# FloodVision AI

An AI-powered system that detects floods in images and identifies people who need rescue first. It is built for rescue teams working with drone or aerial imagery during flood disasters.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![React](https://img.shields.io/badge/Frontend-React%2019-61dafb)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c)

## How It Works

When an image is uploaded, the system runs a 7-stage pipeline:

```mermaid
flowchart LR
    A[Input Image] --> B{Flood Detection<br/>EfficientNet-V2-S}
    B -- Not a flood --> X[Stop here]
    B -- Flood --> C[Water Segmentation<br/>U-Net + EfficientNet-B4]
    C --> D[Person Detection<br/>YOLO11m]
    D --> E[Water Overlap<br/>per person]
    E --> F[Victim Classification<br/>ResNet-18]
    F --> G[Risk Score and<br/>Priority Ranking]
```

1. **Flood classification** - checks if the image shows a flood scene. If not, the process stops here.
2. **Water segmentation** - finds all water areas in the image.
3. **Person detection** - locates every person in the scene.
4. **Water overlap** - measures how much water surrounds each person.
5. **Victim classification** - estimates if a person is actually a victim.
6. **Risk scoring** - gives each person a score from 0 to 100.
7. **Priority ranking** - sorts people by who needs rescue first.

Scores map to four levels: CRITICAL (70+), HIGH (50+), MEDIUM (30+), and LOW (below 30).

### Key Design Decisions

- **Early exit**: non-flood images skip all remaining stages, saving time.
- **Classical fallback**: if the neural segmenter is not confident, a color-based water detector takes over. The pipeline never fails on segmentation.
- **Weak supervision**: the victim classifier was trained using water-overlap labels instead of hand-labeled victim data.
- **Weighted risk engine**: water overlap carries the most weight, so people standing deep in water rank higher.

## Results

| Model | Task | Metric |
|---|---|---|
| EfficientNet-V2-S | Flood classification | 0.88 macro-F1 on test set |
| U-Net (EfficientNet-B4) | Water segmentation | See documentation for IoU results |
| YOLO11m | Person detection | Fine-tuned on flood imagery |
| ResNet-18 | Victim classification | Validated against proxy labels |

Full evaluation details, ablation studies, and threshold analysis are in [docs/FloodVision_AI_Documentation.md](docs/FloodVision_AI_Documentation.md).

## Project Structure

```
├── 01_data_collection/     Dataset download scripts
├── 02_data_preprocessing/  Preprocessing for each dataset
├── 05_training/            Training scripts for all 4 models
├── 06_evaluation/          Metrics, ablations, cross-domain tests
├── 07_deployment/          FastAPI backend (API, pipeline, config)
├── frontend/               React web application
├── models/                 Trained weights (downloaded separately)
├── scripts/                Weight download helper
├── tests/                  Pytest test suite
├── utils/                  Shared code: risk scoring, transforms, paths
└── run_pipeline.py         Runs the full workflow end to end
```

Model weights are hosted on [Hugging Face](https://huggingface.co/MDHUSAAINASHRAF/floodvision-weights) because they are too large for GitHub.

## Getting Started

### Step 1: Download model weights (about 238 MB)

```bash
pip install huggingface-hub
python scripts/download_weights.py
```

### Step 2: Start the backend

```bash
pip install -r requirements.txt
cd 07_deployment
uvicorn api:app --host 0.0.0.0 --port 5678
```

Check http://localhost:5678/api/health to confirm it is running.

### Step 3: Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 in your browser. In development, API calls are proxied to the backend automatically.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service status and loaded models |
| POST | `/api/inference` | Analyze an image (jpg, png, webp, bmp, tiff; max 10 MB) |
| POST | `/api/inference/video` | Analyze a video frame by frame (mp4, mov, avi, mkv, webm; max 50 MB) |

If the `FLOODVISION_API_TOKEN` environment variable is set, requests must include the header `Authorization: Bearer <token>`. If it is not set, the API runs in open development mode.

## Deployment

The project runs on two platforms behind a single URL:

| Part | Platform | Details |
|---|---|---|
| Backend | Render | Configured in `render.yaml`; downloads weights during build |
| Frontend | Vercel | Proxies `/api/*` requests to Render, so users see one URL |

## Running Tests

```bash
pytest tests/
```

## Data Credits

This project uses data from [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), [MEDIC](https://arxiv.org/abs/2111.00508), [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), and custom collected flood imagery.

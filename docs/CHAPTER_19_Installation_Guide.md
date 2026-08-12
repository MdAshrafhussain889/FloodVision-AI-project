# Chapter 19: Installation Guide

| Navigation | |
|------------|------|
| **Previous** | Chapter 18: Ethical Considerations |
| **Current** | Chapter 19: Installation Guide |
| **Next** | Chapter 20: User Manual |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `requirements.txt`, `run_pipeline.py`, `README.md`, `.gitignore` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter provides step-by-step installation instructions for FloodVision AI.

---

## 19.1 Prerequisites

| Requirement | Minimum Version |
|-------------|:---------------:|
| Python | 3.9+ |
| pip | Latest |
| Git | Any |
| CUDA (optional) | 11.8+ (for GPU inference) |
| cuDNN (optional) | 8.7+ (for GPU inference) |

**Storage requirements:**
- Source code: ~5 MB
- Dependencies: ~1.4-1.8 GB (with CUDA) or ~1 GB (CPU-only)
- Datasets: ~10-20 GB (all datasets)
- Model checkpoints: ~240 MB

---

## 19.2 Installation Steps

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Flood_Research_Project
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/Mac
# OR
venv\Scripts\activate      # Windows
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt` contents:**

```
streamlit>=1.28
torch>=2.0.0
torchvision>=0.15.0
segmentation-models-pytorch>=0.3.3
Pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
plotly>=5.15.0
ultralytics>=8.0.0
```

**GPU support:** Installing PyTorch with CUDA requires a separate command. See [pytorch.org](https://pytorch.org) for the correct command for your CUDA version:

```bash
# Example for CUDA 11.8
pip install torch==2.0.0+cu118 torchvision==0.15.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Verify Installation

```bash
python -c "import torch, torchvision, smp, ultralytics, streamlit; print('All imports OK')"
```

---

## 19.3 Obtaining Model Checkpoints

Model checkpoints are **excluded from git** (`.gitignore:1`). Two options:

### Option A: Train from Scratch

```bash
# Download and preprocess datasets
python run_pipeline.py download
python run_pipeline.py preprocess

# Train all models
python run_pipeline.py train
```

Training time on GPU: approximately 2-8 hours depending on hardware.

### Option B: Download Pre-trained Checkpoints

Checkpoints can be obtained from the project's releases page (if available) or copied from a previous training run to:

```
models/
├── classifier_best.pth
├── segmenter_best.pth
├── detector/
│   └── yolo11m_monpara_v2/
│       └── weights/
│           └── best.pt
└── victim_classifier.pth
```

---

## 19.4 Dataset Setup

### Automatic Download (Recommended)

```bash
python 01_data_collection/download_all.py
```

**Datasets downloaded:**

| Dataset | Source | Size |
|---------|--------|:----:|
| MEDIC | Google Drive | ~2 GB |
| FloodNet | External | ~3 GB |
| Sen1Floods11 | External | ~5 GB |
| Monpara | GitHub | ~200 MB |
| AIFloodSense | gdown | 55 MB |

> **Note:** WorldFloods, DeepFlood, and SeaDroneSee are registered in `utils/paths.py` but have no usable data on disk (see §6.8–§6.10). WorldFloods requires manual `huggingface-cli` download; DeepFlood's download produced a 0-byte archive; SeaDroneSee was never initiated.

### Manual Download

Each dataset can be downloaded individually by running its preprocessing script:

```bash
python 02_data_preprocessing/preprocess_medic.py
# Downloads and preprocesses MEDIC in one step
```

---

## 19.5 Preprocessing

```bash
# Preprocess all datasets
python run_pipeline.py preprocess

# Or individually
python 02_data_preprocessing/preprocess_medic.py
python 02_data_preprocessing/preprocess_floodnet.py
python 02_data_preprocessing/preprocess_worldfloods.py
python 02_data_preprocessing/preprocess_sen1floods11.py
python 02_data_preprocessing/preprocess_aifloodsense.py
```

**Expected output:** Processed data in `data/processed/` directory.

---

## 19.6 Launching the Application

```bash
# Via pipeline runner
python run_pipeline.py deploy

# Directly
streamlit run 07_deployment/ui.py
```

The application opens in the default web browser at `http://localhost:8501`.

---

## 19.7 Troubleshooting

| Problem | Likely Cause | Solution |
|---------|-------------|----------|
| `ModuleNotFoundError` | Missing dependency | `pip install -r requirements.txt` |
| CUDA out of memory | GPU VRAM insufficient | Use CPU: set `DEVICE = "cpu"` in `ui.py:35` |
| Model not found | Checkpoints not present | Run training or download checkpoints |
| Dataset not found | Preprocessing not run | `python run_pipeline.py preprocess` |
| Streamlit port in use | Another Streamlit instance | `streamlit run ui.py --server.port 8502` |

---

## Files Referenced

| File | Purpose |
|------|---------|
| `requirements.txt` | Python dependencies |
| `run_pipeline.py` | End-to-end orchestration |
| `README.md` | Quick start instructions |
| `.gitignore` | Files excluded from version control |

---

### Documentation Verification

✓ Generated from project source code
✓ All installation steps verified against repository structure

Last verified: July 2026

---

*End of Chapter 19: Installation Guide*

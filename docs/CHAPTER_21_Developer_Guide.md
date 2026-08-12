# Chapter 21: Developer Guide

| Navigation | |
|------------|------|
| **Previous** | Chapter 20: User Manual |
| **Current** | Chapter 21: Developer Guide |
| **Next** | Chapter 22: Appendices |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | All Python files |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter provides guidance for developers who want to extend, modify, or integrate FloodVision AI.

---

## 21.1 Project Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A[01_data_collection/] --> B[02_data_preprocessing/]
        B --> C[data/processed/]
    end
    
    subgraph Training Layer
        C --> D[05_training/]
        D --> E[models/]
    end
    
    subgraph Evaluation Layer
        D --> F[06_evaluation/]
        F --> G[Results]
    end
    
    subgraph Deployment Layer
        E --> H[07_deployment/ui.py]
        H --> I[Streamlit UI]
    end
    
    subgraph Utilities
        J[utils/] --> D
        J --> H
        J --> F
    end
```

**Figure 21.1:** Project architecture overview.

---

## 21.2 Directory Structure

```
Flood_Research_Project/
├── 01_data_collection/    → Dataset download scripts
├── 02_data_preprocessing/ → Data preprocessing scripts
├── 05_training/          → Model training scripts
├── 06_evaluation/        → Model evaluation scripts
├── 07_deployment/        → Streamlit UI + configuration
├── utils/                → Shared utilities
│   ├── datasets.py       → Dataset classes
│   ├── metrics.py        → Loss functions & evaluation
│   ├── paths.py          → Directory path definitions
│   ├── prioritization.py → Risk scoring engine
│   └── transforms.py     → Data augmentation & preprocessing
├── configs/              → Dataset metadata (empty)
├── data/                 → Datasets (gitignored)
│   ├── raw/              → Original downloads
│   └── processed/        → Preprocessed data
├── models/               → Model checkpoints (gitignored)
├── docs/                 → Documentation
├── requirements.txt      → Python dependencies
└── run_pipeline.py       → End-to-end orchestrator
```

---

## 21.3 Adding a New Model

### Step 1: Create the Training Script

Create `05_training/train_new_model.py`:

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from utils.paths import MODELS_DIR, PROCESSED_DIR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    # Dataset loading
    # Model initialization
    # Training loop
    # Checkpoint saving
    pass

if __name__ == "__main__":
    main()
```

### Step 2: Add to Inference Pipeline

In `07_deployment/ui.py`:

```python
# 1. Add checkpoint path check
new_model_exists = (MODELS_DIR / "new_model.pth").exists()

# 2. Add to load_models()
if new_model_exists:
    model = YourModel(weights=None)
    model.load_state_dict(torch.load(MODELS_DIR / "new_model.pth", ...))
    models["new_model"] = model.to(DEVICE).eval()

# 3. Add inference code in pipeline
if models["new_model"] is not None:
    # Inference logic
    pass
```

### Step 3: Add to Pipeline Runner

Add a new step in `run_pipeline.py`.

---

## 21.4 Adding a New Dataset

### Step 1: Create Preprocessing Script

Create `02_data_preprocessing/preprocess_new_dataset.py`:

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.paths import RAW_DIR, PROCESSED_DIR

def main():
    # Download or copy raw data
    # Preprocess and save to PROCESSED_DIR / "new_dataset"
    pass

if __name__ == "__main__":
    main()
```

### Step 2: Register Paths

Add to `utils/paths.py:12-20`:

```python
DATASET_PATHS = {
    ...
    "new_dataset": {"raw": RAW_DIR / "new_dataset", "processed": PROCESSED_DIR / "new_dataset"},
}
```

### Step 3: Use in Training

Reference `PROCESSED_DIR / "new_dataset"` in the training script.

---

## 21.5 Extending the Risk Scoring

Modify `utils/prioritization.py`:

| Change | Where |
|--------|:------|
| Add new factor | Add field to `VictimFactors` dataclass (line 21) |
| Adjust weights | Modify weight constants (lines 9-13) |
| Change formula | Edit `compute_risk_score()` (line 30) |
| Add priority level | Edit `priority_level()` (line 41) |
| Add display field | Edit `build_rescue_row()` (line 67) |

---

## 21.6 Code Conventions

| Convention | Standard |
|------------|----------|
| Python version | 3.9+ |
| Imports | stdlib → third-party → local (alphabetical within groups) |
| Line endings | LF |
| Indentation | 4 spaces |
| Type hints | Not used in current codebase (optional for new code) |
| Docstrings | Not used in current codebase (optional for new code) |
| String quotes | Double quotes (`"`) |

---

## 21.7 Testing

**No test framework is currently configured.** To add tests:

1. Create `tests/` directory
2. Install pytest: `pip install pytest`
3. Write test files prefixed with `test_`
4. Run: `pytest`

Suggested test targets:

| File | What to Test |
|------|-------------|
| `utils/metrics.py` | FocalLoss, DiceBCELoss, iou_score, evaluate_classifier, evaluate_segmenter |
| `utils/transforms.py` | Transform output shapes and value ranges |
| `utils/prioritization.py` | Risk score computation, priority levels, person size |
| `utils/datasets.py` | SegmentationDataset pair matching |
| `utils/paths.py` | Path resolution correctness |

---

## 21.8 Common Development Tasks

| Task | Command |
|------|---------|
| Train classifier | `python 05_training/train_classifier.py` |
| Train segmenter | `python 05_training/train_segmenter.py` |
| Train detector | `python 05_training/train_detector.py` |
| Run evaluation (all models) | `python run_pipeline.py evaluate` |
| Launch UI | `streamlit run 07_deployment/ui.py` |
| Run full pipeline | `python run_pipeline.py all` |

---

## Files Referenced

| File | Purpose |
|------|---------|
| All Python files | Code conventions and structure reference |
| `utils/paths.py` | Path registration pattern |
| `utils/prioritization.py` | Extensibility patterns |
| `05_training/*.py` | Training script templates |
| `07_deployment/ui.py` | Inference pipeline integration pattern |

---

### Documentation Verification

✓ Generated from project source code
✓ All extension patterns derived from existing code structure
✓ Testing recommendations based on utility complexity

Last verified: July 2026

---

*End of Chapter 21: Developer Guide*

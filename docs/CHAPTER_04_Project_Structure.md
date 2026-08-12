# Chapter 4: Project Structure

| Navigation | |
|------------|------|
| **Previous** | Chapter 3: System Overview |
| **Current** | Chapter 4: Project Structure |
| **Next** | Chapter 5: Technology Stack |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | All directories and files |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

## 4.1 Directory Layout

```
Flood_Research_Project/
├── 01_data_collection/        → Dataset download scripts
├── 02_data_preprocessing/     → Preprocessing and cleaning
├── 05_training/               → Model training scripts (3 scripts)
├── 06_evaluation/             → Evaluation scripts (4 scripts)
├── 07_deployment/             → UI, API, config, frontend
│   ├── api.py                 → FastAPI backend (port 8000)
│   ├── config.py              → Threshold constants
│   ├── ui.py                  → Streamlit web application
│   ├── ui_helpers.py          → Streamlit utility functions
│   ├── audit_report.md        → Deployment audit
│   └── floodvision-ui/        → React SPA frontend (see §4.3)
├── utils/                     → Shared utilities (5 modules)
├── configs/                   → Dataset metadata (empty)
├── data/                      → Raw + processed datasets (gitignored)
├── models/                    → Model checkpoints (gitignored)
├── runs/                      → YOLO evaluation output (see §4.4)
├── docs/                      → This documentation
├── .gitignore                 → Git ignore rules
├── run_pipeline.py            → Pipeline orchestrator
├── requirements.txt           → Python dependencies
├── yolo11m.pt                 → Base YOLO11m model weights
└── README.md                  → Project overview
```

### 4.1.1 configs/

Present in the tree but empty — contains no files. Intended as a location for dataset metadata but never populated.

---

## 4.2 Key Files

| File | Purpose |
|------|---------|
| `07_deployment/ui.py` | Streamlit web application (primary frontend) |
| `07_deployment/api.py` | FastAPI backend — serves `/api/health`, `/api/inference`, `/api/inference/video` |
| `07_deployment/config.py` | Classification, segmentation, and detection thresholds |
| `utils/paths.py` | Directory path definitions (`DATASET_PATHS`) |
| `utils/metrics.py` | Loss functions and evaluation metrics |
| `utils/transforms.py` | Data augmentation and transforms |
| `utils/datasets.py` | Dataset classes |
| `utils/prioritization.py` | Risk scoring engine (`compute_risk_score`, `priority_level`) |
| `run_pipeline.py` | Orchestrates the full pipeline (download → preprocess → train → evaluate) |

---

## 4.3 floodvision-ui/ — React SPA Frontend

Located at `07_deployment/floodvision-ui/`. A modern single-page application built with:

| Component | Technology |
|-----------|------------|
| **Framework** | React 19 + TypeScript 6 |
| **Bundler** | Vite 8 |
| **Styling** | Tailwind CSS 4 |
| **Charts** | Recharts |
| **PDF** | jsPDF |
| **Animation** | Framer Motion |
| **Icons** | lucide-react |
| **Routing** | React Router v7 |

**API integration:** The frontend calls `fetch('/api/health')`, `fetch('/api/inference')`, and `fetch('/api/inference/video')` — all relative paths that correctly match the `api.py` backend routes (`src/api.ts:3-31`).

**Build status:** `dist/` exists and was built on 2026-07-29 (1.6 MB, with proper JS/CSS bundles). The build command is `npm run build` (`tsc -b && vite build`).

**Integration status — Not yet served in production:**

| Issue | Detail |
|-------|--------|
| **No StaticFiles mount** | `api.py` does not serve `dist/` — there is no `app.mount("/", StaticFiles(...))` anywhere in the backend. |
| **Port mismatch** | `vite.config.ts:8` previously proxied `/api` to `http://localhost:5678` while the backend defaulted to port **8000** (occupied on this host by an unrelated Django app). Resolved 2026-08-12: both the proxy and `api.py:549` now use port **5678**. |
| **No reverse proxy** | No nginx config, Dockerfile, or deployment script coordinates serving the static frontend alongside the backend. |

**Status: wired but not integrated.** The frontend correctly targets the FastAPI backend's API routes, builds successfully, and is actively maintained (last source edits and build: Jul 29, same day as `ui.py`). However, nothing in the codebase currently serves the built output. It must be run separately (e.g., `npm run dev` with proxy on port 5678, or `npm run preview` on port 4173) while the FastAPI backend runs on port 5678.

Source structure (`src/`): 3 page components (`HomePage`, `ResultsPage`, `VideoResultsPage`), 2 shared components (`NavBar`, `LifecycleGraphic`), and 3 utility modules (`api.ts`, `types.ts`, `resultStore.ts`).

---

## 4.4 runs/ — YOLO Evaluation Outputs

Located at project root. Contains outputs from YOLO detector validation (`model.val()` calls).

```
runs/detect/
├── val-2/        → Populated: PR/F1 curves, confusion matrices, batch predictions (Jul 6)
├── val-3/        → Empty — cause unclear
├── val-4/        → Empty — cause unclear
└── val-5/        → Populated: PR/F1 curves, confusion matrices, batch predictions (Jul 6)
```

These are evaluation run artifacts, not training runs. Each populated directory contains standard YOLO validation output: `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`, and `val_batch*_labels.jpg` / `val_batch*_pred.jpg` comparison grids. The gaps at val-3 and val-4 suggest failed or interrupted validation attempts.

---

## 4.5 Running Known Limitations (for CHAPTER_16)

These issues are identified during documentation and tracked for inclusion in Chapter 16 (Known Limitations):

1. **floodvision-ui is built but not served** — No static file mount in `api.py`, no reverse proxy config, no deployment script. The frontend exists as a build artifact but cannot be reached in the current architecture.
2. **vite.config.ts port mismatch** — Dev proxy and `api.py` now both use port 5678; resolved 2026-08-12 (port 8000 is occupied on this host by an unrelated Django app).

---

*End of Chapter 4: Project Structure*

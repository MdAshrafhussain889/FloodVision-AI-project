# Chapter 5: Technology Stack

| Navigation | |
|------------|------|
| **Previous** | Chapter 4: Project Structure |
| **Current** | Chapter 5: Technology Stack |
| **Next** | Chapter 6: Dataset Documentation |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `requirements.txt`, all Python imports |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

## 5.1 Core Frameworks

| Component | Technology | Version | Role |
|-----------|-----------|:-------:|------|
| Deep Learning | PyTorch | ≥2.0.0 | Model definition, training, inference |
| Computer Vision | TorchVision | ≥0.15.0 | Model architectures, transforms |
| Segmentation | SMP | ≥0.3.3 | UNet with EfficientNet encoders |
| Detection | Ultralytics | ≥8.0.0 | YOLO11m training and inference |
| Web UI | Streamlit | ≥1.28 | Interactive web application |

## 5.2 Supporting Libraries

| Library | Version | Purpose |
|---------|:-------:|---------|
| Pillow | ≥10.0.0 | Image I/O and manipulation |
| NumPy | ≥1.24.0 | Array operations |
| Pandas | ≥2.0.0 | Rescue priority tables |
| Plotly | ≥5.15.0 | Interactive charts |
| FastAPI | ≥0.104.0 | REST API backend |
| uvicorn | ≥0.24.0 | ASGI server for FastAPI |
| python-multipart | ≥0.0.6 | File upload handling in API |

## 5.3 Development Tools

| Tool | Version | Purpose |
|------|:-------:|---------|
| Git | — | Version control |
| pip | — | Package management |
| psutil | ≥5.8.0 | System monitoring (imported in `07_deployment/ui.py:15`; absent from `requirements.txt` — see §16) |

---

*End of Chapter 5: Technology Stack*

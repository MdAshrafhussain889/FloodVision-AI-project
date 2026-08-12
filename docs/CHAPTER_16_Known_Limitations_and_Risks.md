# Chapter 16: Known Limitations & Risks

| Navigation | |
|------------|------|
| **Previous** | Chapter 15: Results & Discussion |
| **Current** | Chapter 16: Known Limitations & Risks |
| **Next** | Chapter 17: Future Work |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `README.md`, `02_data_preprocessing/AUDIT_REPORT.md`, `07_deployment/audit_report.md`, `utils/metrics.py`, `utils/transforms.py`, `evaluate_detector.py`, `config.py` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code & Project Audit |

---

> **Chapter Overview**
>
> This chapter catalogues all known limitations, bugs, and risks in the FloodVision AI project. Limitations are classified by severity and type (bug, design limitation, missing feature, data issue).

---

## 16.1 Limitation Classification

| Severity | Meaning | Count |
|----------|---------|:-----:|
| CRITICAL | Prevents correct operation or produces incorrect results | 4 |
| HIGH | Significantly impacts reliability or usability | 5 |
| MEDIUM | Impacts quality but has workarounds | 7 |
| LOW | Minor issue, cosmetic or non-functional | 3 |

---

## 16.2 Critical Limitations

### L-CRIT-01: Mask Normalization Bug

| Attribute | Detail |
|-----------|--------|
| **Affects** | Segmenter training |
| **Severity** | CRITICAL |
| **Source** | `02_data_preprocessing/AUDIT_REPORT.md:3-5` |
| **Status** | Open |

**Description:** Preprocessing saves mask values as {0, 255}. The `SegTrainTransform` at `utils/transforms.py:43` divides by 255.0. If the preprocessing was run without this transform, masks are loaded as {0, 255} and the loss function receives {0, 255} instead of {0, 1}, causing gradient magnitudes 255× larger than expected.

**Impact:** The original training run likely used incorrect mask values, resulting in suboptimal IoU. The README's "(corrected)" label (`README.md:102`) suggests awareness and a re-run with fixed normalization.

**Reproduction steps:** See `02_data_preprocessing/AUDIT_REPORT.md` for full analysis.

### L-CRIT-02: Detector Evaluator Loads Wrong Checkpoint

| Attribute | Detail |
|-----------|--------|
| **Affects** | Detector evaluation |
| **Severity** | CRITICAL |
| **Source** | `06_evaluation/evaluate_detector.py:10` |
| **Status** | Open |

**Description:** Loads v1 checkpoint path (`yolo11m_monpara`) instead of v2 (`yolo11m_monpara_v2`). v1 is 161 MB, v2 is 39 MB. All reported evaluation results from this script are for the wrong model.

### L-CRIT-03: Victim Classifier Not Evaluable

| Attribute | Detail |
|-----------|--------|
| **Affects** | Victim classifier |
| **Severity** | CRITICAL |
| **Source** | KCS Audit |
| **Status** | Open |

**Description:** No evaluation script, no reported metrics, and no training script exist for the victim classifier. The model producing the highest-weighted risk factor (0.30) has zero validation.

### L-CRIT-04: Circular Dependency in Victim Labels

| Attribute | Detail |
|-----------|--------|
| **Affects** | Victim classifier training data |
| **Severity** | CRITICAL |
| **Source** | `README.md:94` |
| **Status** | Open |

**Description:** "Circular dependency: Victim classifier labels depend on segmenter output." Person crops are labeled as victim/safe based on the segmenter's water overlap. Errors in the segmenter propagate directly into the victim classifier's training labels. The victim classifier cannot be more accurate than the segmenter by design.

---

## 16.3 High Limitations

### L-HIGH-01: Sen1Floods11 Severe Data Shortfall — Segmenter Trained on 8% of Intended SAR Data

| Attribute | Detail |
|-----------|--------|
| **Affects** | Segmenter training |
| **Severity** | HIGH |
| **Source** | `data/raw/sen1floods11/HandLabeled/S1Hand/` — 446 files vs. 4,461 published; `utils/datasets.py:6-19` — no expected-count check |
| **Status** | Open |

**Description:** Only 446 of 4,461 published Sen1Floods11 HandLabeled chips exist on disk (incomplete download). After train/test split, only 302 chips were available for training (vs. ~3,569 expected — a 91.5% shortfall). The WeaklyLabeled portion (31 GB, ~17,536 files) was downloaded but is not used by the preprocessing pipeline (`preprocess_sen1floods11.py` scans only `HandLabeled/S1Hand/`).

`SegmentationDataset.__init__` (`utils/datasets.py:6-19`) performs a silent directory scan with no expected-count assertion — training proceeded without any warning of the shortfall. The 302 chips were further reduced by `filter_nonempty_masks()` which drops samples with zero-water masks.

**Impact:** The segmenter's exposure to SAR (radar) imagery during training was far below what the full dataset would have provided. Measured IoU (≈0.45) was evaluated only on FloodNet (optical/UAV imagery) and does not reflect segmenter performance on SAR inputs — actual SAR segmentation quality is untested and likely worse than the reported metric would suggest. The doc previously claimed "4,461 chips" as available, which materially misrepresents the training data volume.

**Recommended fix:** Complete the Sen1Floods11 WeaklyLabeled download via `gsutil`, configure `preprocess_sen1floods11.py` to include WeaklyLabeled chips, retrain the segmenter, and add a SAR-specific held-out evaluation split so this failure mode cannot recur silently.

### L-HIGH-03: Domain Gap

| Attribute | Detail |
|-----------|--------|
| **Affects** | All models |
| **Severity** | HIGH |
| **Source** | `README.md:89` |
| **Status** | Open |

**Description:** "Models perform poorly on domain-shifted imagery (aerial ↔ ground-level)." No quantitative characterization of domain gap exists.

### L-HIGH-04: Missing Training Script — Victim Classifier

| Attribute | Detail |
|-----------|--------|
| **Affects** | Victim classifier |
| **Severity** | HIGH |
| **Source** | KCS Audit |
| **Status** | Open |

**Description:** The training script referenced as `train_victim_classifier.py` does not exist in the repository. Training configuration (hyperparameters, loss, optimizer, data splits) is irrecoverable.

### L-HIGH-05: Cross-Domain Results Not Stored

| Attribute | Detail |
|-----------|--------|
| **Affects** | All models |
| **Severity** | HIGH |
| **Source** | KCS Audit — `cross_domain_eval.py` exists but output not persisted |
| **Status** | Open |

**Description:** The cross-domain evaluation script prints results to stdout but does not save them. Generalization performance is unknown.

### L-HIGH-06: floodvision-ui Not Served in Production

| Attribute | Detail |
|-----------|--------|
| **Affects** | Deployment |
| **Severity** | HIGH |
| **Source** | `07_deployment/api.py` — no StaticFiles mount; `CHAPTER_04.md:123` |
| **Status** | Open |

**Description:** The React SPA frontend at `07_deployment/floodvision-ui/` builds successfully (`dist/` exists, 1.6 MB, built 2026-07-29) but is not served by the backend. `api.py` has no `StaticFiles` mount, no reverse proxy config, and no deployment script coordinates serving the frontend alongside the API. The frontend exists as a build artifact — it requires manual coordination (`npm run dev` on the default port 5173 or `npm run preview` on port 4173) alongside the FastAPI backend on port 8000.

---

## 16.4 Medium Limitations

### L-MED-01: UI Model Loading Inconsistency

| Attribute | Detail |
|-----------|--------|
| **Affects** | Segmenter |
| **Severity** | MEDIUM |
| **Source** | `07_deployment/audit_report.md:89-95` |
| **Status** | Open |

**Description:** `ui.py:243` loads with `encoder_weights=None`; training used `encoder_weights="imagenet"`. Checkpoint weights override this, so inference is correct, but the code is misleading.

### L-MED-02: No try/except for Victim Classifier

| Attribute | Detail |
|-----------|--------|
| **Affects** | Victim classifier inference |
| **Severity** | MEDIUM |
| **Source** | `07_deployment/audit_report.md:15` |
| **Status** | Open |

**Description:** `ui.py:456-467` has no error handling. If inference fails, the exception propagates and crashes the Streamlit app.

### L-MED-03: No Random Seed in Training

| Attribute | Detail |
|-----------|--------|
| **Affects** | All training scripts |
| **Severity** | MEDIUM |
| **Source** | `train_classifier.py`, `train_segmenter.py`, `train_detector.py` |
| **Status** | Open |

**Description:** No `torch.manual_seed()` call in any training script. Results are not reproducible across runs.

### L-MED-04: 89.5% Empty FloodNet Masks

| Attribute | Detail |
|-----------|--------|
| **Affects** | Segmenter training data |
| **Severity** | MEDIUM |
| **Source** | `README.md:64` |
| **Status** | Open |

**Description:** 89.5% of FloodNet segmentation masks have zero water pixels. Empty mask filtering (`train_segmenter.py:23-31`) removes these, reducing effective dataset size.

### L-MED-05: Single Point of Failure — Classifier Gate

| Attribute | Detail |
|-----------|--------|
| **Affects** | Pipeline |
| **Severity** | MEDIUM |
| **Source** | `ui.py:335-337` |
| **Status** | Inherent design |

**Description:** If the classifier incorrectly outputs `flood_prob < 0.50` for a flood image, no downstream processing occurs. No fallback or confidence override exists.

### L-MED-06: Vite Dev Proxy Port Mismatch

| Attribute | Detail |
|-----------|--------|
| **Affects** | Development workflow |
| **Severity** | MEDIUM |
| **Source** | `07_deployment/floodvision-ui/vite.config.ts:8` — proxy targets port 5678; `07_deployment/api.py:547` — server runs on port 5678 |
| **Status** | Resolved (2026-08-12) |

**Description:** The Vite dev server proxy forwards `/api/*` requests to `http://localhost:5678` (`vite.config.ts:8`). The backend (`api.py`) defaults to port 5678 (`uvicorn.run(..., port=5678)`), matching the proxy. Note: port 8000 on this host is occupied by an unrelated Django app, so the backend is intentionally served on 5678. The production build (`dist/`) uses relative API paths and is unaffected.

### L-MED-07: Missing MEDIC Images (484 of 71,198 TSV Entries)

| Attribute | Detail |
|-----------|--------|
| **Affects** | Classifier training data |
| **Severity** | LOW |
| **Source** | `data/processed/medic/` — 71,198 TSV entries, 70,714 images on disk |
| **Status** | Open |

**Description:** The MEDIC TSV files (`MEDIC_train.tsv`, `MEDIC_dev.tsv`, `MEDIC_test.tsv`) list 71,198 image entries, but only 70,714 corresponding image files exist on disk. The 484 missing images are referenced in the TSV but have no source file in `data/raw/medic/`. The training script (`train_classifier.py`) constructs datasets via `ImageFolder` over the processed directory, so it silently skips these entries — they are not used in training or evaluation. The gap is a data completeness issue (0.7% of labeled entries) with no observable impact on pipeline execution.

---

## 16.5 Low Limitations

### L-LOW-01: Missing Baseline Comparisons

| Attribute | Detail |
|-----------|--------|
| **Affects** | Evaluation |
| **Severity** | LOW |
| **Source** | KCS Audit |
| **Status** | Open |

**Description:** No model comparisons (classifier vs. ResNet-50, segmenter vs. DeepLabV3+, detector vs. YOLOv8) are available.

### L-LOW-02: Configuration Hardcoding

| Attribute | Detail |
|-----------|--------|
| **Affects** | Deployment |
| **Severity** | LOW |
| **Source** | `config.py`, `ui.py:233-258` |
| **Status** | Open |

**Description:** Thresholds, model paths, and settings are hardcoded. No environment variable support, CLI arguments, or config files.

### L-LOW-03: Directory Typo in Preprocessing Output

| Attribute | Detail |
|-----------|--------|
| **Affects** | Detector data |
| **Severity** | LOW |
| **Source** | KCS Audit |
| **Status** | Open |

**Description:** Preprocessing output directories are named `traint`, `valt`, `testt` (trailing `t`).

---

## 16.6 Infrastructure Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Model files excluded from git (`.gitignore`) | Checkpoints must be regenerated or manually copied | Documented in Chapter 12 |
| No Docker/containerization | Environment drift across machines | Manual pip install required |
| No unit tests | Regressions undetectable during refactoring | Manual verification only |
| No CI/CD pipeline | No automated validation of changes | None |

---

## 16.7 Research Prototype Disclaimer

> **Important**
>
> `README.md:5` states: "Status: Research Prototype — Not for operational use."
>
> This project is not validated for real-world rescue operations. All outputs require human verification before any operational decision.

---

## Files Referenced

| File | Purpose |
|------|---------|
| `README.md` | Domain gap, circular dependency, empty masks, disclaimer |
| `02_data_preprocessing/AUDIT_REPORT.md` | Mask normalization bug |
| `07_deployment/audit_report.md` | UI audit findings |
| `06_evaluation/evaluate_detector.py` | Wrong checkpoint path |
| `07_deployment/ui.py` | Missing try/except, classifier gate |
| `07_deployment/config.py` | Hardcoded configuration |
| `utils/transforms.py` | Mask normalization |
| `utils/metrics.py` | Loss function details |

---

### Documentation Verification

✓ Generated from project source code
✓ Every limitation traced to source
✓ Severity classification applied
✓ Mitigation status documented

Last verified: July 2026

---

*End of Chapter 16: Known Limitations & Risks*

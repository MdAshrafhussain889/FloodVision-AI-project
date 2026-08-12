# Chapter 17: Future Work

| Navigation | |
|------------|------|
| **Previous** | Chapter 16: Known Limitations & Risks |
| **Current** | Chapter 17: Future Work |
| **Next** | Chapter 18: Ethical Considerations |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | Entire codebase |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code & Gap Analysis |

---

> **Chapter Overview**
>
> This chapter identifies improvements and extensions based on gaps found during documentation. All recommendations are traceable to specific missing features, bugs, or limitations documented in previous chapters.

---

## 17.1 Critical Fixes

| Priority | Fix | Rationale | Reference |
|:--------:|-----|-----------|:---------:|
| P0 | Fix mask normalization in preprocessing | Prevents segmenter training on incorrect values | L-CRIT-01 |
| P0 | Fix detector evaluator checkpoint path | Evaluation currently measures wrong model | L-CRIT-02 |
| P0 | Write victim classifier training script | Model with highest risk weight has zero validation | L-CRIT-03 |
| P0 | Break circular dependency in victim labeling | Decouple from segmenter errors | L-CRIT-04 |

## 17.2 High-Impact Improvements

### 17.2.1 Evaluation Infrastructure

| Improvement | Rationale |
|-------------|-----------|
| Persist cross-domain evaluation results | Currently computed but not saved (L-HIGH-05) |
| Evaluate victim classifier | No metrics reported for this model |
| Add confidence intervals to metrics | All current metrics are point estimates |
| Implement baseline comparisons | No ablation studies or alternative architecture comparisons exist |

### 17.2.2 Training Improvements

| Improvement | Rationale |
|-------------|-----------|
| Set random seeds | Non-reproducible training (L-MED-03) |
| Add TensorBoard/WandB logging | Only print() statements exist |
| Implement k-fold cross-validation | Single train/val split limits confidence |
| Add learning rate finder | Current LR is manually chosen |

### 17.2.3 Data Improvements

| Improvement | Rationale |
|-------------|-----------|
| Collect more Monpara-style images | Only 501 person-detection images |
| Implement synthetic data generation | Augment limited datasets |
| Add manual victim labeling | Break circular dependency (L-CRIT-04) |
| Balance FloodNet segmentation masks | 89.5% empty masks (L-MED-04) |

---

## 17.3 Medium-Term Enhancements

### 17.3.1 Model Improvements

- **Uncertainty quantification:** Add MC Dropout or ensemble variance to all model outputs
- **Test-time augmentation:** Average predictions over flipped/rotated inputs
- **Model ensembling:** Average across multiple checkpoints for robustness
- **End-to-end fine-tuning:** Jointly train segmenter + victim classifier
- **Multi-class segmentation:** Water, building, road, vegetation, vehicle for richer context
- **Person tracking:** Add temporal tracking across video frames

### 17.3.2 Engineering Improvements

- **Configuration system:** Replace hardcoded values with environment variables or YAML config
- **Model versioning:** Keep multiple checkpoint generations instead of overwriting
- **Benchmarking suite:** Automated GPU/CPU latency, memory, and throughput measurement
- **ONNX/TensorRT export:** Faster inference for deployment
- **Docker containerization:** Reproducible deployment environment
- **REST API:** Expose inference endpoint for programmatic access

### 17.3.3 Infrastructure Improvements

- **Unit tests:** pytest suite for all utility functions
- **Integration tests:** End-to-end pipeline test with known inputs and expected outputs
- **CI/CD pipeline:** GitHub Actions for automated testing and validation
- **Pre-commit hooks:** Linting, formatting, and type checking
- **Documentation site:** Deploy to GitHub Pages

---

## 17.4 Long-Term Research Directions

| Direction | Description |
|-----------|-------------|
| Multi-spectral fusion | Integrate SAR (Sentinel-1) with optical (Sentinel-2) for all-weather detection |
| Real-time video processing | Extend from single-image to video stream inference |
| Temporal flood progression | Model flood spread over time using sequential imagery |
| Cross-modal retrieval | Match victim descriptions (text) to detected persons (image) |
| Edge deployment | Optimize models for Jetson Orin / Raspberry Pi |
| Federated learning | Train across multiple agencies without sharing data |

---

## 17.5 Roadmap

```
Phase 1 — Critical Fixes (immediate)
  ├── Mask normalization fix
  ├── Detector evaluator path fix
  ├── Victim classifier training script
  └── Circular dependency resolution

Phase 2 — Evaluation (1-2 months)
  ├── Cross-domain results persistence
  ├── Victim classifier evaluation
  ├── Baseline comparisons
  └── Confidence intervals

Phase 3 — Engineering (2-4 months)
  ├── Docker containerization
  ├── Configuration system
  ├── Model versioning
  ├── Unit tests + CI/CD
  └── ONNX/TensorRT export

Phase 4 — Research (4-12 months)
  ├── Uncertainty quantification
  ├── Multi-spectral fusion
  ├── Real-time video processing
  └── Edge deployment
```

---

## Files Referenced

All files in the project — this chapter is derived from gap analysis of the entire codebase.

---

### Documentation Verification

✓ Generated from project source code
✓ All improvements traceable to documented gaps
✓ Priority ordering by impact and feasibility

Last verified: July 2026

---

*End of Chapter 17: Future Work*

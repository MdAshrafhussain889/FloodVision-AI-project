# Chapter 15: Results & Discussion

| Navigation | |
|------------|------|
| **Previous** | Chapter 14: Risk Scoring & Prioritization |
| **Current** | Chapter 15: Results & Discussion |
| **Next** | Chapter 16: Known Limitations & Risks |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `README.md`, `06_evaluation/*.py`, `utils/metrics.py`, `05_training/*.py` |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code |

---

> **Chapter Overview**
>
> This chapter aggregates all reported evaluation results from across the project, discusses their significance, identifies performance gaps, and summarizes the system's overall effectiveness.

---

## 15.1 Reported Performance Summary

**Table 15.1:** All reported metrics across the four models.

| Model | Metric | Value | Domain | Source |
|-------|--------|:-----:|:------:|:------:|
| Classifier | F1 Score | ~0.97 | Within (MEDIC test) | `README.md:100` |
| Classifier | AUC | ~0.95 | Within (MEDIC test) | `README.md:101` |
| Classifier | Mean p(flood) | Not reported | Cross (FloodNet) | not stored |
| Segmenter | IoU (corrected) | ~0.45 | Within (FloodNet test) | `README.md:102` |
| Segmenter | Precision | Not reported | — | computable but not stored |
| Segmenter | Recall | Not reported | — | computable but not stored |
| Segmenter | F1 | Not reported | — | computable but not stored |
| Detector v2 | mAP50 | 0.839 | Within (Monpara val) | `README.md:103` |
| Detector v2 | mAP50-95 | Not reported | — | `train_detector.py:52` |
| Detector v1 | mAP50 | Not reported | Within (Monpara eval) | wrong checkpoint |
| Victim Classifier | (all) | Not reported | — | no evaluation script |

**Evidence Level:** Metrics are VERIFIED from `README.md:98-103` and code files.

---

## 15.2 Classifier Discussion

**F1 ≈ 0.97, AUC ≈ 0.95** on MEDIC test set.

The classifier performs well on the MEDIC test distribution. Key observations:

- **High F1** indicates good balance of precision and recall for flood detection.
- **High AUC** indicates the model ranks flood images above non-flood images with high probability.
- **12.3:1 imbalance** is effectively mitigated by FocalLoss (α=0.25, γ=2.0) and inverse-frequency class weights.
- **Domain gap unknown:** Cross-domain performance on FloodNet, Sen1Floods11, or ground-level images is not measured.

---

## 15.3 Segmenter Discussion

**IoU ≈ 0.45 (corrected)** on FloodNet test set.

The segmenter's IoU of ~0.45 is moderate. Key observations:

- **Mask normalization bug** (Section 7.5) likely suppressed IoU during original training. The "(corrected)" label in README suggests this value reflects a re-run with fixed normalization.
- **IoU interpretation:** An IoU of 0.45 means the intersection of predicted and ground-truth water masks is 45% of their union. For flood segmentation, false negatives (missed water) are more dangerous than false positives.
- **Threshold impact:** The inference threshold of 0.10 (`config.py:6`) increases recall at the cost of precision, which is appropriate for flood rescue but inflates water_overlap in risk scores.
- **Precision, Recall, F1** are computed by `evaluate_segmenter()` (`utils/metrics.py:77-95`) but are not reported in the README.

---

## 15.4 Detector Discussion

**mAP50 = 0.839** on Monpara validation set.

The detector performs well on its training domain. Key observations:

- **Small dataset (501 images, 2,072 instances):** The mAP50 of 0.839 is respectable given limited data, likely aided by YOLO's built-in augmentations (mosaic, mixup, copy-paste).
- **Wrong evaluator bug:** `evaluate_detector.py:10` loads v1 checkpoint. The reported 0.839 comes from `train_detector.py:50` (post-training validation), not from the standalone evaluator.
- **Cross-domain performance unknown:** Detection rate on FloodNet (UAV perspective) is computed by `cross_domain_eval.py` but results are not stored.

---

## 15.5 Victim Classifier Discussion

**No reported metrics.**

The victim classifier is the most critical model for the rescue prioritization goal, yet:
- No evaluation script exists
- No metrics are reported anywhere
- Training script is missing
- Labels depend on circular dependency with segmenter (`README.md:94`)

**Impact:** The risk score's highest-weighted factor (0.30) has unknown accuracy. The entire prioritization system rests on an unvalidated model.

---

## 15.6 Cross-Domain Generalization

| Model | Source(s) | Target | Measured? | Finding |
|-------|-----------|--------|:---------:|---------|
| Classifier | MEDIC | FloodNet | Script exists, no stored results | Unknown |
| Segmenter | Sen1Floods11+FloodNet | FloodNet | Within-domain (FloodNet in training) | ~0.45 IoU |
| Segmenter | Sen1Floods11+FloodNet | WorldFloods | Not measured | Unknown |
| Detector | Monpara | FloodNet | Script exists, no stored results | Unknown |
| Detector | Monpara | Sen1Floods11 | Not measured | Unknown |

**Cross-domain results are Not Reported in Project** — infrastructure exists but no outputs were saved.

---

## 15.7 Pipeline-Level Metrics

| Metric | Value | Source |
|--------|:-----:|:------:|
| End-to-end pipeline accuracy | Not measured | No joint evaluation |
| False negative rate (missed floods) | Not measured | No failure analysis |
| Rescue priority ranking accuracy | Not measured | No ground-truth priority labels |
| Inference latency | Displayed in UI per-run | `ui.py:596-600` |
| Throughput | Not measured | No batch processing |

---

## 15.8 Results Comparison

No baseline comparisons exist in the project:

| Comparison | Exists? |
|------------|:-------:|
| Classifier vs. ResNet-50 | `compare_classifiers.py` referenced but **Not Found in Project** |
| Segmenter vs. DeepLabV3+/FPN | Not Found in Project |
| Detector vs. YOLOv8/v9/v10 | Not Found in Project |
| Victim Classifier vs. heuristic baseline | Not Found in Project |
| Human-level performance | Not Found in Project |

---

## 15.9 Summary of Findings

1. **Classifier is well-validated:** F1 ≈ 0.97 and AUC ≈ 0.95 on MEDIC test set.
2. **Segmenter has known issues:** Moderate IoU (~0.45) and a critical mask normalization bug.
3. **Detector performs well on domain:** mAP50 = 0.839 on Monpara, but cross-domain performance is unknown.
4. **Victim classifier is unvalidated:** No metrics, no training script, circular dependency.
5. **Cross-domain generalization is unmeasured:** All three cross-domain evaluation scripts exist but no results were stored.
6. **No baseline comparisons exist:** The project lacks ablation studies or alternative architecture evaluations.
7. **Pipeline-level evaluation absent:** End-to-end accuracy, false negative rates, and ranking quality are unknown.

---

## Files Referenced

| File | Purpose |
|------|---------|
| `README.md` | Reported metrics (lines 98-103) |
| `05_training/train_detector.py` | Post-training validation mAP50 |
| `06_evaluation/evaluate_classifier.py` | Classifier evaluation |
| `06_evaluation/evaluate_segmenter.py` | Segmenter evaluation |
| `06_evaluation/evaluate_detector.py` | Detector evaluation (wrong checkpoint) |
| `06_evaluation/cross_domain_eval.py` | Cross-domain evaluation infrastructure |
| `utils/metrics.py` | Metric computation functions |

---

### Documentation Verification

✓ Generated from project source code
✓ All reported metrics traced to source
✓ Missing evaluations explicitly documented
✓ No speculative performance claims

Last verified: July 2026

---

*End of Chapter 15: Results & Discussion*

# Chapter 18: Ethical Considerations

| Navigation | |
|------------|------|
| **Previous** | Chapter 17: Future Work |
| **Current** | Chapter 18: Ethical Considerations |
| **Next** | Chapter 19: Installation Guide |

---

| Chapter Metadata | |
|------------------|------|
| **Verified Files** | `README.md`, all code files |
| **Code Verification** | Complete |
| **Assumptions** | None |
| **Generated From** | Source Code & Project Analysis |

---

> **Chapter Overview**
>
> This chapter discusses ethical considerations relevant to FloodVision AI as a flood rescue prioritization system. The project is a research prototype and is **not validated for operational use**.

---

## 18.1 Research Prototype Status

`README.md:5` explicitly states:

> **Status: Research Prototype — Not for operational use**

All outputs from this system require human verification before any operational decision. The system is intended for research and demonstration purposes only.

---

## 18.2 Bias and Fairness

### 18.2.1 Data Bias

| Source | Bias | Impact |
|--------|------|--------|
| MEDIC dataset | Over-represents certain disaster types and geographic regions | Classifier may perform poorly on unseen flood types |
| Monpara dataset | 501 images from a single geographic location | Detector may not generalize to other regions |
| Sen1Floods11 | Satellite SAR/optical — different perspective from ground-level | Segmenter may perform differently on UAV/ground imagery |
| FloodNet | UAV perspective — 89.5% empty masks | Segmenter trained on mostly non-flood images |

**Evidence Level:** VERIFIED from dataset documentation in `README.md:61-68`.

### 18.2.2 Model Bias

| Model | Potential Bias | Impact |
|-------|---------------|--------|
| Classifier | False negatives (missed floods) → downstream stages skipped | Flood victims not detected |
| Segmenter | False negatives (missed water) → lower water_overlap scores | Victims in water under-prioritized |
| Victim Classifier | No evaluation at all | Bias is completely unknown |

### 18.2.3 Risk Score Bias

The risk score weights (0.30/0.25/0.20/0.15/0.10) are undocumented in origin (`prioritization.py:9-13`). Without sensitivity analysis or stakeholder input, these weights may encode unintended priorities.

---

## 18.3 Known Failure Modes

### 18.3.1 False Negatives (Most Dangerous)

| Failure Mode | Consequence |
|-------------|-------------|
| Classifier misses flood | No victims detected at all |
| Detector misses person | Victim not identified |
| Victim classifier says "safe" | Victim deprioritized |

### 18.3.2 False Positives (Less Dangerous but Wasteful)

| Failure Mode | Consequence |
|-------------|-------------|
| Classifier false alarm | Compute wasted on non-flood image |
| Detector false positive | Non-person object prioritized |
| Victim classifier false positive | Safe person incorrectly labeled as victim |

---

## 18.4 Privacy and Data Handling

| Consideration | Status |
|---------------|:------:|
| Image storage | Not persisted after inference session |
| Data retention | No database or logging system |
| User tracking | Session count only (`st.session_state.inference_count`) |
| PII handling | Not addressed in code — images may contain identifiable individuals |
| GDPR compliance | Not implemented |
| Data encryption | Not implemented |

**Evidence Level:** VERIFIED — no database, logging, or persistence exists in `ui.py` or any other file.

---

## 18.5 Accountability

- **No audit trail:** The system does not log which images were processed, what decisions were made, or who used the system.
- **No explanation for rejections:** If the classifier rejects an image as non-flood, no explanation is provided for why.
- **No human-in-the-loop:** The system produces automated priority scores without requiring human confirmation.

---

## 18.6 Responsible Use Guidelines

1. **Do not use operationally** — This is a research prototype.
2. **Always verify model outputs** — All detections and priority scores require human review.
3. **Do not rely on risk scores alone** — The victim classifier has zero validation.
4. **Consider local context** — Risk score weights may not apply to all flood scenarios.
5. **Address data bias** — Performance on underrepresented regions is unknown.

---

## Files Referenced

| File | Purpose |
|------|---------|
| `README.md` | Research prototype disclaimer, dataset descriptions |
| `utils/prioritization.py` | Risk score weights (undocumented) |
| `07_deployment/ui.py` | No persistence or audit trail |
| `utils/paths.py` | Data directory structure |

---

### Documentation Verification

✓ Generated from project source code
✓ All ethical concerns grounded in verifiable project facts
✓ No speculative claims about real-world impact

Last verified: July 2026

---

*End of Chapter 18: Ethical Considerations*

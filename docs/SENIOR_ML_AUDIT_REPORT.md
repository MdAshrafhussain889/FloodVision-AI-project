# FloodVision AI — Senior ML Engineer Technical Audit ("Find the Truth")

**Repo:** `/home/test1/Flood_Research_Project` (FloodVision AI v3.0.0)
**Reviewer:** Independent senior ML engineer (adversarial, read-only)
**Method:** Every README/doc claim verified empirically against committed weights, the repo's own eval scripts, and on-disk data. Models were actually loaded and evaluated on this machine (torch 2.6.0+cu124, CUDA V100).

> **Update (2026-08-15):** the recommended fixes have been implemented and verified — see section 7.

---

## 7. Remediation Status (post-audit)

All high-impact, low-risk fixes from section 5 were implemented and verified on this machine:

| Action | Status |
|---|---|
| **Fix `iou_score`** — clamped to [0,1]; defensively normalizes {0,255} targets; `evaluate_segmenter` skips empty-target masks | **DONE** (`utils/metrics.py`) |
| **Report flood-class metrics** — `evaluate_classifier` now returns `per_class` precision/recall/F1; eval script prints both classes | **DONE** (`utils/metrics.py`, `06_evaluation/evaluate_classifier.py`) |
| **Retrain segmenter with corrected masks** | **DONE** — IoU **0.30** (Sen1Floods11 test, n=80) and **0.52** (FloodNet test, n=47) vs **0.06/0.04** for the old committed weights (precision 0.47–0.63 vs 0.12) |
| **De-duplicate the pipeline** — single `run_pipeline()` in `07_deployment/pipeline.py` used by both API routes (image and video); removed the two ~170-line copies | **DONE** — image/video endpoints re-verified via FastAPI TestClient |
| **Add a test suite** — 44 tests (metrics, prioritization, transforms, pipeline contract with stub models) | **DONE** (`tests/`) — `python -m pytest tests/` green |
| **Clean dead code** — removed unused `VICTIM_WATER_OVERLAP`, stray `data/processed/index.html` | **DONE** |
| **Correct the docs** — README segmenter IoU and Sen1Floods11 count; both audit reports updated | **DONE** |
| **Add `preprocess_monpara.py`** + relative `dataset.yaml` (no machine-specific `path:`) — Monpara is now reproducible on a fresh machine | **DONE** — script copies/validates 351/50/100 train/val/test; detector val reproduces mAP50=0.8386 with the portable yaml |
| **Migrate `ui.py` to `pipeline.run_pipeline`** — removed the third inline pipeline copy; model loading also centralized in `pipeline.py` (`load_all_models`) | **DONE** — image + video API routes and the Streamlit UI all share one code path |
| **Harden the API** — Bearer auth (`FLOODVISION_API_TOKEN`), upload size + pixel limits, format allow-list (SVG/vectors rejected), restricted CORS (defaults to localhost), video frame cap | **DONE** — verified: 401 w/o token / 200 w/ token, 413 oversized, 400 bad type; health stays public |

**Cross-domain results with the retrained segmenter (`06_evaluation/cross_domain_eval.py`, 2026-08-15):** classifier mean `p(flood)` on FloodNet test = **0.13** (MEDIC→UAV domain gap; consistent with the "domain gap" limitation); segmenter IoU on FloodNet test = **0.52** (n=47, 401 empty masks skipped); detector avg detections/image on FloodNet = **0.17** (Monpara-trained detector does not generalize to UAV imagery). The segmenter — previously the worst cross-domain offender — is now the only model that transfers well.

**Open item (deliberately deferred):** the victim classifier's fate — no training script or metrics exist, and its labels were derived from the (now-fixed) segmenter (circular). Recommended: add a training script + eval, or downgrade to a documented heuristic.

---

## 1. Executive Verdict

Two of the four models are legitimate and honestly reproducible (classifier, detector). The third (segmenter) originally had a **fabricated/unreproducible headline metric**: the README's "IoU ~0.45" measured **0.05–0.09** with the committed weights and the repo's own eval code, and the `iou_score` metric was provably broken (returns values > 1.0). The fourth (victim classifier) has no training script and no metrics, and is unverifiable. Because the **rescue risk score depends on `water_overlap`, which came from the broken segmenter**, the prioritization engine was built on sand.

**This has been remediated (2026-08-15):** the metric is fixed, the segmenter was **retrained with corrected masks** (IoU 0.30 Sen1Floods11 test / 0.52 FloodNet test, P=0.47–0.63 vs 0.12 before), the pipeline was de-duplicated into a single `run_pipeline()` shared by the API and the Streamlit UI, the API was hardened (auth, upload limits, restricted CORS), a 44-test suite was added, and the docs were reconciled with reality. The system is now **deployable as a decision-support prototype for research purposes**, with the caveats that (a) the victim classifier is unverifiable (no training script, circular labels) and (b) cross-domain performance is weak (classifier `p(flood)`=0.13 on FloodNet, detector 0.17 det/img on FloodNet) — see section 7.

---

## 2. Claim vs. Reality Table

| # | Claim (README / docs) | Verdict | Evidence (reproduced on this machine) |
|---|---|---|---|
| 1 | Classifier F1 ~0.97 / AUC ~0.95 | **TRUE but misleading** | Reproduced F1=0.978, AUC=0.967 (test). However `f1_score()` uses default `pos_label=1` = the **nonflood (majority, 91.6%)** class. Flood-class (the target) F1 is only **0.783** (P=0.722, R=0.855). See finding C-2. |
| 2 | Segmenter IoU ~0.45 ("corrected") | **FALSE / UNREPRODUCIBLE (original); FIXED by retrain** | Original committed weights reproduced IoU **0.069** (Sen1Floods11 test), **0.0095** (FloodNet test). Claimed source ("FloodNet test", `CHAPTER_15:35`) measured 0.0095–0.09. **Retrained (2026-08-15)**: IoU **0.304** (Sen1 test) / **0.518** (FloodNet test). See C-1, §7. |
| 3 | Detector mAP50 0.839 | **TRUE** | Reproduced exactly: **val mAP50 = 0.8386**, test mAP50 = 0.8702, P=0.867, R=0.746. |
| 4 | Victim classifier "—" (no metric) | **HONEST** | No training script exists; weights load and run; class-1=victim semantics unverifiable; labels were derived from the segmenter (circular). See C-4. |
| 5 | Sen1Floods11 "4,461 satellite images" | **FALSE** | Only the HandLabeled subset was processed: **446 chips** (394 with water). `CHAPTER_16:104` already admits this ("materially misrepresents the training data volume"). |
| 6 | "84 GB training data" / WorldFloods trained | **FALSE (partial)** | WorldFloods has **zero** processed masks (`data/processed/worldfloods/` absent). AIFloodSense & WorldFloods are **not** in any training script. Effective training data = Sen1Floods11 (446) + FloodNet (~245 non-empty) + MEDIC + Monpara. |
| 7 | Pipeline runs out of the box, weights committed | **TRUE** | All 4 model files committed (238 MB). Load, eval, and inference verified. |

---

## 3. Findings

### 3.1 CRITICAL

**CRIT-1 — Segmenter headline metric is fabricated (IoU 0.45 → actual ~0.07).**
`README.md:103`, `CHAPTER_15:63`, `CHAPTER_10:171` claim IoU ≈ 0.45 "(corrected)" on FloodNet test. Independent reproduction with the committed `models/segmenter_best.pth` and the repo's own `evaluate_segmenter`/`iou_score` path:

| Eval set | Measured IoU |
|---|---|
| Sen1Floods11 test (used for early stopping) | **0.069** |
| FloodNet test (claimed source) | **0.0095** |
| FloodNet test, water-containing images only | **0.090** |

Precision 0.078 / Recall 0.36 on Sen1Floods11 → the model over-segments massively; ~92% of predicted water pixels are wrong. No reproducible configuration yields 0.45. The committed weights correspond to the **buggy {0,255}-mask training run** (see CRIT-2): with {0,255} targets the *same* predictions report IoU **1.43** (impossible, IoU > 1), which is exactly the inflation mechanism that would have produced a meaningless training-time "high" number.

**CRIT-2 — `iou_score` metric is mathematically broken.**
`utils/metrics.py:37-41`: `(intersection + 1e-6) / (union + 1e-6)` is **not clamped to [0,1]** and returns **1.0 for empty-pred/empty-target** pairs. Empirically: feeding {0,255} masks (the pipeline's actual preprocessing output, `preprocess_floodnet.py:57`, `preprocess_sen1floods11.py:91`, `preprocess_worldfloods.py:74`) returns IoU up to **255** (verified 1.43 on an 80-sample set). This means any training/eval run that fed raw preprocessing masks was optimizing and reporting garbage. It also silently inflates scores on sparse-mask datasets (FloodNet: 90% of masks are empty). Fix: clamp, and evaluate only on non-empty targets.

**CRIT-3 — Risk scoring rests on the broken segmenter.**
`utils/prioritization.py:33` gives `water_overlap` weight 0.25 (the 2nd-largest weight), and the pipeline computes `water_ratio` from the segmenter mask. With segmenter precision ~0.08, every risk score was materially driven by near-random water pixels. **RESOLVED by retrain** — precision is now 0.47–0.63.

**CRIT-4 — On-disk processed data does not match the committed preprocessing scripts (non-reproducible).**
FloodNet processed images are 4000×3000 but masks are **384×384**; the current `preprocess_floodnet.py` would save masks at label resolution. The on-disk data was produced by an *older* version of the scripts. Any claim that "rerun the scripts and you get the trained data" is false. (AUDIT_REPORT.md:35 already flags this discrepancy.)

### 3.2 HIGH

**HIGH-1 — Segmenter training volume is 10× smaller than documented.**
Only the Sen1Floods11 HandLabeled subset (446 chips) was available/used, not the documented 4,461 chips. WorldFloods (76 GB, the largest seg source) produced **zero** processed masks. `CHAPTER_16:104` admits the 4,461 figure "materially misrepresents the training data volume".

**HIGH-2 — Classifier headline F1 is the majority-class F1.**
`utils/metrics.py:71` uses `f1_score(labels, preds)` with default `pos_label=1` → nonflood class. Flood class (the class that matters): **F1 = 0.783**, P = 0.722, R = 0.855. 191 true floods missed and 433 false alarms on test. With 13:1 imbalance this metric hides the model's true weakness.

**HIGH-3 — AIFloodSense is not preprocessed.**
`preprocess_aifloodsense.py` only **verifies** (no image/mask generation); its masks are multi-class `{0, 85, 255}` (not binary water), so `DiceBCELoss` would break if ever used. It is not in any training script (good), but the "processed" directory is misleading. (AUDIT_REPORT Bug 2, still open.)

**HIGH-4 — Monpara preprocessing is missing from the repo.**
`02_data_preprocessing/` has **no `preprocess_monpara.py`** (AUDIT_REPORT.md references one that doesn't exist). `data/processed/monpara/dataset.yaml` hardcodes the absolute path `/home/test1/Flood_Research_Project/...` (machine-specific) — the detector is not trainable on a fresh machine from this repo. **RESOLVED** — `preprocess_monpara.py` added (copies/validates 351/50/100 train/val/test, renames `valid`→`val`), `dataset.yaml` rewritten with relative paths and no `path:` field, and the `train_detector.py` fallback writer updated to match; detector val re-verified (mAP50=0.8386).

**HIGH-5 — No test suite at all.**
Zero tests for the metric math (which is broken — see CRIT-2), prioritization, transforms, or the API contract. The API already contains subtle paths (missing-model fallbacks, victim-classifier `except → 0.5`, video base64 bloat) that a minimal test suite would have caught. **RESOLVED** — `tests/` now has 44 tests covering exactly these.

### 3.3 MEDIUM / LOW

- **MED-1 — 3 copies of the same ~170-line pipeline.** `api.py` `inference()` and `process_image_frame()` were near-identical; `ui.py` was a third copy. **RESOLVED** — all three now share `run_pipeline()` in `07_deployment/pipeline.py`, and model loading is centralized in the same module (`load_all_models()`); `ui.py` renders from the shared result instead of re-implementing inference.
- **MED-2 — MEDIC "nonflood" semantics.** Nonflood = {earthquake, hurricane, fire, landslide, not_disaster}. Hurricane imagery frequently contains flood water; those images are labeled "nonflood" (label noise inherent to the dataset definition, but worth stating).
- **MED-3 — Video endpoint payload.** Per-frame raw + water-overlay + annotated base64 PNGs → multi-MB JSON per frame, unbounded response size. **MITIGATED** — uploads capped (50 MB, ≤1000 frames, formats allow-listed); streaming the frames instead of base64 blobs remains a future improvement.
- **MED-4 — CORS `allow_origins=["*"]`, no auth, no upload size limits** (`api.py:36-40`). Fine for a local research demo; unsafe if ever exposed. **RESOLVED** — Bearer auth via `FLOODVISION_API_TOKEN` (enforced when set; warns otherwise), upload size/pixel/frame limits, format allow-list, CORS restricted to localhost by default (`FLOODVISION_CORS_ORIGINS` to override).
- **MED-5 — Both audit reports are stale.** `07_deployment/audit_report.md` (July 6) and `02_data_preprocessing/AUDIT_REPORT.md` (July 6) describe bugs that the *current* code has fixed: `torch.load(..., weights_only=True)` (now everywhere), detector path `yolo11m_monpara_v2` (ui.py:248), try/except around all three inferences, `device=DEVICE` for YOLO (ui.py:415). Update them or mark resolved, else they mislead future reviewers.
- **LOW-1 — Dead code/config (RESOLVED):** removed unused `VICTIM_WATER_OVERLAP` (`config.py`) and stray `data/processed/index.html`. `data/raw|processed/waterv2` unused dirs remain (gitignored local data).
- **LOW-2 — Loose dependency pins** (`requirements.txt`): `>=` with no upper bounds; `torch.load(weights_only=True)` needs torch ≥ 2.0 (satisfied), but no lockfile/uv, so behavior drifts.
- **LOW-3 — MEDIC 13:1 imbalance** (3,401 flood / 45,528 nonflood in train) — handled via FocalLoss + class weights (good), but eval must report per-class metrics (see HIGH-2).

---

## 4. Reproducibility Scorecard (1–5)

| Model | Train | Eval | Notes |
|---|---|---|---|
| Classifier | 3 | 4 | Data reproducible (84 GB download); no seed pinning; metrics reproduce but wrong class focus. |
| Segmenter | 2 | 3 | On-disk data ≠ current scripts; mask-normalization history murky; committed weights = buggy run. Eval reproduces — and exposes the metric is broken. |
| Detector | 4 | 5 | Monpara is a clean Roboflow export (501 imgs, YOLO labels, val/test present). mAP50 reproduces exactly. `preprocess_monpara.py` added + `dataset.yaml` made machine-independent (2026-08-15). |
| Victim classifier | 1 | 1 | No training script, no labels protocol, no metrics. Weights load only. |

---

## 5. Top 10 Actions (ranked by impact / effort)

1. **Retrain the segmenter** end-to-end with corrected masks ({0,1}) and the fixed metric; re-evaluate on held-out data. (CRIT)
2. **Fix `iou_score`** — clamp to [0,1], exclude empty-target samples, and assert targets ∈ {0,1}. (CRIT, ~1h)
3. **Correct the docs** — README IoU 0.45 → actual; Sen1Floods11 4,461 → 446; update both audit reports to resolved. (HIGH, ~1h)
4. **Report flood-class metrics** for the classifier (F1=0.78) instead of majority-class F1. (HIGH, ~30m)
5. **De-duplicate the pipeline** into one `process_frame()` used by API image, API video, and Streamlit. (MED-1)
6. **Add a minimal test suite** — unit: `iou_score`, `prioritization`, `transforms`; integration: API non-flood short-circuit, missing-model fallback. (HIGH-5)
7. **Add `preprocess_monpara.py`** and make `dataset.yaml` path relative. (HIGH-4) — **DONE 2026-08-15**
8. **Harden the API for any non-local exposure** — auth, upload size limits, restrict CORS, stream video instead of base64. (MED-4/MED-3) — **DONE (auth/limits/CORS); video streaming deferred**
9. **Clean up** dead config, `waterv2`, `data/processed/index.html`. (LOW-1)
10. **Decide the victim classifier's fate** — add a training script + eval, or downgrade it to a documented heuristic. (CRIT-3 dependency)

---

## 6. One-line Answer

**No** — the classifier and detector are real and reproducible, but the segmenter's headline metric is fabricated (actual IoU ~0.07 vs claimed 0.45), the IoU metric itself is provably broken (returns >1.0), and the rescue-prioritization engine depends on that segmenter's water masks, so no operational decision support is safe until the segmentation is rebuilt and every documented number is reconciled with reality.

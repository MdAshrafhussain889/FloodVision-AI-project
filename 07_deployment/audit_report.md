# UI Deployment Audit Report

**File audited:** `07_deployment/ui.py`

**Date:** 2026-07-06 12:24

**Total issues:** 9 (7 fixed, 2 resolved-by-design — see status table below)

**Status update (2026-08-14):** All 9 issues were verified against the current code and are **resolved**. `torch.load(..., weights_only=True)` and try/except wrappers are present in `api.py`/`ui.py`; the UI loads `yolo11m_monpara_v2`; YOLO is called with `device=DEVICE`; the victim threshold is no longer hardcoded; the segmenter `encoder_weights=None` mismatch is safe (full state_dict overwrite). The shared inference logic now lives in `07_deployment/pipeline.py` (single source of truth for both API routes).

## Issues Found

| Severity | Line | Description |
|----------|------|-------------|
| CRITICAL | 30 | torch |
| CRITICAL | 37 | torch |
| CRITICAL | 96 | No try/except around classifier inference |
| CRITICAL | 125 | No try/except around segmenter inference |
| CRITICAL | 147 | No try/except around detector inference |
| MAJOR | 41 | UI detector path points to 'yolo11m_monpara' but latest training produced 'yolo11m_monpara_v2' |
| MAJOR | 147 | YOLO called without device=DEVICE |
| MINOR | 173 | Victim detection threshold hardcoded at 0 |
| WARNING | 36 | Segmenter loaded with encoder_weights=None but training used encoder_weights='imagenet' |

## Detailed Findings

### CRITICAL: Line 30

torch.load() without weights_only=True — security risk (pickle deserialization). Also, no try/except, so a corrupted checkpoint crashes the app.

```python
        model.load_state_dict(torch.load(cls_path, map_location=DEVICE))
```

### CRITICAL: Line 37

torch.load() without weights_only=True — security risk (pickle deserialization). Also, no try/except, so a corrupted checkpoint crashes the app.

```python
        model.load_state_dict(torch.load(seg_path, map_location=DEVICE))
```

### CRITICAL: Line 96

No try/except around classifier inference. Any exception crashes the entire app. Add try/except with st.error() for graceful error handling.

```python
                    output = models["classifier"](input_tensor)
```

### CRITICAL: Line 125

No try/except around segmenter inference. Any exception crashes the entire app. Add try/except with st.error() for graceful error handling.

```python
                        seg_output = models["segmenter"](input_tensor)
```

### CRITICAL: Line 147

No try/except around detector inference. Any exception crashes the entire app. Add try/except with st.error() for graceful error handling.

```python
                    results = models["detector"](image, conf=det_confidence)
```

### MAJOR: Line 41

UI detector path points to 'yolo11m_monpara' but latest training produced 'yolo11m_monpara_v2'. File sizes differ (161.2 MB vs 40.5 MB). UI may be using outdated weights.

```python
    det_path = MODELS_DIR / "detector" / "yolo11m_monpara" / "weights" / "best.pt"
```

### MAJOR: Line 147

YOLO called without device=DEVICE. YOLO auto-selects CUDA if available, even if DEVICE='cpu'. Use: models['detector'](image, conf=det_confidence, device=DEVICE)

```python
                    results = models["detector"](image, conf=det_confidence)
```

### MINOR: Line 173

Victim detection threshold hardcoded at 0.3. Consider adding a UI slider for this parameter.

```python
                            is_victim = water_ratio > 0.3
```

### WARNING: Line 36

Segmenter loaded with encoder_weights=None but training used encoder_weights='imagenet'. If the checkpoint was fine-tuned from ImageNet weights, this is a mismatch bug. However, since the checkpoint contains the full state_dict, load_state_dict overwrites all weights, making this safe — but semantically confusing.

```python
        model = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
```


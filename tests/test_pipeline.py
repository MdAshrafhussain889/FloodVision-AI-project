import sys
from pathlib import Path

import pytest
import torch
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "07_deployment"))

from pipeline import run_pipeline  # noqa: E402


class _Cls(torch.nn.Module):
    """Logits chosen so softmax gives flood_prob == `flood`."""

    def __init__(self, flood):
        super().__init__()
        f = float(flood)
        f = min(max(f, 1e-4), 1 - 1e-4)
        self.logits = torch.log(torch.tensor([f, 1.0 - f]))

    def forward(self, x):
        return self.logits.unsqueeze(0).repeat(x.shape[0], 1)


class _Seg(torch.nn.Module):
    def __init__(self, value=5.0):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0], 1, 384, 384), self.value)


class _Box:
    def __init__(self, xyxy, conf):
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)


class _DetResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _Det:
    def __init__(self, boxes):
        self._boxes = boxes

    def __call__(self, image, conf=None, iou=None, device=None):
        return [_DetResult(self._boxes)]


class _Vic(torch.nn.Module):
    """Always predicts class 1 (victim) with probability `p`."""

    def __init__(self, p=0.99):
        super().__init__()
        p = min(max(float(p), 1e-4), 1 - 1e-4)
        self.logits = torch.log(torch.tensor([1.0 - p, p]))

    def forward(self, x):
        return self.logits.unsqueeze(0).repeat(x.shape[0], 1)


@pytest.fixture
def img():
    return Image.new("RGB", (100, 100), (128, 128, 128))


def box(img, xyxy=(20, 20, 60, 60)):
    return [_Box(xyxy, 0.9)]


class TestNonFloodShortCircuit:
    def test_returns_classification_only(self, img):
        r = run_pipeline(img, classifier=_Cls(0.01), segmenter=_Seg(), detector=_Det([]), victim_classifier=_Vic())
        assert r["classification"]["is_flood"] is False
        assert "detection" not in r
        assert "segmentation" not in r
        assert r["total_time_ms"] >= 0
        assert r["image_width"] == 100

    def test_nonflood_does_not_call_detector(self, img):
        class BoomDet(_Det):
            def __call__(self, *a, **kw):
                raise AssertionError("detector must not run on non-flood")

        run_pipeline(img, classifier=_Cls(0.01), segmenter=_Seg(), detector=BoomDet([]), victim_classifier=_Vic())


class TestFullPipeline:
    def test_structure(self, img):
        r = run_pipeline(img, classifier=_Cls(0.99), segmenter=_Seg(), detector=_Det(box(img)), victim_classifier=_Vic())
        assert r["classification"]["is_flood"] is True
        assert "segmentation" in r
        assert "detection" in r
        assert "prioritization" in r
        assert r["image_width"] == 100 and r["image_height"] == 100
        assert r["total_time_ms"] >= 0

    def test_water_overlap_and_risk(self, img):
        r = run_pipeline(img, classifier=_Cls(0.99), segmenter=_Seg(value=5.0), detector=_Det(box(img)), victim_classifier=_Vic(p=0.99))
        p = r["prioritization"]["ranked_persons"][0]
        # box fully covered by water mask (all 1s) → water_overlap stays 1.0
        # even with bbox dilation
        assert p["water_overlap"] == 1.0
        assert p["is_victim"] is True
        # V2 formula: 0.45*1.0 + 0.25*0.16 + 0.20*0.9 + 0.10*0.99 = 0.769
        # + bonus 0.10 (is_victim + water > 0.5) → 0.869 → 86.9
        assert p["risk_score"] == pytest.approx(86.9)
        assert p["priority"] == "CRITICAL"

    def test_ranked_sorted_desc(self, img):
        det = _Det([
            _Box((10, 10, 30, 30), 0.9),   # small area -> lower size factor
            _Box((5, 5, 95, 95), 0.2),     # large area, low conf
        ])
        r = run_pipeline(img, classifier=_Cls(0.99), segmenter=_Seg(), detector=det, victim_classifier=_Vic())
        scores = [p["risk_score"] for p in r["prioritization"]["ranked_persons"]]
        assert scores == sorted(scores, reverse=True)

    def test_victim_classifier_failure_falls_back(self, img):
        class BrokenVic(_Vic):
            def forward(self, x):
                raise RuntimeError("boom")

        r = run_pipeline(img, classifier=_Cls(0.99), segmenter=_Seg(), detector=_Det(box(img)), victim_classifier=BrokenVic())
        p = r["prioritization"]["ranked_persons"][0]
        # Classifier failed -> victim_prob defaults to 0.0 (auxiliary only)
        assert p["victim_probability"] == 0.0
        # Label is decided by water_overlap, not the classifier.
        # Segmenter value=5.0 -> mask all 1s -> water_overlap=1.0 -> is_victim=True
        assert p["is_victim"] is True
        assert p["water_overlap"] == 1.0
        # V2 formula with victim_prob=0.0: still HIGH/CRITICAL because
        # water_overlap dominates and victim floor applies
        # 0.45*1.0 + 0.25*0.16 + 0.20*0.9 + 0.10*0.0 = 0.67 + bonus 0.10 → 0.77
        assert p["risk_score"] == pytest.approx(77.0)
        assert p["priority"] == "CRITICAL"


class TestMissingModels:
    def test_missing_classifier(self, img):
        assert run_pipeline(img, classifier=None, segmenter=_Seg(), detector=_Det([]), victim_classifier=None) == {"error": "Classifier not loaded"}

    def test_missing_segmenter(self, img):
        assert run_pipeline(img, classifier=_Cls(0.99), segmenter=None, detector=_Det([]), victim_classifier=None) == {"error": "Segmenter not loaded"}

    def test_missing_detector(self, img):
        assert run_pipeline(img, classifier=_Cls(0.99), segmenter=_Seg(), detector=None, victim_classifier=None) == {"error": "Detector not loaded"}

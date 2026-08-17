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
        # box fully covered by water mask
        assert p["water_overlap"] == 1.0
        assert p["is_victim"] is True
        # 0.35*0.99 + 0.30*1.0 + 0.25*0.16 + 0.10*0.9 + 0.10(bonus) = 0.8765 -> 87.7
        assert p["risk_score"] == pytest.approx(87.7)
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
        assert p["victim_probability"] == 0.5
        assert p["is_victim"] is False


class TestMissingModels:
    def test_missing_classifier(self, img):
        assert run_pipeline(img, classifier=None, segmenter=_Seg(), detector=_Det([]), victim_classifier=None) == {"error": "Classifier not loaded"}

    def test_missing_segmenter(self, img):
        assert run_pipeline(img, classifier=_Cls(0.99), segmenter=None, detector=_Det([]), victim_classifier=None) == {"error": "Segmenter not loaded"}

    def test_missing_detector(self, img):
        assert run_pipeline(img, classifier=_Cls(0.99), segmenter=_Seg(), detector=None, victim_classifier=None) == {"error": "Detector not loaded"}

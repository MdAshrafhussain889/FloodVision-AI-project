import torch
import pytest

from utils.metrics import (
    iou_score,
    precision_recall_f1,
    evaluate_classifier,
    evaluate_segmenter,
)


def _bin(t, value=1.0):
    return (t > 0.5).float() * value


class TestIoU:
    def test_perfect_match_is_one(self):
        t = torch.rand(1, 1, 32, 32) > 0.5
        assert iou_score(t.float(), t.float()).item() == 1.0

    def test_disjoint_is_zero(self):
        pred = torch.ones(1, 1, 32, 32) * 10.0  # sigmoid -> 1
        target = torch.zeros(1, 1, 32, 32)
        assert iou_score(pred, target).item() == pytest.approx(0.0, abs=1e-6)

    def test_clamped_never_exceeds_one(self):
        # Regression: {0,255} targets used to yield IoU up to 255x inflated (>1.0)
        pred = torch.rand(1, 1, 32, 32)
        target_255 = (torch.rand(1, 1, 32, 32) > 0.5).float() * 255.0
        assert iou_score(pred, target_255).item() <= 1.0

    def test_255_masks_equal_binary_masks(self):
        torch.manual_seed(0)
        pred = torch.rand(1, 1, 64, 64)
        t = torch.rand(1, 1, 64, 64) > 0.5
        assert iou_score(pred, t.float()).item() == pytest.approx(
            iou_score(pred, t.float() * 255.0).item(), abs=1e-9
        )

    def test_empty_pair_is_one(self):
        assert iou_score(torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)).item() == 1.0


class TestPrecisionRecallF1:
    def test_perfect(self):
        target = torch.ones(1, 1, 16, 16)
        p, r, f = precision_recall_f1(target * 5.0, target)
        assert (p, r, f) == pytest.approx((1.0, 1.0, 1.0))

    def test_all_wrong(self):
        p, r, f = precision_recall_f1(torch.zeros(1, 1, 16, 16), torch.ones(1, 1, 16, 16))
        assert (p, r, f) == pytest.approx((0.0, 0.0, 0.0))


class _DummyModel(torch.nn.Module):
    """Outputs a logit row chosen by the image's first pixel value."""

    def __init__(self, logits):
        super().__init__()
        self.logits = logits  # (n_patterns, n_classes)

    def forward(self, images):
        idx = images[:, 0, 0, 0].long()
        return self.logits[idx]


class TestEvaluateClassifier:
    def _loader(self, labels):
        images = torch.zeros(len(labels), 3, 16, 16)
        for i, lab in enumerate(labels):
            images[i, 0, 0, 0] = lab
        from torch.utils.data import DataLoader, TensorDataset

        return DataLoader(TensorDataset(images, torch.tensor(labels)), batch_size=4)

    def test_per_class_metrics_present(self):
        model = _DummyModel(torch.tensor([[0.9, 0.1], [0.3, 0.7]]))
        out = evaluate_classifier(model, self._loader([0, 1, 0, 1]), "cpu")
        assert set(out["per_class"].keys()) == {0, 1}
        for k in ("precision", "recall", "f1"):
            assert k in out["per_class"][0]
        assert len(out["confusion_matrix"]) == 2

    def test_perfect_prediction(self):
        # image value 0 -> row0 (argmax 0); image value 1 -> row1 (argmax 1)
        model = _DummyModel(torch.tensor([[0.9, 0.1], [0.1, 0.9]]))
        out = evaluate_classifier(model, self._loader([1, 0, 1, 0]), "cpu")
        assert out["f1"] == 1.0
        assert out["macro_f1"] == 1.0
        assert out["auc"] == 1.0
        assert out["per_class"][0]["f1"] == 1.0
        assert out["per_class"][1]["f1"] == 1.0

    def test_macro_f1_suppresses_imbalance(self):
        # 3 nonflood (label 1), 1 flood (label 0); model always predicts 1.
        # Binary (class-1) F1 = 0.8571 (P=0.75, R=1.0); macro-F1 averages in
        # the missed flood class -> 0.4286.
        model = _DummyModel(torch.tensor([[0.1, 0.9], [0.1, 0.9]]))
        out = evaluate_classifier(model, self._loader([0, 1, 1, 1]), "cpu")
        assert out["f1"] == pytest.approx(6 / 7)  # majority class only
        assert out["macro_f1"] == pytest.approx(3 / 7)  # floods fully missed


class _FakeModel(torch.nn.Module):
    def __init__(self, pred):
        super().__init__()
        self.pred = pred

    def forward(self, x):
        return self.pred


class TestEvaluateSegmenter:
    def test_empty_targets_skipped(self):
        # 2 samples: one empty mask, one non-empty. Only the non-empty counts.
        masks = torch.tensor([
            [[[0.0, 0.0], [0.0, 0.0]]],
            [[[1.0, 1.0], [1.0, 1.0]]],
        ])
        images = torch.zeros(2, 3, 2, 2)
        from torch.utils.data import DataLoader, TensorDataset

        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        model = _FakeModel(torch.ones(2, 1, 2, 2) * 5.0)
        out = evaluate_segmenter(model, loader, "cpu")
        assert out["samples"] == 1
        assert out["skipped_empty_masks"] == 1
        assert out["mean_iou"] == 1.0

    def test_all_empty_reports_zero(self):
        masks = torch.zeros(2, 1, 2, 2)
        images = torch.zeros(2, 3, 2, 2)
        from torch.utils.data import DataLoader, TensorDataset

        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        model = _FakeModel(torch.ones(2, 1, 2, 2) * 5.0)
        out = evaluate_segmenter(model, loader, "cpu")
        assert out["mean_iou"] == 0.0

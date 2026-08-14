import numpy as np
import torch
from PIL import Image

from utils.transforms import SegTrainTransform, SegValTransform, get_class_weight


def _img(h=64, w=64):
    return Image.fromarray(np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))


def _mask(h=64, w=64):
    arr = np.zeros((h, w), dtype=np.uint8)
    arr[: h // 2] = 255
    return Image.fromarray(arr)


class TestSegTransforms:
    def test_val_output_shape(self):
        img, mask = _img(), _mask()
        t = SegValTransform(img_size=32)
        image_t, mask_t = t(img, mask)
        assert image_t.shape == (3, 32, 32)
        assert mask_t.shape == (32, 32)

    def test_mask_normalized_to_0_1(self):
        _, mask = SegValTransform(img_size=32)(_img(), _mask())
        assert float(mask.max()) == 1.0
        assert float(mask.min()) == 0.0
        assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}

    def test_train_augments_keep_shape(self):
        t = SegTrainTransform(img_size=32)
        image_t, mask_t = t(_img(), _mask())
        assert image_t.shape == (3, 32, 32)
        assert mask_t.shape == (32, 32)


class TestGetClassWeight:
    def test_weights_normalized(self):
        w = get_class_weight([0, 0, 0, 1, 1])
        assert abs(float(w.sum()) - 2.0) < 1e-6  # sums to num_classes
        assert float(w[0]) < float(w[1])  # rarer class weighted higher

    def test_handles_missing_classes(self):
        w = get_class_weight([0, 0, 0, 1, 1])
        assert torch.isfinite(w).all()

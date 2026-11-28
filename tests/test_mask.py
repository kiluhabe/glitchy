import numpy as np

from glitchy.mask import feather_mask


def test_mask_inside_frame():
    (x, y, w, h), alpha = feather_mask((100, 100, 50, 50), (400, 300))
    assert (x, y, w, h) == (90, 90, 70, 70)
    assert alpha.shape == (70, 70) and alpha.dtype == np.float32
    assert alpha[35, 35] == 1.0
    assert alpha[0, 35] < alpha[5, 35] < alpha[35, 35]


def test_mask_feather_and_clip():
    (x, y, w, h), alpha = feather_mask((380, -20, 60, 60), (400, 300))
    assert x >= 0 and y == 0
    assert x + w == 400 and y + h <= 300
    assert alpha.shape == (h, w)
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0


def test_mask_fully_outside():
    (_, _, w, h), alpha = feather_mask((500, 500, 40, 40), (400, 300))
    assert w * h == 0
    assert alpha.size == 0


def test_mask_tiny_bbox():
    (_, _, w, h), alpha = feather_mask((10, 10, 1, 1), (400, 300))
    assert alpha.shape == (h, w)
    assert np.isfinite(alpha).all()

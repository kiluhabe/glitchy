import time

import numpy as np
import pytest

from glitchy.effects import pixelsort
from glitchy.effects.params import base_params


def rng():
    return np.random.default_rng(0)


def gradient_noise(h, w, dtype):
    top = np.iinfo(dtype).max
    x = np.linspace(0, top, w)[None, :, None]
    noise = rng().uniform(-0.2 * top, 0.2 * top, (h, w, 3))
    return np.clip(x + noise, 0, top).astype(dtype)


def test_pixelsort_permutes_rows():
    roi = rng().integers(0, 65535, (40, 60, 3), dtype=np.uint16)
    out = pixelsort.apply(roi, base_params("pixelsort", 0.9), rng())
    assert out.shape == roi.shape and out.dtype == roi.dtype
    for y in range(roi.shape[0]):
        before = sorted(map(tuple, roi[y]))
        after = sorted(map(tuple, out[y]))
        assert before == after


def test_pixelsort_changes_something():
    roi = gradient_noise(40, 60, np.uint8)
    out = pixelsort.apply(roi, base_params("pixelsort", 0.8), rng())
    assert not np.array_equal(out, roi)


def test_pixelsort_does_not_mutate_input():
    roi = gradient_noise(20, 30, np.uint8)
    copy = roi.copy()
    pixelsort.apply(roi, base_params("pixelsort", 0.8), rng())
    assert np.array_equal(roi, copy)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_pixelsort_identity_at_zero(dtype):
    roi = gradient_noise(20, 30, dtype)
    out = pixelsort.apply(roi, base_params("pixelsort", 0.0), rng())
    assert np.array_equal(out, roi)
    assert out.dtype == dtype


@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 7, 3), (7, 1, 3), (5, 0, 3), (0, 5, 3)])
def test_pixelsort_tiny_roi(shape):
    roi = np.full(shape, 128, dtype=np.uint8)
    out = pixelsort.apply(roi, base_params("pixelsort", 1.0), rng())
    assert out.shape == shape


def test_pixelsort_speed_full_hd():
    roi = gradient_noise(1080, 1920, np.uint16)
    params = base_params("pixelsort", 0.8)
    start = time.perf_counter()
    pixelsort.apply(roi, params, rng())
    elapsed = time.perf_counter() - start
    print(f"pixelsort 1920x1080 uint16: {elapsed * 1000:.0f} ms")
    assert elapsed < 1.0

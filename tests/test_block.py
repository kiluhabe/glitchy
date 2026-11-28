import numpy as np

from glitchy.effects.block import apply
from glitchy.effects.params import base_params
from glitchy.mask import mosaic


def mosaic_roi(dtype=np.uint16):
    rng = np.random.default_rng(0)
    top = np.iinfo(dtype).max
    return mosaic(rng.integers(0, top, (60, 80, 3), dtype=dtype), block=10, offset=(0, 0))


def test_block_at_zero_is_identity_on_the_mosaic():
    roi = mosaic_roi()
    out = apply(roi, base_params("block", 0.0), np.random.default_rng(1), block=10)
    assert np.array_equal(out, roi)


def test_block_at_full_glitches_and_keeps_type():
    roi = mosaic_roi(np.uint8)
    out = apply(roi, base_params("block", 1.0), np.random.default_rng(1), block=10)
    assert out.dtype == np.uint8 and out.shape == roi.shape
    assert not np.array_equal(out, roi)


def test_block_seeded_is_reproducible():
    roi = mosaic_roi()
    p = base_params("block", 0.7)
    a = apply(roi, p, np.random.default_rng(3), block=10)
    b = apply(roi, p, np.random.default_rng(3), block=10)
    assert np.array_equal(a, b)

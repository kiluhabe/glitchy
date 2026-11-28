import numpy as np
import pytest

from glitchy.effects import EFFECTS, displace, pixelsort
from glitchy.effects.params import base_params


def rng():
    return np.random.default_rng(0)


def test_effects_registry():
    assert EFFECTS == {"pixelsort": pixelsort.apply, "displace": displace.apply}


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_displace_identity_at_zero(dtype):
    roi = rng().integers(0, np.iinfo(dtype).max, (20, 30, 3)).astype(dtype)
    out = displace.apply(roi, base_params("displace", 0.0), rng())
    assert np.array_equal(out, roi)


def test_displace_preserves_dtype_shape():
    roi = rng().integers(0, 65535, (40, 50, 3)).astype(np.uint16)
    out = displace.apply(roi, base_params("displace", 0.8), rng())
    assert out.shape == roi.shape and out.dtype == np.uint16
    assert not np.array_equal(out, roi)


def test_displace_bounded_shift():
    h, w = 60, 200
    cols = np.arange(w, dtype=np.uint16) * 100
    roi = np.repeat(np.broadcast_to(cols[None, :, None], (h, w, 3)), 1, axis=0).copy()
    params = base_params("displace", 1.0)
    out = displace.apply(roi, params, rng())
    src_col = out[..., 0].astype(np.float64) / 100
    shift = np.abs(src_col - np.arange(w)[None, :])
    assert shift.max() <= params.values["amp"] * w + 1


@pytest.mark.parametrize("shape", [(1, 1, 3), (2, 2, 3), (1, 9, 3), (0, 4, 3)])
def test_displace_tiny_roi(shape):
    roi = np.full(shape, 1000, dtype=np.uint16)
    out = displace.apply(roi, base_params("displace", 1.0), rng())
    assert out.shape == shape

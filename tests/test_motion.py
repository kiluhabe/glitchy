import numpy as np

from glitchy.effects.params import base_params
from glitchy.motion import MOTIONS, Jitter


def series(seed: int, n: int = 200):
    jitter = Jitter(np.random.default_rng(seed))
    base = base_params("displace", 0.7)
    return base, [jitter.frame_params(base) for _ in range(n)]


def test_motions_registry():
    assert isinstance(MOTIONS["jitter"](np.random.default_rng(0)), Jitter)


def test_jitter_deterministic():
    _, a = series(42)
    _, b = series(42)
    assert [p.values for p in a] == [p.values for p in b]


def test_jitter_varies():
    base, frames = series(1)
    assert len({p.values["amp"] for p in frames}) > 1
    assert any(p.values["amp"] != base.values["amp"] for p in frames)


def test_jitter_continuous():
    base, frames = series(7)
    for key, width in base.jitter.items():
        lo, hi = base.bounds[key]
        values = [base.values[key]] + [p.values[key] for p in frames]
        for prev, cur in zip(values, values[1:]):
            assert abs(cur - prev) <= 0.6 * width + 1e-9
        for v in values:
            assert base.values[key] - width - 1e-9 <= v <= base.values[key] + width + 1e-9
            assert lo <= v <= hi


def test_jitter_zero_intensity_is_static():
    jitter = Jitter(np.random.default_rng(0))
    base = base_params("pixelsort", 0.0)
    for _ in range(10):
        assert jitter.frame_params(base).values == base.values

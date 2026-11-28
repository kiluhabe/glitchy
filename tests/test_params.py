import numpy as np
import pytest

from glitchy.effects.params import EFFECT_NAMES, base_params
from glitchy.errors import UsageError


@pytest.mark.parametrize("effect", EFFECT_NAMES)
def test_base_params_monotonic(effect):
    steps = [base_params(effect, i) for i in np.linspace(0, 1, 11)]
    for prev, cur in zip(steps, steps[1:]):
        for key in cur.values:
            assert cur.values[key] >= prev.values[key]
            assert cur.jitter[key] >= prev.jitter[key]
    top = steps[-1]
    for key, value in top.values.items():
        lo, hi = top.bounds[key]
        assert lo <= value <= hi


@pytest.mark.parametrize("effect", EFFECT_NAMES)
def test_base_params_zero_is_noop(effect):
    params = base_params(effect, 0.0)
    assert all(v == 0 for v in params.jitter.values())
    assert params.values[params.strength_key] == 0


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_base_params_rejects_out_of_range(value):
    with pytest.raises(UsageError):
        base_params("pixelsort", value)


def test_base_params_rejects_unknown_effect():
    with pytest.raises(UsageError):
        base_params("blur", 0.5)

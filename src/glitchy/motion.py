from collections.abc import Callable

import numpy as np

from glitchy.effects.params import BaseParams, FrameParams

# Mean-reverting random walk (Ornstein-Uhlenbeck style), both terms scaled by
# the per-key jitter width so a single step stays below 0.6 * width.
_REVERT = 0.1
_NOISE = 0.15
_NOISE_CLIP = 3.0


class Jitter:
    def __init__(self, rng: np.random.Generator):
        self._rng = rng
        self._offsets: dict[str, float] = {}

    def frame_params(self, base: BaseParams) -> FrameParams:
        values = {}
        for key, value in base.values.items():
            width = base.jitter[key]
            offset = self._offsets.get(key, 0.0)
            noise = float(np.clip(self._rng.standard_normal(), -_NOISE_CLIP, _NOISE_CLIP))
            offset = float(np.clip(offset * (1 - _REVERT) + noise * _NOISE * width, -width, width))
            self._offsets[key] = offset
            lo, hi = base.bounds[key]
            values[key] = float(np.clip(value + offset, lo, hi))
        return base.with_values(values)


MOTIONS: dict[str, Callable[[np.random.Generator], Jitter]] = {"jitter": Jitter}

from collections.abc import Callable

import numpy as np

from glitchy.effects import block, displace, pixelsort
from glitchy.effects.params import FrameParams

# (mosaicked roi, params, rng, block size in px) -> glitched roi
Effect = Callable[[np.ndarray, FrameParams, np.random.Generator, int], np.ndarray]

EFFECTS: dict[str, Effect] = {
    "block": block.apply,
    "pixelsort": lambda roi, params, rng, _block: pixelsort.apply(roi, params, rng),
    "displace": lambda roi, params, rng, _block: displace.apply(roi, params, rng),
}

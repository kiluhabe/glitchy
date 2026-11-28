from collections.abc import Callable

import numpy as np

from glitchy.effects import displace, pixelsort
from glitchy.effects.params import FrameParams

Effect = Callable[[np.ndarray, FrameParams, np.random.Generator], np.ndarray]

EFFECTS: dict[str, Effect] = {
    "pixelsort": pixelsort.apply,
    "displace": displace.apply,
}

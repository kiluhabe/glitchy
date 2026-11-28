from dataclasses import dataclass, replace

from glitchy.errors import UsageError
from glitchy.names import EFFECT_NAMES, MOTION_NAMES  # noqa: F401  (re-exported)

JITTER_RATIO = 0.3

# key -> (value at intensity 0, value at intensity 1). Every range rises with
# intensity, and at 0 every effect is an identity: the mosaic underneath is
# what anonymises, the effect only styles it.
_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "block": {
        "shift": (0.0, 0.5),  # RGB split, as a fraction of the block size
        "tint": (0.0, 0.2),  # probability that a block is colour-tinted
        "rows": (0.0, 0.4),  # probability that a row of blocks is shifted
    },
    "pixelsort": {
        "band": (0.0, 0.8),  # width of the sorted luma band, centered on mid-grey
        "max_run": (0.05, 1.0),  # longest sorted run, as a fraction of ROI width
    },
    "displace": {
        "amp": (0.0, 0.15),  # max displacement, as a fraction of ROI width
        "freq": (2.0, 12.0),  # noise grid cells across the ROI
        "bands": (0.0, 0.5),  # probability that a scanline band is shifted
    },
}
_STRENGTH_KEY = {"block": "tint", "pixelsort": "band", "displace": "amp"}



@dataclass(frozen=True)
class BaseParams:
    effect: str
    intensity: float
    values: dict[str, float]
    jitter: dict[str, float]  # max deviation from the base value, per key
    bounds: dict[str, tuple[float, float]]
    strength_key: str

    def with_values(self, values: dict[str, float]) -> "BaseParams":
        return replace(self, values=values)


FrameParams = BaseParams


def base_params(effect: str, intensity: float) -> BaseParams:
    if effect not in _RANGES:
        raise UsageError(f"unknown effect: {effect} (choose from {', '.join(EFFECT_NAMES)})")
    if not 0.0 <= intensity <= 1.0:
        raise UsageError(f"intensity must be within 0.0-1.0, got {intensity}")
    ranges = _RANGES[effect]
    values = {k: lo + (hi - lo) * intensity for k, (lo, hi) in ranges.items()}
    jitter = {k: (hi - lo) * intensity * JITTER_RATIO for k, (lo, hi) in ranges.items()}
    return BaseParams(
        effect=effect,
        intensity=intensity,
        values=values,
        jitter=jitter,
        bounds=dict(ranges),
        strength_key=_STRENGTH_KEY[effect],
    )

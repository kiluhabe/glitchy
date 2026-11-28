import cv2
import numpy as np

from glitchy.effects.params import FrameParams

_VERTICAL_RATIO = 0.25  # glitches read as horizontal tearing; keep dy small


def _noise_field(h: int, w: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    gw = max(2, cells)
    gh = max(2, round(cells * h / w))
    coarse = rng.uniform(-1, 1, (gh, gw, 2)).astype(np.float32)
    # cubic upsampling overshoots slightly; clip to keep the amplitude bound
    return np.clip(cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC), -1, 1)


def _band_shift(h: int, amp_px: float, prob: float, rng: np.random.Generator) -> np.ndarray:
    shift = np.zeros(h, dtype=np.float32)
    max_band = max(2, h // 10)
    y = 0
    while y < h:
        band = int(rng.integers(2, max_band + 1))
        if rng.random() < prob:
            shift[y : y + band] = rng.uniform(-amp_px, amp_px)
        y += band
    return shift


def apply(roi: np.ndarray, params: FrameParams, rng: np.random.Generator) -> np.ndarray:
    h, w = roi.shape[:2]
    amp_px = params.values["amp"] * w
    if h == 0 or w == 0 or amp_px <= 0:
        return roi.copy()

    noise = _noise_field(h, w, round(params.values["freq"]), rng)
    dx = noise[..., 0] * amp_px + _band_shift(h, amp_px, params.values["bands"], rng)[:, None]
    dx = np.clip(dx, -amp_px, amp_px)
    dy = noise[..., 1] * amp_px * _VERTICAL_RATIO

    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        roi, xs + dx, ys + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )

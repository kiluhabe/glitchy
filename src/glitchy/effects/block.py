import numpy as np

from glitchy.effects.params import FrameParams

# per-channel gains of compressed-video style colour faults: cyan, magenta,
# green, washed out
_TINTS = np.array(
    [[0.55, 1.05, 1.1], [1.1, 0.55, 1.05], [0.7, 1.1, 0.7], [1.2, 1.2, 1.2]], dtype=np.float32
)


def apply(roi: np.ndarray, params: FrameParams, rng: np.random.Generator, block: int) -> np.ndarray:
    """Glitch an already mosaicked ROI: tinted blocks, shifted block rows, RGB split."""
    h, w = roi.shape[:2]
    shift, tint, rows = params.values["shift"], params.values["tint"], params.values["rows"]
    if h == 0 or w == 0 or (shift <= 0 and tint <= 0 and rows <= 0):
        return roi.copy()

    top = np.iinfo(roi.dtype).max
    out = roi.astype(np.float32)
    gh, gw = -(-h // block), -(-w // block)

    picked = rng.random((gh, gw)) < tint
    gains = np.ones((gh, gw, 3), dtype=np.float32)
    gains[picked] = _TINTS[rng.integers(0, len(_TINTS), int(picked.sum()))]
    out *= np.repeat(np.repeat(gains, block, axis=0), block, axis=1)[:h, :w]

    for r in np.flatnonzero(rng.random(gh) < rows):
        step = int(rng.choice([-2, -1, 1, 2])) * max(1, block // 2)
        out[r * block : (r + 1) * block] = np.roll(out[r * block : (r + 1) * block], step, axis=1)

    k = round(shift * block)
    if k:
        out[..., 0] = np.roll(out[..., 0], k, axis=1)
        out[..., 2] = np.roll(out[..., 2], -k, axis=1)
    return np.clip(np.rint(out), 0, top).astype(roi.dtype)

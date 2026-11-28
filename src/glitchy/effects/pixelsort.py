import numpy as np

from glitchy.effects.params import FrameParams

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def apply(roi: np.ndarray, params: FrameParams, rng: np.random.Generator) -> np.ndarray:
    h, w = roi.shape[:2]
    band = params.values["band"]
    if h == 0 or w == 0 or band <= 0:
        return roi.copy()

    luma = (roi.astype(np.float32) @ _LUMA) / np.iinfo(roi.dtype).max
    mask = np.abs(luma - 0.5) < band / 2

    # Give every pixel a group id that never decreases in row-major order:
    # unmasked pixels get a group of their own (so they stay put), masked runs
    # share one group per max_len chunk. lexsort by (luma, group) then sorts
    # only inside runs while keeping every group at its original place.
    max_len = max(1, int(params.values["max_run"] * w))
    cols = np.broadcast_to(np.arange(w), (h, w))
    prev = np.zeros_like(mask)
    prev[:, 1:] = mask[:, :-1]
    run_start = mask & (~prev | (cols == 0))
    start_col = np.where(run_start, cols, 0)
    np.maximum.accumulate(start_col, axis=1, out=start_col)
    pos = cols - start_col
    new_group = ~mask | (pos % max_len == 0) | (cols == 0)
    group = np.cumsum(new_group.ravel())

    # Unmasked pixels are singleton groups, so only masked pixels need sorting.
    # Pack (group, 16-bit luma) into one int64 key: one argsort beats lexsort.
    idx = np.flatnonzero(mask)
    key = (group[idx].astype(np.int64) << 16) | (luma.ravel()[idx] * 65535).astype(np.int64)
    order = np.arange(h * w)
    order[idx] = idx[np.argsort(key)]
    return roi.reshape(-1, roi.shape[2])[order].reshape(roi.shape)

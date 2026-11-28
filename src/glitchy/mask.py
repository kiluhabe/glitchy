import numpy as np


def _ramp(n: int, start: int, full: int, feather: float) -> np.ndarray:
    # distance of each pixel center to the nearest edge of the unclipped rect
    pos = np.arange(start, start + n, dtype=np.float32) + 0.5
    dist = np.minimum(pos, full - pos)
    return np.clip(dist / feather, 0.0, 1.0)


def feather_mask(
    bbox_px: tuple[int, int, int, int],
    frame_wh: tuple[int, int],
    margin: float = 0.2,
    feather: float = 0.15,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Return the ROI (clipped to the frame) and its float32 alpha in 0-1."""
    bx, by, bw, bh = bbox_px
    fw, fh = frame_wh
    mx, my = round(bw * margin), round(bh * margin)
    rx, ry, rw, rh = bx - mx, by - my, bw + 2 * mx, bh + 2 * my

    x0, y0 = max(rx, 0), max(ry, 0)
    x1, y1 = min(rx + rw, fw), min(ry + rh, fh)
    w, h = max(0, x1 - x0), max(0, y1 - y0)
    if w == 0 or h == 0:
        return (x0, y0, w, h), np.zeros((h, w), dtype=np.float32)

    f = max(1.0, feather * max(rw, rh))
    ax = _ramp(w, x0 - rx, rw, f)
    ay = _ramp(h, y0 - ry, rh, f)
    return (x0, y0, w, h), np.outer(ay, ax)

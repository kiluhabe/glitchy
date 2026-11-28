import math

import numpy as np


def block_region(
    bbox_px: tuple[int, int, int, int],
    frame_wh: tuple[int, int],
    cells: int,
    scale: float = 1.4,
) -> tuple[tuple[int, int, int, int], int, tuple[int, int]]:
    """Return the region to anonymise (clipped to the frame), its block size and
    how far the region starts into its first block.

    The box is scaled about its centre and snapped outward to a grid of square
    blocks anchored at the scaled box, so the grid moves with the face instead
    of sliding over it (a sliding grid leaks detail across frames).
    """
    bx, by, bw, bh = bbox_px
    fw, fh = frame_wh
    gw, gh = bw * scale, bh * scale
    gx, gy = round(bx + bw / 2 - gw / 2), round(by + bh / 2 - gh / 2)
    block = max(2, math.ceil(gw / cells))
    rw, rh = math.ceil(gw / block) * block, math.ceil(gh / block) * block

    x0, y0 = max(gx, 0), max(gy, 0)
    x1, y1 = min(gx + rw, fw), min(gy + rh, fh)
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0)), block, ((x0 - gx) % block, (y0 - gy) % block)


def mosaic(roi: np.ndarray, block: int, offset: tuple[int, int]) -> np.ndarray:
    """Replace each grid block with its mean colour.

    offset is how far roi starts into its first block, so partial blocks at a
    clipped frame edge average only the pixels that exist.
    """
    h, w = roi.shape[:2]
    ox, oy = offset
    cols, rows = math.ceil((w + ox) / block), math.ceil((h + oy) / block)
    padded = np.full((rows * block, cols * block, roi.shape[2]), np.nan, dtype=np.float32)
    padded[oy : oy + h, ox : ox + w] = roi
    means = np.nanmean(padded.reshape(rows, block, cols, block, -1), axis=(1, 3))
    big = np.repeat(np.repeat(means, block, axis=0), block, axis=1)[oy : oy + h, ox : ox + w]
    return np.rint(big).astype(roi.dtype)

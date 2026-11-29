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


def block_cells(length: int, block: int, offset: int, small: int) -> tuple[np.ndarray, int]:
    """Split a region's blocks along one axis into cells for drawing each block
    `small` cells wide; returns the cell widths and how many cells the region
    starts into its first block.

    Block edges stay cell edges, so a downscaled mosaic keeps the exact grid.
    """
    edges = [0, *range(block - offset, length, block), length]
    widths = []
    for width in np.diff(edges):
        n = max(1, round(width * small / block))
        widths.append(np.diff(np.round(np.linspace(0, width, n + 1)).astype(int)))
    return np.concatenate(widths), (small - len(widths[0])) % small


def mosaic(roi: np.ndarray, block: int, offset: tuple[int, int]) -> np.ndarray:
    """Replace each grid block with its mean colour.

    offset is how far roi starts into its first block, so partial blocks at a
    clipped frame edge average only the pixels that exist.
    """
    h, w = roi.shape[:2]
    ox, oy = offset
    ys = np.arange(-oy, h, block)
    xs = np.arange(-ox, w, block)
    ys[0], xs[0] = 0, 0
    sums = np.add.reduceat(np.add.reduceat(roi, ys, axis=0, dtype=np.float64), xs, axis=1)
    heights, widths = np.diff(np.append(ys, h)), np.diff(np.append(xs, w))
    means = sums / (heights[:, None, None] * widths[None, :, None])
    big = np.repeat(np.repeat(np.rint(means).astype(roi.dtype), heights, axis=0), widths, axis=1)
    return big

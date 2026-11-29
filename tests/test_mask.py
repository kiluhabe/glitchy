import numpy as np

from glitchy.mask import block_cells, block_region, mosaic


def test_region_covers_scaled_box_on_a_block_grid():
    # 100x80 box, 1.4x -> 140x112 centred on (150, 140); 4 cells -> 35 px blocks
    (x, y, w, h), bs, offset = block_region((100, 100, 100, 80), (1000, 1000), cells=4, scale=1.4)
    assert bs == 35 and offset == (0, 0)
    assert w % bs == 0 and h % bs == 0
    assert x <= 80 and y <= 84 and x + w >= 220 and y + h >= 196


def test_region_clipped_at_frame_edge():
    (x, y, w, h), bs, (ox, oy) = block_region((380, -20, 60, 60), (400, 300), cells=6)
    assert x + w == 400 and y == 0 and w > 0 and h > 0
    assert ox == 0 and 0 < oy < bs  # clipped at the top: starts inside a block


def test_region_outside_frame_is_empty():
    (_, _, w, h), _, _ = block_region((500, 500, 40, 40), (400, 300), cells=6)
    assert w == 0 or h == 0


def test_mosaic_blocks_are_constant_means():
    rng = np.random.default_rng(0)
    roi = rng.integers(0, 65535, (8, 12, 3), dtype=np.uint16)
    out = mosaic(roi, block=4, offset=(0, 0))
    assert out.dtype == roi.dtype and out.shape == roi.shape
    for by in range(2):
        for bx in range(3):
            tile = out[by * 4 : by * 4 + 4, bx * 4 : bx * 4 + 4]
            assert (tile == tile[0, 0]).all()
            expected = roi[by * 4 : by * 4 + 4, bx * 4 : bx * 4 + 4].reshape(-1, 3).mean(0)
            assert np.allclose(tile[0, 0], expected, atol=1)


def test_mosaic_offset_aligns_grid_to_region_origin():
    # an roi clipped 3 px into its first block: the first block is 1 px wide
    roi = np.arange(10 * 9 * 3, dtype=np.uint16).reshape(10, 9, 3)
    out = mosaic(roi, block=4, offset=(3, 0))
    assert (out[:4, 0] == out[0, 0]).all()
    assert not (out[0, 0] == out[0, 1]).all()
    assert (out[:4, 1:5] == out[0, 1]).all()


def test_mosaic_matches_reference_on_odd_sizes_and_offsets():
    rng = np.random.default_rng(1)
    roi = rng.integers(0, 255, (23, 37, 3), dtype=np.uint8)
    block, (ox, oy) = 6, (4, 1)
    out = mosaic(roi, block=block, offset=(ox, oy))
    ys = (np.arange(23) + oy) // block
    xs = (np.arange(37) + ox) // block
    for gy in np.unique(ys):
        for gx in np.unique(xs):
            cell = roi[ys == gy][:, xs == gx]
            assert np.allclose(out[ys == gy][:, xs == gx], cell.reshape(-1, 3).mean(0), atol=0.51)


def boundaries(widths):
    return set(np.cumsum(widths).tolist())


def test_block_cells_split_each_block_and_keep_its_edges():
    # region of 1000 px starting 37 px into a 150 px block, drawn at 32 px a block
    widths, offset = block_cells(1000, 150, 37, 32)
    assert widths.sum() == 1000 and widths.min() >= 1
    block_edges = {150 - 37 + 150 * i for i in range(6)} | {1000}
    assert block_edges <= boundaries(widths)
    first = np.searchsorted(np.cumsum(widths), 150 - 37) + 1
    assert offset == 32 - first
    full = widths[first : first + 32]
    assert full.sum() == 150 and full.max() - full.min() <= 1


def test_block_cells_keep_a_one_pixel_sliver_one_pixel_wide():
    widths, offset = block_cells(301, 150, 149, 32)
    assert widths[0] == 1 and offset == 31
    assert {1, 151, 301} <= boundaries(widths)

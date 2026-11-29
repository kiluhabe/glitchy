import subprocess
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from glitchy.probe import VideoInfo, probe
from glitchy.yuv import ColorModel, Yuv420, even_region, read_rgb, write_rgb

HLG = VideoInfo(
    codec="hevc", width=320, height=240, fps=Fraction(30), frame_count=60, bit_depth=10,
    pix_fmt="yuv420p10le", color_primaries="bt2020", color_transfer="arib-std-b67",
    color_space="bt2020nc", color_range="tv", rotation=0, audio_streams=(),
)


def blank(info: VideoInfo, y: int, u: int, v: int) -> Yuv420:
    frame = Yuv420.empty(info.width, info.height, info.bit_depth)
    frame.y[:], frame.u[:], frame.v[:] = y, u, v
    return frame


def test_planes_view_one_buffer():
    frame = Yuv420.empty(6, 4, 10)
    assert frame.y.shape == (4, 6) and frame.u.shape == (2, 3) and frame.v.shape == (2, 3)
    assert frame.y.dtype == np.uint16
    frame.v[1, 2] = 7
    assert frame.data[-1] == 7
    assert frame.data.nbytes == 6 * 4 * 3 // 2 * 2


def test_limited_range_white_and_black():
    model = ColorModel.from_info(HLG)
    rgb = read_rgb(blank(HLG, 940, 512, 512), (0, 0, 4, 4), model)
    assert rgb.dtype == np.uint16 and rgb.shape == (4, 4, 3)
    assert (rgb == 65535).all()
    assert (read_rgb(blank(HLG, 64, 512, 512), (0, 0, 4, 4), model) == 0).all()


def test_write_rgb_round_trips_codes():
    model = ColorModel.from_info(HLG)
    rng = np.random.default_rng(0)
    frame = Yuv420.empty(HLG.width, HLG.height, 10)
    frame.y[:] = rng.integers(200, 800, frame.y.shape)
    frame.u[:] = rng.integers(450, 570, frame.u.shape)
    frame.v[:] = rng.integers(450, 570, frame.v.shape)
    before = [p.copy() for p in (frame.y, frame.u, frame.v)]
    region = (10, 20, 100, 60)
    write_rgb(frame, region, read_rgb(frame, region, model), model)
    for a, b in zip(before, (frame.y, frame.u, frame.v)):
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_write_rgb_touches_only_the_region():
    model = ColorModel.from_info(HLG)
    frame = blank(HLG, 500, 512, 512)
    write_rgb(frame, (10, 20, 40, 30), np.zeros((30, 40, 3), np.uint16), model)
    assert (frame.y[20:50, 10:50] == 64).all()
    frame.y[20:50, 10:50] = 500
    assert (frame.y == 500).all()
    assert (frame.u[10:25, 5:25] == 512).all() and frame.u[0, 0] == 512


def test_even_region_expands_outward_and_clips():
    assert even_region((3, 5, 10, 7), (320, 240)) == (2, 4, 12, 8)
    assert even_region((2, 4, 10, 8), (320, 240)) == (2, 4, 10, 8)
    assert even_region((311, 0, 9, 3), (320, 240)) == (310, 0, 10, 4)


def test_unknown_matrix_falls_back_like_ffmpeg():
    assert ColorModel.from_info(replace(HLG, color_space=None, color_range=None)) == ColorModel.from_info(
        replace(HLG, color_space="smpte170m", color_range="tv")
    )


def ffmpeg_frame(path, pix_fmt, extra_vf=None) -> bytes:
    vf = ["-vf", extra_vf] if extra_vf else []
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", *vf, "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    return subprocess.run(cmd, capture_output=True, check=True).stdout


@pytest.mark.slow
@pytest.mark.parametrize(
    "kind,kwargs",
    [("hlg", dict(codec="hevc", bit_depth=10, hlg=True)), ("sdr", dict())],
)
def test_read_rgb_matches_ffmpeg_conversion(make_video, kind, kwargs):
    src = make_video(f"{kind}.mov", **kwargs)
    info = probe(src)
    w, h = info.width, info.height
    ten = info.bit_depth > 8
    raw = ffmpeg_frame(src, "yuv420p10le" if ten else "yuv420p")
    frame = Yuv420(bytearray(raw), w, h, info.bit_depth)
    matrix = {"bt2020nc": "bt2020", "bt709": "bt709"}.get(info.color_space, "bt601")
    ref_raw = ffmpeg_frame(
        src, "rgb48le" if ten else "rgb24",
        f"scale=in_color_matrix={matrix}:in_range=tv:flags=accurate_rnd+full_chroma_int+neighbor",
    )
    dtype = np.uint16 if ten else np.uint8
    ref = np.frombuffer(ref_raw, dtype).reshape(h, w, 3).astype(np.float64)
    got = read_rgb(frame, (0, 0, w, h), ColorModel.from_info(info)).astype(np.float64)
    peak = float(np.iinfo(dtype).max)
    mse = np.mean((ref - got) ** 2)
    assert 10 * np.log10(peak**2 / mse) > 40


def test_read_rgb_in_cells_averages_each_cell():
    model = ColorModel.from_info(HLG)
    frame = blank(HLG, 64, 512, 512)
    frame.y[20:40, 10:50] = 940  # left half of the region white, right half black
    cells = (np.array([3, 7, 10, 20, 10, 10, 10, 10]), np.array([12, 8]))
    rgb = read_rgb(frame, (10, 20, 80, 20), model, cells)
    assert rgb.shape == (2, 8, 3)
    assert (rgb[:, :4] == 65535).all() and (rgb[:, 4:] == 0).all()


def test_write_rgb_in_cells_fills_each_cell():
    model = ColorModel.from_info(HLG)
    frame = blank(HLG, 500, 512, 512)
    small = np.zeros((2, 4, 3), np.uint16)
    small[:, 2:] = 65535
    write_rgb(frame, (10, 20, 40, 30), small, model, (np.array([5, 13, 12, 10]), np.array([15, 15])))
    assert (frame.y[20:50, 10:28] == 64).all() and (frame.y[20:50, 28:50] == 940).all()
    assert (frame.u[10:25, 5:25] == 512).all()
    assert (frame.y[:20] == 500).all() and (frame.y[:, :10] == 500).all() and (frame.y[:, 50:] == 500).all()

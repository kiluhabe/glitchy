from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from glitchy.detect import Detection, DetectorSpec
from glitchy.errors import RuntimeFailure
from glitchy.ffio import Decoder
from glitchy.coverage import Box
from glitchy.pipeline import Options, _Glitcher, run
from glitchy.probe import VideoInfo, probe
from glitchy.yuv import Yuv420

pytestmark = pytest.mark.slow

BOX = (0.3, 0.3, 0.4, 0.4)


class FixedDetector:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame_rgb8):
        return list(self.dets)

    def close(self):
        pass


def face():
    return lambda: FixedDetector([Detection(bbox=BOX, score=0.9)])


def nobody():
    return lambda: FixedDetector([])


class LateFace:
    """Finds the face only from the n-th upright frame on, never in rotated retries."""

    def __init__(self, first: int):
        self.first, self.upright_calls = first, 0

    def detect(self, frame_rgb8):
        h, w = frame_rgb8.shape[:2]
        if h > w:
            return []
        self.upright_calls += 1
        return [Detection(bbox=BOX, score=0.9)] if self.upright_calls > self.first else []

    def close(self):
        pass


def options(src: Path, dst: Path, effect="pixelsort", seed=1, intensity=1.0) -> Options:
    return Options(
        input=src, output=dst, effect=effect, intensity=intensity, target="face", max_faces=3,
        motion="jitter", detector=DetectorSpec("yunet", Path("unused")), seed=seed, force=False,
    )


def frames(path: Path) -> list[np.ndarray]:
    info = probe(path)
    with Decoder(path, info, size=(info.width, info.height)) as dec:
        return [f.copy() for f in dec]


def psnr(a, b) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.parametrize("effect", ["block", "pixelsort", "displace"])
def test_effect_applied_only_in_roi(make_video, tmp_path, effect):
    src = make_video("in.mp4")
    dst = tmp_path / "out.mp4"
    run(options(src, dst, effect), probe(src), detector_factory=face())
    a, b = frames(src), frames(dst)
    assert abs(len(a) - len(b)) <= 1
    # 320x240 frame; bbox 96..224 x 72..168, scaled 1.4x to about 70..250 x 53..187
    inside = [psnr(fa[90:150, 120:200], fb[90:150, 120:200]) for fa, fb in zip(a, b)]
    outside = [psnr(fa[:, :60], fb[:, :60]) for fa, fb in zip(a, b)]
    assert np.mean(outside) > 34
    assert np.mean(inside) < np.mean(outside) - 6


def inside_psnr(a, b, i):
    return psnr(a[i][90:150, 120:200], b[i][90:150, 120:200])


def test_intensity_zero_still_anonymises(make_video, tmp_path):
    src = make_video("in.mp4")
    dst = tmp_path / "out.mp4"
    run(options(src, dst, "block", intensity=0.0), probe(src), detector_factory=face())
    a, b = frames(src), frames(dst)
    assert np.mean([inside_psnr(a, b, i) for i in range(len(b))]) < 25


def test_only_frames_shortly_before_first_detection_are_covered(make_video, tmp_path):
    src = make_video("in.mp4")
    dst = tmp_path / "out.mp4"
    run(options(src, dst, "block", intensity=0.0), probe(src), detector_factory=lambda: LateFace(20))
    a, b = frames(src), frames(dst)
    assert inside_psnr(a, b, 0) > 40
    assert inside_psnr(a, b, 15) < 25


def test_no_face_errors(make_video, tmp_path):
    src = make_video("in.mp4")
    dst = tmp_path / "out.mp4"
    with pytest.raises(RuntimeFailure, match="no face"):
        run(options(src, dst), probe(src), detector_factory=nobody())
    assert not dst.exists()
    assert list(tmp_path.glob("*glitchy-tmp*")) == []


def test_no_audio_input(make_video, tmp_path):
    src = make_video("silent.mp4", audio=False)
    dst = tmp_path / "out.mp4"
    run(options(src, dst), probe(src), detector_factory=face())
    assert dst.exists() and not probe(dst).has_audio


def test_rotated_input_output_upright(make_video, tmp_path):
    src = make_video("rot.mov", codec="hevc", bit_depth=10, hlg=True, rotate=90)
    dst = tmp_path / "out.mov"
    run(options(src, dst), probe(src), detector_factory=face())
    info = probe(dst)
    assert (info.width, info.height) == (240, 320)
    assert info.rotation == 0
    assert info.color_transfer == "arib-std-b67"


def test_unicode_space_paths(make_video, tmp_path):
    src = make_video("入力 動画.mov", codec="hevc")
    dst = tmp_path / "出力 結果.mov"
    run(options(src, dst), probe(src), detector_factory=face())
    assert dst.exists()


def test_seed_reproducible(make_video, tmp_path):
    src = make_video("in.mp4", seconds=1)
    out1, out2 = tmp_path / "a.mp4", tmp_path / "b.mp4"
    run(options(src, out1, "displace", seed=5), probe(src), detector_factory=face())
    run(options(src, out2, "displace", seed=5), probe(src), detector_factory=face())
    for fa, fb in zip(frames(out1), frames(out2)):
        assert np.array_equal(fa, fb)


@pytest.mark.parametrize("bbox", [(0.31, 0.27, 0.35, 0.45), (0.003, 0.5, 0.4, 0.6), (0.0, 0.0, 1.0, 1.0)])
def test_glitcher_low_detail_keeps_the_full_resolution_grid(bbox):
    from fractions import Fraction

    info = VideoInfo(
        codec="hevc", width=1280, height=720, fps=Fraction(30), frame_count=1, bit_depth=10,
        pix_fmt="yuv420p10le", color_primaries="bt2020", color_transfer="arib-std-b67",
        color_space="bt2020nc", color_range="tv", rotation=0, audio_streams=(),
    )
    rng = np.random.default_rng(0)
    src = Yuv420.empty(1280, 720, 10)
    ramp = np.linspace(100, 900, 1280)[None, :] + np.linspace(0, 300, 720)[:, None]
    src.y[:] = ramp + rng.integers(-30, 30, src.y.shape)
    src.u[:] = rng.integers(480, 545, src.u.shape)
    src.v[:] = rng.integers(480, 545, src.v.shape)

    def render(detail):
        frame = Yuv420(bytearray(src.data.tobytes()), 1280, 720, 10)
        opts = replace(options(Path("in.mov"), Path("out.mov"), "block", intensity=0.0), detail=detail)
        return _Glitcher(opts, info).apply(frame, [Box(0, bbox)])

    full, low = render(10_000), render(16)
    changed = low.y != src.y
    rows, cols = np.nonzero(changed)
    region = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    assert changed[region].mean() > 0.97 and (low.u[region[0].start // 2 + 1] != src.u[region[0].start // 2 + 1]).any()
    # block edges sit at the same pixels (judged on luma: chroma has so few
    # levels that neighbouring blocks often match by chance)
    edges_full, edges_low = (np.diff(p.y.astype(int), axis=1) != 0 for p in (full, low))
    assert (edges_full == edges_low).mean() > 0.9999
    for plane in ("y", "u", "v"):
        a, b = getattr(full, plane), getattr(low, plane)
        # cells of unequal width are averaged evenly: means move by a few codes of 1023
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 8

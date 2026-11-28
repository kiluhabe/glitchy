from pathlib import Path

import numpy as np
import pytest

from glitchy.detect import Detection, DetectorSpec
from glitchy.errors import RuntimeFailure
from glitchy.ffio import Decoder
from glitchy.pipeline import Options, run
from glitchy.probe import probe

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


def options(src: Path, dst: Path, effect="pixelsort", seed=1) -> Options:
    return Options(
        input=src, output=dst, effect=effect, intensity=1.0, target="face", max_faces=3,
        motion="jitter", detector=DetectorSpec("yunet", Path("unused")), seed=seed, force=False,
    )


def frames(path: Path) -> list[np.ndarray]:
    with Decoder(path, probe(path)) as dec:
        return [f.copy() for f in dec]


def psnr(a, b) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.parametrize("effect", ["pixelsort", "displace"])
def test_effect_applied_only_in_roi(make_video, tmp_path, effect):
    src = make_video("in.mp4")
    dst = tmp_path / "out.mp4"
    run(options(src, dst, effect), probe(src), detector_factory=face())
    a, b = frames(src), frames(dst)
    assert abs(len(a) - len(b)) <= 1
    # 320x240 frame; bbox 96..224 x 72..168, margin widens it to about 70..250 x 53..187
    inside = [psnr(fa[90:150, 120:200], fb[90:150, 120:200]) for fa, fb in zip(a, b)]
    outside = [psnr(fa[:, :60], fb[:, :60]) for fa, fb in zip(a, b)]
    assert np.mean(outside) > 34
    assert np.mean(inside) < np.mean(outside) - 6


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

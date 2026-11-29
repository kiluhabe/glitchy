import json
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from glitchy.errors import RuntimeFailure, UsageError
from glitchy.ffio import Decoder, Encoder, build_encode_args, thumbnail_size
from glitchy.probe import VideoInfo, probe
from glitchy.yuv import Yuv420

HLG = VideoInfo(
    codec="hevc", width=1080, height=1920, fps=Fraction(30), frame_count=60, bit_depth=10,
    pix_fmt="yuv420p10le", color_primaries="bt2020", color_transfer="arib-std-b67",
    color_space="bt2020nc", color_range="tv", rotation=90, audio_streams=(1,),
)
H264 = replace(
    HLG, codec="h264", width=1280, height=720, bit_depth=8, pix_fmt="yuv420p",
    color_primaries="bt709", color_transfer="bt709", color_space="bt709", rotation=0,
)


def joined(args: list[str]) -> str:
    return " ".join(args)


def test_build_encode_args_hevc_hlg():
    args = joined(build_encode_args(Path("in.mov"), Path("out.mov"), HLG))
    for part in ["-c:v libx265", "-pix_fmt yuv420p10le", "-color_trc arib-std-b67",
                 "-color_primaries bt2020", "-colorspace bt2020nc", "-tag:v hvc1",
                 "-c:a copy", "-map 1:1", "-crf 18", "-map_metadata 1",
                 "-movflags use_metadata_tags", "transfer=arib-std-b67", "-f mov",
                 "-f rawvideo -pix_fmt yuv420p10le -s 1080x1920"]:
        assert part in args, part
    # frames go through as the source's own YUV: no RGB, no matrix conversion
    assert "rgb48le" not in args and "scale=" not in args


def test_build_encode_args_h264():
    args = joined(build_encode_args(Path("in.mp4"), Path("out.mp4"), H264))
    assert "-c:v libx264" in args
    assert "-pix_fmt yuv420p " in args
    assert "-f rawvideo -pix_fmt yuv420p -s" in args
    assert "hvc1" not in args
    assert "-f mp4" in args


def test_build_encode_args_maps_known_audio_only():
    args = build_encode_args(Path("in.mov"), Path("out.mov"), replace(HLG, audio_streams=(1, 3)))
    assert "-map 1:1 -map 1:3" in joined(args)
    assert "1:a" not in joined(args)
    silent = joined(build_encode_args(Path("in.mov"), Path("out.mov"), replace(HLG, audio_streams=())))
    assert "-map 1:" not in silent and "-c:a" not in silent


def test_build_encode_args_hevc_mp4_uses_hvc1():
    args = joined(build_encode_args(Path("in.mp4"), Path("out.mp4"), HLG))
    assert "-tag:v hvc1" in args and "-f mp4" in args


def test_build_encode_args_videotoolbox_hevc():
    args = joined(build_encode_args(Path("in.mov"), Path("out.mov"), HLG, encoder="videotoolbox"))
    for part in ["-c:v hevc_videotoolbox", "-profile:v main10", "-pix_fmt p010le",
                 "-color_trc arib-std-b67", "-color_primaries bt2020", "-tag:v hvc1", "-c:a copy"]:
        assert part in args, part
    assert "libx265" not in args and "-x265-params" not in args and "-crf" not in args


def test_build_encode_args_videotoolbox_rejects_10bit_h264():
    with pytest.raises(UsageError, match="software"):
        build_encode_args(Path("in.mp4"), Path("out.mp4"), replace(H264, bit_depth=10), "videotoolbox")


def test_build_encode_args_videotoolbox_h264():
    args = joined(build_encode_args(Path("in.mp4"), Path("out.mp4"), H264, encoder="videotoolbox"))
    assert "-c:v h264_videotoolbox" in args
    assert "libx264" not in args and "main10" not in args


def decode_yuv(path: Path) -> list[Yuv420]:
    info = probe(path)
    with Decoder(path, info) as dec:
        return list(dec)


def decode_rgb(path: Path) -> list[np.ndarray]:
    info = probe(path)
    with Decoder(path, info, size=(info.width, info.height)) as dec:
        return list(dec)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    peak = float(np.iinfo(a.dtype).max)
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(peak**2 / mse)


@pytest.mark.slow
def test_decode_frame_count_and_dtype(make_video):
    src = make_video("hlg.mov", codec="hevc", bit_depth=10, hlg=True)
    frames = decode_yuv(src)
    assert abs(len(frames) - 60) <= 1
    assert frames[0].y.dtype == np.uint16 and frames[0].y.shape == (240, 320)
    assert frames[0].u.shape == (120, 160)
    assert 255 < frames[0].y.max() <= 1023  # 10-bit codes, not scaled to 16 bits


@pytest.mark.slow
def test_decode_rotated(make_video):
    src = make_video("rot.mov", codec="hevc", bit_depth=10, hlg=True, rotate=90)
    frames = decode_yuv(src)
    assert frames[0].y.shape == (320, 240)


def test_thumbnail_size_caps_long_side_and_keeps_even():
    assert thumbnail_size(HLG, 1280) == (720, 1280)
    assert thumbnail_size(replace(HLG, width=3840, height=2160), 1280) == (1280, 720)
    assert all(v % 2 == 0 for v in thumbnail_size(replace(HLG, width=321, height=241), 1280))


@pytest.mark.slow
def test_decode_thumbnail_is_8bit_and_scaled(make_video):
    src = make_video("hlg.mov", codec="hevc", bit_depth=10, hlg=True)
    with Decoder(src, probe(src), size=(160, 120)) as dec:
        frames = list(dec)
    assert abs(len(frames) - 60) <= 1
    assert frames[0].dtype == np.uint8 and frames[0].shape == (120, 160, 3)


def passthrough(src: Path, dst: Path, encoder: str = "software") -> None:
    info = probe(src)
    enc = Encoder(src, dst, info, encoder)
    with Decoder(src, info) as dec:
        for frame in dec:
            enc.write(frame)
    enc.close()


def has_videotoolbox() -> bool:
    # listed encoders are not enough: sandboxes and VMs refuse the hardware session
    probe_encode = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=0.1",
                    "-c:v", "hevc_videotoolbox", "-f", "null", "-"]
    return subprocess.run(probe_encode, capture_output=True).returncode == 0


def audio_md5(path: Path) -> str:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-c", "copy", "-f", "md5", "-"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


@pytest.mark.slow
@pytest.mark.parametrize("encoder", ["software", "videotoolbox"])
@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("hlg.mov", dict(codec="hevc", bit_depth=10, hlg=True)),
        ("sdr.mp4", dict(codec="h264", bit_depth=8)),
    ],
)
def test_passthrough_roundtrip(make_video, tmp_path, name, kwargs, encoder):
    if encoder == "videotoolbox" and not has_videotoolbox():
        pytest.skip("ffmpeg has no videotoolbox encoders")
    src = make_video(name, **kwargs)
    dst = tmp_path / f"out-{name}"
    passthrough(src, dst, encoder)
    a, b = probe(src), probe(dst)
    for field in ["codec", "pix_fmt", "bit_depth", "color_primaries", "color_transfer",
                  "color_space", "color_range", "width", "height", "fps", "has_audio"]:
        assert getattr(a, field) == getattr(b, field), field
    assert abs(a.frame_count - b.frame_count) <= 1
    assert audio_md5(src) == audio_md5(dst)
    if kwargs["codec"] == "hevc":
        tag = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_tag_string", "-of", "json", str(dst)],
            capture_output=True, text=True, check=True,
        ).stdout
        assert json.loads(tag)["streams"][0]["codec_tag_string"] == "hvc1"
    # CRF 18 lands around 37-39 dB on testsrc2; a wrong colour matrix on the way
    # through drops it to about 31 dB
    values = [psnr(fa, fb) for fa, fb in zip(decode_rgb(src), decode_rgb(dst))]
    assert np.mean(values) > 34


@pytest.mark.slow
def test_encoder_abort_removes_tmp(make_video, tmp_path):
    src = make_video("sdr.mp4")
    dst = tmp_path / "partial.mp4"
    info = probe(src)
    enc = Encoder(src, dst, info)
    with Decoder(src, info) as dec:
        enc.write(next(iter(dec)))
    enc.abort()
    assert not dst.exists()


@pytest.mark.slow
def test_encoder_failure_raises(make_video, tmp_path):
    src = make_video("sdr.mp4")
    info = probe(src)
    # odd width is rejected by libx264 for yuv420p, so ffmpeg exits non-zero
    bad = replace(info, width=info.width + 1)
    enc = Encoder(src, tmp_path / "bad.mp4", bad)
    with pytest.raises(RuntimeFailure, match="ffmpeg"):
        for _ in range(30):
            enc.write(Yuv420.empty(bad.width, bad.height, 8))
        enc.close()
    assert not (tmp_path / "bad.mp4").exists()

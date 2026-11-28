import json
from fractions import Fraction
from pathlib import Path

import pytest

from glitchy.errors import UsageError
from glitchy.probe import parse_probe

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_parse_iphone_hlg():
    info = parse_probe(load("probe_iphone_hlg.json"))
    assert info.codec == "hevc"
    assert info.bit_depth == 10
    assert info.color_transfer == "arib-std-b67"
    assert info.color_primaries == "bt2020"
    assert info.color_space == "bt2020nc"
    assert info.color_range == "tv"
    assert info.rotation == 90
    assert (info.width, info.height) == (1080, 1920)
    assert info.fps == Fraction(18000, 601)
    assert info.frame_count == 601
    assert info.has_audio


def test_parse_h264_mp4():
    info = parse_probe(load("probe_h264_mp4.json"))
    assert info.codec == "h264"
    assert info.bit_depth == 8
    assert info.color_primaries == "bt709"
    assert info.rotation == 0
    assert (info.width, info.height) == (1280, 720)
    assert info.frame_count == 250


def test_frame_count_fallback():
    info = parse_probe(load("probe_no_nb_frames.json"))
    assert info.frame_count == 120  # 4.004s * 30000/1001
    assert info.color_transfer is None
    assert not info.has_audio


def test_unknown_audio_codec_excluded():
    data = load("probe_iphone_hlg.json")
    data["streams"].append({"index": 3, "codec_name": "none", "codec_type": "audio"})
    info = parse_probe(data)
    assert info.audio_streams == (1,)


def test_audio_reported_as_unknown_excluded():
    data = load("probe_iphone_hlg.json")
    data["streams"].append({"index": 3, "codec_name": "unknown", "codec_type": "audio"})
    assert parse_probe(data).audio_streams == (1,)


def test_only_unknown_audio_means_no_audio():
    data = load("probe_no_nb_frames.json")
    data["streams"].append({"index": 1, "codec_type": "audio"})
    assert not parse_probe(data).has_audio


def test_unsupported_codec():
    data = load("probe_h264_mp4.json")
    data["streams"][0]["codec_name"] = "prores"
    with pytest.raises(UsageError, match="prores"):
        parse_probe(data)


def test_no_video_stream():
    data = load("probe_h264_mp4.json")
    data["streams"] = data["streams"][1:]
    with pytest.raises(UsageError):
        parse_probe(data)

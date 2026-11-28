import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from glitchy.errors import RuntimeFailure, UsageError

SUPPORTED_CODECS = ("hevc", "h264")


@dataclass(frozen=True)
class VideoInfo:
    codec: str
    width: int  # display size, after rotation
    height: int
    fps: Fraction
    frame_count: int
    bit_depth: int
    pix_fmt: str
    color_primaries: str | None
    color_transfer: str | None
    color_space: str | None
    color_range: str | None
    rotation: int  # clockwise degrees applied on display: 0/90/180/270
    audio_streams: tuple[int, ...]  # input stream indices whose codec ffmpeg can copy

    @property
    def has_audio(self) -> bool:
        return bool(self.audio_streams)


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            # displaymatrix rotation is counter-clockwise; tags.rotate is clockwise
            return int(-float(side["rotation"])) % 360
    return int(stream.get("tags", {}).get("rotate", 0)) % 360


def _bit_depth(pix_fmt: str) -> int:
    if "p10" in pix_fmt or "p12" in pix_fmt:
        return 10
    return 8


def _known(value: str | None) -> str | None:
    return None if value in (None, "unknown", "reserved") else value


def parse_probe(data: dict) -> VideoInfo:
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise UsageError("no video stream found in input")
    codec = video.get("codec_name")
    if codec not in SUPPORTED_CODECS:
        raise UsageError(f"unsupported video codec: {codec} (supported: hevc, h264)")

    fps = Fraction(video.get("avg_frame_rate") or video["r_frame_rate"])
    if fps <= 0:
        fps = Fraction(video["r_frame_rate"])
    if "nb_frames" in video:
        frame_count = int(video["nb_frames"])
    else:
        duration = float(video.get("duration") or data["format"]["duration"])
        frame_count = round(duration * fps)

    rotation = _rotation(video)
    width, height = int(video["width"]), int(video["height"])
    if rotation in (90, 270):
        width, height = height, width

    return VideoInfo(
        codec=codec,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        bit_depth=_bit_depth(video["pix_fmt"]),
        pix_fmt=video["pix_fmt"],
        color_primaries=_known(video.get("color_primaries")),
        color_transfer=_known(video.get("color_transfer")),
        color_space=_known(video.get("color_space")),
        color_range=_known(video.get("color_range")),
        rotation=rotation,
        audio_streams=tuple(
            int(s["index"])
            for s in streams
            if s.get("codec_type") == "audio" and s.get("codec_name") not in (None, "", "none", "unknown")
        ),
    )


def probe(path: Path) -> VideoInfo:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise UsageError(f"cannot read {path}: {result.stderr.strip()[-500:]}")
    try:
        return parse_probe(json.loads(result.stdout))
    except (KeyError, ValueError, ZeroDivisionError) as e:
        raise RuntimeFailure(f"unexpected ffprobe output for {path}: {e}") from e

import subprocess
import threading
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from glitchy.errors import RuntimeFailure, UsageError
from glitchy.probe import VideoInfo

CRF = "18"
# hevc/h264_videotoolbox quality; 65 matched x265 CRF 18 in SSIM on a 4K HLG
# iPhone clip at about 30% more bitrate
VT_QUALITY = "65"
_STDERR_TAIL = 40

# ffprobe colorspace name -> swscale color matrix name
_SWS_MATRIX = {
    "bt2020nc": "bt2020",
    "bt2020c": "bt2020",
    "bt709": "bt709",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
}
_SWS_RANGE = {"tv": "tv", "pc": "pc"}


def _raw_pix_fmt(info: VideoInfo) -> str:
    return "rgb48le" if info.bit_depth > 8 else "rgb24"


def _dtype(info: VideoInfo) -> type:
    return np.uint16 if info.bit_depth > 8 else np.uint8


def _scale_filter(info: VideoInfo, direction: str, size: tuple[int, int] | None = None) -> str:
    opts = [f"w={size[0]}", f"h={size[1]}"] if size else []
    matrix = _SWS_MATRIX.get(info.color_space or "")
    if matrix:
        opts.append(f"{direction}_color_matrix={matrix}")
    yuv_range = _SWS_RANGE.get(info.color_range or "")
    if yuv_range:
        opts.append(f"{direction}_range={yuv_range}")
    return "scale=" + ":".join(opts) if opts else "null"


def _output_filter(info: VideoInfo) -> str:
    # hevc_videotoolbox takes colour info from the frames, not from -color_*
    # options, so tag the frames themselves
    params = {
        "color_primaries": info.color_primaries,
        "color_trc": info.color_transfer,
        "colorspace": info.color_space,
        "range": info.color_range,
    }
    tags = ":".join(f"{k}={v}" for k, v in params.items() if v)
    scale = _scale_filter(info, "out")
    return f"{scale},setparams={tags}" if tags else scale


def _container(path: Path) -> str:
    return "mov" if path.suffix.lower() == ".mov" else "mp4"


class _StderrTail:
    """Drains a pipe in the background so ffmpeg never blocks on a full stderr."""

    def __init__(self, stream):
        self.lines: deque[str] = deque(maxlen=_STDERR_TAIL)
        self._thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self._thread.start()

    def _drain(self, stream) -> None:
        for line in iter(stream.readline, b""):
            self.lines.append(line.decode(errors="replace").rstrip())

    def text(self) -> str:
        self._thread.join(timeout=5)
        return "\n".join(self.lines)


def thumbnail_size(info: VideoInfo, long_side: int) -> tuple[int, int]:
    scale = min(1.0, long_side / max(info.width, info.height))
    return round(info.width * scale / 2) * 2, round(info.height * scale / 2) * 2


def build_decode_args(path: Path, info: VideoInfo, size: tuple[int, int] | None = None) -> list[str]:
    """Frames at full depth, or 8-bit frames scaled to `size` for detection."""
    pix_fmt = "rgb24" if size else _raw_pix_fmt(info)
    return [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", _scale_filter(info, "in", size),
        "-fps_mode", "cfr", "-r", str(info.fps),
        "-f", "rawvideo", "-pix_fmt", pix_fmt, "-",
    ]


def build_encode_args(src: Path, dst: Path, info: VideoInfo, encoder: str = "software") -> list[str]:
    out_pix_fmt = "yuv420p10le" if info.bit_depth > 8 else "yuv420p"
    if encoder == "videotoolbox" and info.bit_depth > 8:
        # VideoToolbox takes p010le only; naming it skips a hidden conversion
        out_pix_fmt = "p010le"
    args = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", _raw_pix_fmt(info),
        "-s", f"{info.width}x{info.height}", "-r", str(info.fps), "-i", "-",
        "-i", str(src),
        "-map", "0:v",
    ]
    # Map only audio ffmpeg recognises: iPhone spatial-audio tracks can carry a
    # codec ffmpeg cannot identify, and copying one makes the mux fail.
    for index in info.audio_streams:
        args += ["-map", f"1:{index}"]
    if info.audio_streams:
        args += ["-c:a", "copy"]
    args += [
        "-map_metadata", "1", "-movflags", "use_metadata_tags",
        "-vf", _output_filter(info),
        "-pix_fmt", out_pix_fmt,
    ]
    tags = {
        "-color_primaries": info.color_primaries,
        "-color_trc": info.color_transfer,
        "-colorspace": info.color_space,
        "-color_range": info.color_range,
    }
    for flag, value in tags.items():
        if value:
            args += [flag, value]

    if encoder == "videotoolbox":
        if info.codec == "h264" and info.bit_depth > 8:
            raise UsageError("h264_videotoolbox cannot encode 10-bit video; use --encoder software")
        args += ["-c:v", f"{info.codec}_videotoolbox", "-q:v", VT_QUALITY]
        if info.codec == "hevc":
            if info.bit_depth > 8:
                args += ["-profile:v", "main10"]
            args += ["-tag:v", "hvc1"]
    elif info.codec == "hevc":
        args += ["-crf", CRF, "-preset", "medium"]
        # libx265 writes colour info into the bitstream only via its own params
        x265 = ["log-level=error"]
        for key, value in [
            ("colorprim", info.color_primaries),
            ("transfer", info.color_transfer),
            ("colormatrix", info.color_space),
        ]:
            if value:
                x265.append(f"{key}={value}")
        if info.color_range:
            x265.append("range=" + ("full" if info.color_range == "pc" else "limited"))
        # Apple players refuse the default hev1 tag in both mov and mp4
        args += ["-c:v", "libx265", "-x265-params", ":".join(x265), "-tag:v", "hvc1"]
    else:
        args += ["-c:v", "libx264", "-crf", CRF, "-preset", "medium"]

    return args + ["-f", _container(dst), str(dst)]


class Decoder:
    def __init__(self, path: Path, info: VideoInfo, size: tuple[int, int] | None = None):
        self._size = size or (info.width, info.height)
        self._dtype = np.uint8 if size else _dtype(info)
        self._frame_bytes = self._size[0] * self._size[1] * 3 * np.dtype(self._dtype).itemsize
        # Unbuffered + readinto: a buffered read() of a 50 MB 4K frame copies it
        # through 64 KB pipe chunks twice and halves throughput on macOS.
        self._proc = subprocess.Popen(
            build_decode_args(path, info, size), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        self._stderr = _StderrTail(self._proc.stderr)

    def __enter__(self) -> "Decoder":
        return self

    def __exit__(self, *exc) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()

    def _read_frame(self) -> bytearray | None:
        buf = bytearray(self._frame_bytes)
        view = memoryview(buf)
        got = 0
        while got < self._frame_bytes:
            n = self._proc.stdout.readinto(view[got:])
            if not n:
                return None
            got += n
        return buf

    def __iter__(self) -> Iterator[np.ndarray]:
        shape = (self._size[1], self._size[0], 3)
        while (buf := self._read_frame()) is not None:
            yield np.frombuffer(buf, dtype=self._dtype).reshape(shape)
        if self._proc.wait() != 0:
            raise RuntimeFailure(f"ffmpeg decode failed:\n{self._stderr.text()}")


class Encoder:
    def __init__(self, src: Path, dst_tmp: Path, info: VideoInfo, encoder: str = "software"):
        self._dst = dst_tmp
        self._dtype = _dtype(info)
        self._proc = subprocess.Popen(
            build_encode_args(src, dst_tmp, info, encoder), stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self._stderr = _StderrTail(self._proc.stderr)

    def write(self, frame: np.ndarray) -> None:
        try:
            self._proc.stdin.write(memoryview(np.ascontiguousarray(frame, dtype=self._dtype)).cast("B"))
        except BrokenPipeError:
            self._fail()

    def close(self) -> None:
        try:
            self._proc.stdin.close()
        except BrokenPipeError:
            pass
        if self._proc.wait() != 0:
            self._fail()

    def abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        self._dst.unlink(missing_ok=True)

    def _fail(self) -> None:
        self.abort()
        raise RuntimeFailure(f"ffmpeg encode failed:\n{self._stderr.text()}")

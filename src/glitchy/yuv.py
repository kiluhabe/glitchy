"""Frames as the source's own 4:2:0 YUV, with RGB made only where it is edited.

Piping whole 4K frames as RGB costs two full swscale conversions and twice the
pipe bytes per frame; the effect only touches the face regions.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from glitchy.probe import VideoInfo

# ffprobe colorspace name -> swscale color matrix name
MATRIX_NAMES = {
    "bt2020nc": "bt2020",
    "bt2020c": "bt2020",
    "bt709": "bt709",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
}
_KR_KB = {"bt2020": (0.2627, 0.0593), "bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114)}

Region = tuple[int, int, int, int]  # x, y, w, h in pixels


def _dtype(bit_depth: int) -> type:
    return np.uint16 if bit_depth > 8 else np.uint8


class Yuv420:
    """One planar 4:2:0 frame; y, u and v are views into data."""

    def __init__(self, buf: bytearray, width: int, height: int, bit_depth: int):
        self.width, self.height, self.bit_depth = width, height, bit_depth
        cw, ch = (width + 1) // 2, (height + 1) // 2
        self.data = np.frombuffer(buf, _dtype(bit_depth))
        ny, nc = width * height, cw * ch
        self.y = self.data[:ny].reshape(height, width)
        self.u = self.data[ny : ny + nc].reshape(ch, cw)
        self.v = self.data[ny + nc : ny + 2 * nc].reshape(ch, cw)

    @staticmethod
    def frame_bytes(width: int, height: int, bit_depth: int) -> int:
        samples = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)
        return samples * np.dtype(_dtype(bit_depth)).itemsize

    @classmethod
    def empty(cls, width: int, height: int, bit_depth: int) -> "Yuv420":
        return cls(bytearray(cls.frame_bytes(width, height, bit_depth)), width, height, bit_depth)


@dataclass(frozen=True)
class ColorModel:
    kr: float
    kb: float
    full_range: bool
    bit_depth: int

    @classmethod
    def from_info(cls, info: VideoInfo) -> "ColorModel":
        # swscale's defaults when the stream does not say: BT.601, limited range
        kr, kb = _KR_KB[MATRIX_NAMES.get(info.color_space or "", "bt601")]
        return cls(kr, kb, info.color_range == "pc", info.bit_depth)

    @property
    def peak(self) -> int:
        """Full scale of the RGB the effects see: 16-bit for >8-bit video."""
        return 65535 if self.bit_depth > 8 else 255

    def _levels(self) -> tuple[float, float, float, float]:
        """Luma offset and scale, chroma offset and scale, in code values."""
        top = (1 << self.bit_depth) - 1
        mid = 1 << (self.bit_depth - 1)
        if self.full_range:
            return 0.0, float(top), float(mid), float(top)
        s = 1 << (self.bit_depth - 8)
        return 16.0 * s, 219.0 * s, float(mid), 224.0 * s


def even_region(region: Region, frame_wh: tuple[int, int]) -> Region:
    """Grow region outward to even edges so it covers whole chroma samples."""
    x, y, w, h = region
    x0, y0 = x - x % 2, y - y % 2
    x1 = min(frame_wh[0], x + w + (x + w) % 2)
    y1 = min(frame_wh[1], y + h + (y + h) % 2)
    return x0, y0, x1 - x0, y1 - y0


def _chroma_slices(region: Region) -> tuple[slice, slice]:
    x, y, w, h = region
    return slice(y // 2, (y + h + 1) // 2), slice(x // 2, (x + w + 1) // 2)


def read_rgb(
    frame: Yuv420, region: Region, model: ColorModel, size: tuple[int, int] | None = None
) -> np.ndarray:
    """R'G'B' of an even-aligned region, in the effects' integer scale.

    With `size` (w, h) the region is area-averaged down to that size first.
    """
    x, y, w, h = region
    y0, ys, c0, cs = model._levels()
    rows, cols = _chroma_slices(region)
    luma_plane = frame.y[y : y + h, x : x + w]
    if size is None or size == (w, h):
        luma = luma_plane.astype(np.float32)

        def chroma(plane: np.ndarray) -> np.ndarray:
            c = plane[rows, cols].astype(np.float32)
            return np.repeat(np.repeat(c, 2, axis=0), 2, axis=1)[:h, :w]
    else:
        luma = cv2.resize(luma_plane, size, interpolation=cv2.INTER_AREA).astype(np.float32)

        def chroma(plane: np.ndarray) -> np.ndarray:
            return cv2.resize(plane[rows, cols], size, interpolation=cv2.INTER_AREA).astype(np.float32)

    luma = (luma - y0) / ys
    cb, cr = (chroma(frame.u) - c0) / cs, (chroma(frame.v) - c0) / cs
    r = luma + 2 * (1 - model.kr) * cr
    b = luma + 2 * (1 - model.kb) * cb
    g = (luma - model.kr * r - model.kb * b) / (1 - model.kr - model.kb)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * model.peak + 0.5, 0, model.peak).astype(_dtype(model.bit_depth))


def _half(c: np.ndarray) -> np.ndarray:
    """Mean of each 2x2 chroma site; an odd last row/column averages what exists."""
    h, w = c.shape
    c = np.pad(c, ((0, h % 2), (0, w % 2)), mode="edge")
    return c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean(axis=(1, 3))


def write_rgb(frame: Yuv420, region: Region, rgb: np.ndarray, model: ColorModel) -> None:
    """Write R'G'B' back into an even-aligned region of the frame.

    An rgb smaller than the region is enlarged with hard pixel edges to fill it.
    """
    x, y, w, h = region
    y0, ys, c0, cs = model._levels()
    top = (1 << model.bit_depth) - 1
    f = rgb.astype(np.float32) / model.peak
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    luma = model.kr * r + (1 - model.kr - model.kb) * g + model.kb * b
    cb = (b - luma) / (2 * (1 - model.kb))
    cr = (r - luma) / (2 * (1 - model.kr))

    def code(v: np.ndarray, offset: float, scale: float) -> np.ndarray:
        return np.clip(v * scale + offset + 0.5, 0, top).astype(frame.data.dtype)

    rows, cols = _chroma_slices(region)
    if rgb.shape[:2] == (h, w):
        frame.y[y : y + h, x : x + w] = code(luma, y0, ys)
        frame.u[rows, cols] = code(_half(cb), c0, cs)
        frame.v[rows, cols] = code(_half(cr), c0, cs)
        return
    chroma_size = (cols.stop - cols.start, rows.stop - rows.start)

    def enlarge(v: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        return cv2.resize(v, size, interpolation=cv2.INTER_NEAREST)

    frame.y[y : y + h, x : x + w] = enlarge(code(luma, y0, ys), (w, h))
    frame.u[rows, cols] = enlarge(code(cb, c0, cs), chroma_size)
    frame.v[rows, cols] = enlarge(code(cr, c0, cs), chroma_size)

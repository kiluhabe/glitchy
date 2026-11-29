import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glitchy.coverage import Box, Plan, build_plan, detect_any
from glitchy.detect import DETECTORS, DetectorSpec, FaceDetector
from glitchy.effects import EFFECTS
from glitchy.effects.params import base_params
from glitchy.errors import RuntimeFailure, UsageError
from glitchy.ffio import Decoder, Encoder, thumbnail_size
from glitchy.mask import block_cells, block_region, mosaic
from glitchy.motion import MOTIONS
from glitchy.names import DETAIL_RANGE
from glitchy.overlap import BackgroundWriter, prefetch
from glitchy.probe import VideoInfo
from glitchy.yuv import ColorModel, Yuv420, even_region, read_rgb, write_rgb

DETECT_LONG_SIDE = 1280
# mosaic blocks across the scaled face box at intensity 0 and 1; recognition of
# familiar faces collapses below about 8-10 samples across, 6 leaves a margin
MOSAIC_CELLS = (6, 4)
REGION_SCALE = 1.4


@dataclass(frozen=True)
class Options:
    input: Path
    output: Path
    effect: str
    intensity: float
    target: str
    max_faces: int
    motion: str
    detector: DetectorSpec
    seed: int | None
    force: bool
    encoder: str = "software"
    detail: int = sum(DETAIL_RANGE) // 2


OUTPUT_SUFFIXES = (".mov", ".mp4", ".m4v")


def resolve_output(input: Path, output: Path | None, force: bool) -> Path:
    dst = output or input.with_name(f"{input.stem}_glitched{input.suffix}")
    if dst.suffix.lower() not in OUTPUT_SUFFIXES:
        raise UsageError(f"output must be one of {', '.join(OUTPUT_SUFFIXES)}: {dst}")
    if dst.resolve() == input.resolve():
        raise UsageError("output must differ from the input file")
    if dst.exists() and not force:
        raise UsageError(f"{dst} already exists (use --force to overwrite)")
    return dst


def _tmp_path(dst: Path) -> Path:
    return dst.with_name(f".{dst.stem}.glitchy-tmp{dst.suffix}")


class _Progress:
    def __init__(self, label: str, total: int):
        self.label = label
        self.total = max(total, 1)
        self.start = self.last = time.monotonic()

    def update(self, n: int, final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - self.last < 1:
            return
        self.last = now
        fps = n / max(now - self.start, 1e-6)
        pct = min(100, n * 100 // self.total)
        end = "\n" if final else ""
        print(f"\r{self.label} {n}/{self.total} ({pct}%) {fps:.1f} fps", end=end, file=sys.stderr, flush=True)


class _Glitcher:
    """Mosaics every planned box, then styles the mosaic with the chosen effect."""

    def __init__(self, opts: Options, info: VideoInfo):
        self._model = ColorModel.from_info(info)
        self._effect = EFFECTS[opts.effect]
        self._base = base_params(opts.effect, opts.intensity)
        self._motion = MOTIONS[opts.motion]
        lo, hi = MOSAIC_CELLS
        self._cells = round(lo + (hi - lo) * opts.intensity)
        self._seed = opts.seed
        self._detail = opts.detail
        self._state: dict[int, tuple] = {}

    def _track_state(self, track_id: int):
        if track_id not in self._state:
            seed = None if self._seed is None else [self._seed, track_id]
            rng = np.random.default_rng(seed)
            self._state[track_id] = (self._motion(rng), rng)
        return self._state[track_id]

    def apply(self, frame: Yuv420, boxes: list[Box]) -> Yuv420:
        """Edit frame in place: hard edges, so no original pixel survives inside a region."""
        w, h = frame.width, frame.height
        for box in boxes:
            bx, by, bw, bh = box.bbox
            bbox_px = (round(bx * w), round(by * h), round(bw * w), round(bh * h))
            region, block, (ox, oy) = block_region(bbox_px, (w, h), self._cells, REGION_SCALE)
            if region[2] == 0 or region[3] == 0:
                continue
            # chroma is shared by 2x2 pixels, so edit whole chroma sites; the
            # extra row/column becomes a sliver of the neighbouring block
            even = even_region(region, (w, h))
            offset = ((ox - (region[0] - even[0])) % block, (oy - (region[1] - even[1])) % block)
            # Blocks wider than `detail` pixels are drawn `small` cells wide and
            # enlarged: the mosaic has no finer detail to lose, the effects run
            # on far fewer pixels, and cells keep the exact block edges.
            small, cells = math.ceil(block / math.ceil(block / self._detail)), None
            if small < block:
                (xw, sx), (yw, sy) = (block_cells(n, block, o, small) for n, o in zip(even[2:], offset))
                cells, offset = (xw, yw), (sx, sy)
            else:
                small = block
            motion, rng = self._track_state(box.track)
            params = motion.frame_params(self._base)
            roi = mosaic(read_rgb(frame, even, self._model, cells), small, offset)
            write_rgb(frame, even, self._effect(roi, params, rng, small), self._model, cells)
        return frame


def _scan(opts: Options, info: VideoInfo, detector: FaceDetector) -> Plan:
    per_frame = []
    progress = _Progress("detect", info.frame_count)
    with Decoder(opts.input, info, thumbnail_size(info, DETECT_LONG_SIDE)) as decoder:
        for thumb in decoder:
            per_frame.append(detect_any(detector, thumb, opts.max_faces))
            progress.update(len(per_frame))
    progress.update(len(per_frame), final=True)
    return build_plan(per_frame, float(info.fps))


def run(
    opts: Options,
    info: VideoInfo,
    detector_factory: Callable[[], FaceDetector] | None = None,
) -> None:
    entry = DETECTORS[opts.detector.name]
    detector = detector_factory() if detector_factory else entry.factory(opts.detector.model)
    try:
        plan = _scan(opts, info, detector)
    finally:
        detector.close()
    if not plan.has_faces:
        raise RuntimeFailure("no face was detected anywhere in the video")
    total = len(plan.frames)
    print(
        f"faces: detected in {plan.detected}/{total} frames, held {plan.held}",
        file=sys.stderr,
    )

    glitcher = _Glitcher(opts, info)
    progress = _Progress("render", total)
    tmp = _tmp_path(opts.output)
    encoder = Encoder(opts.input, tmp, info, opts.encoder)
    writer = BackgroundWriter(encoder.write)
    n = 0
    try:
        with Decoder(opts.input, info) as decoder:
            for frame in prefetch(iter(decoder)):
                writer.submit(glitcher.apply(frame, plan.frames[min(n, total - 1)]))
                n += 1
                progress.update(n)
        writer.flush()
        progress.update(n, final=True)
        encoder.close()
        os.replace(tmp, opts.output)
    except BaseException:
        encoder.abort()  # first: unblocks a write stuck on the pipe
        try:
            writer.flush()
        except BaseException:
            pass
        raise

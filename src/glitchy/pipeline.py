import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from glitchy.detect import DETECTORS, DetectorSpec, FaceDetector, select_top
from glitchy.effects import EFFECTS
from glitchy.effects.params import base_params
from glitchy.errors import RuntimeFailure, UsageError
from glitchy.ffio import Decoder, Encoder
from glitchy.mask import feather_mask
from glitchy.motion import MOTIONS
from glitchy.probe import VideoInfo
from glitchy.tracking import Track, Tracker

DETECT_LONG_SIDE = 1280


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


def _detection_frame(frame: np.ndarray) -> np.ndarray:
    small = (frame >> 8).astype(np.uint8) if frame.dtype == np.uint16 else frame
    h, w = small.shape[:2]
    scale = DETECT_LONG_SIDE / max(h, w)
    if scale < 1:
        small = cv2.resize(small, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return small


class _Progress:
    def __init__(self, total: int):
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
        print(f"\rframe {n}/{self.total} ({pct}%) {fps:.1f} fps", end=end, file=sys.stderr, flush=True)


class _Glitcher:
    """Per-track jitter state and ROI compositing for one frame at a time."""

    def __init__(self, opts: Options):
        self._effect = EFFECTS[opts.effect]
        self._base = base_params(opts.effect, opts.intensity)
        self._motion = MOTIONS[opts.motion]
        self._seed = opts.seed
        self._state: dict[int, tuple] = {}

    def _track_state(self, track_id: int):
        if track_id not in self._state:
            seed = None if self._seed is None else [self._seed, track_id]
            rng = np.random.default_rng(seed)
            self._state[track_id] = (self._motion(rng), rng)
        return self._state[track_id]

    def apply(self, frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
        out = frame.copy()
        h, w = frame.shape[:2]
        top = np.iinfo(frame.dtype).max
        for track in tracks:
            bx, by, bw, bh = track.bbox
            bbox_px = (round(bx * w), round(by * h), round(bw * w), round(bh * h))
            (x, y, rw, rh), alpha = feather_mask(bbox_px, (w, h))
            if rw == 0 or rh == 0:
                continue
            motion, rng = self._track_state(track.id)
            roi = out[y : y + rh, x : x + rw]
            fx = self._effect(roi, motion.frame_params(self._base), rng)
            a = alpha[..., None]
            blended = roi.astype(np.float32) * (1 - a) + fx.astype(np.float32) * a
            out[y : y + rh, x : x + rw] = np.clip(np.rint(blended), 0, top).astype(frame.dtype)
        return out


def run(
    opts: Options,
    info: VideoInfo,
    detector_factory: Callable[[], FaceDetector] | None = None,
) -> None:
    entry = DETECTORS[opts.detector.name]
    detector = detector_factory() if detector_factory else entry.factory(opts.detector.model)
    tracker = Tracker()
    glitcher = _Glitcher(opts)
    progress = _Progress(info.frame_count)
    tmp = _tmp_path(opts.output)
    encoder = Encoder(opts.input, tmp, info, opts.encoder)
    faces_seen = False
    n = 0
    try:
        with Decoder(opts.input, info) as decoder:
            for frame in decoder:
                dets = select_top(detector.detect(_detection_frame(frame)), opts.max_faces)
                faces_seen = faces_seen or bool(dets)
                tracks = sorted(tracker.update(dets), key=lambda t: t.missed)[: opts.max_faces]
                encoder.write(glitcher.apply(frame, tracks))
                n += 1
                progress.update(n)
        progress.update(n, final=True)
        if not faces_seen:
            raise RuntimeFailure("no face was detected anywhere in the video")
        encoder.close()
        os.replace(tmp, opts.output)
    except BaseException:
        encoder.abort()
        raise
    finally:
        detector.close()

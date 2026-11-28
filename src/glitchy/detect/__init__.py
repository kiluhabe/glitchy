from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from glitchy.errors import UsageError

if TYPE_CHECKING:
    import numpy as np

MIN_SCORE = 0.5
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]  # x, y, w, h normalized to 0-1
    score: float


class FaceDetector(Protocol):
    def detect(self, frame_rgb8: np.ndarray) -> list[Detection]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class DetectorEntry:
    factory: Callable[[Path], FaceDetector]
    default_model: Path
    required_modules: tuple[str, ...]


@dataclass(frozen=True)
class DetectorSpec:
    name: str
    model: Path


def _mediapipe(model: Path) -> FaceDetector:
    from glitchy.detect.mediapipe import MediapipeDetector

    return MediapipeDetector(model)


def _yunet(model: Path) -> FaceDetector:
    from glitchy.detect.yunet import YunetDetector

    return YunetDetector(model)


DETECTORS: dict[str, DetectorEntry] = {
    "mediapipe": DetectorEntry(
        _mediapipe, MODELS_DIR / "blaze_face_short_range.tflite", ("mediapipe",)
    ),
    "yunet": DetectorEntry(_yunet, MODELS_DIR / "face_detection_yunet_2023mar.onnx", ("cv2",)),
}


def parse_detector_spec(s: str) -> DetectorSpec:
    name, sep, model = s.partition(":")
    if name not in DETECTORS:
        raise UsageError(f"unknown detector: {name!r} (choose from {', '.join(DETECTORS)})")
    if sep and not model:
        raise UsageError(f"empty model path in --detector {s!r}")
    return DetectorSpec(name, Path(model) if model else DETECTORS[name].default_model)


def normalized_bbox(x: float, y: float, w: float, h: float, img_w: int, img_h: int):
    x0, y0 = max(0.0, x / img_w), max(0.0, y / img_h)
    x1, y1 = min(1.0, (x + w) / img_w), min(1.0, (y + h) / img_h)
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def select_top(dets: list[Detection], n: int, min_score: float = MIN_SCORE) -> list[Detection]:
    kept = [d for d in dets if d.score >= min_score]
    return sorted(kept, key=lambda d: d.score, reverse=True)[:n]

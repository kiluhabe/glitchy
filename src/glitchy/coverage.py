"""Pass 1: find faces on every frame and plan which boxes each frame anonymises.

Knowing the whole video before rendering lets frames before the first
detection, and gaps where the detector lost the face, be covered too.
"""
from bisect import bisect_left
from dataclasses import dataclass

import cv2
import numpy as np

from glitchy.detect import Detection, FaceDetector, select_top
from glitchy.tracking import BBox, Tracker

# an uncovered frame this far from the nearest known face is masked whole
FULL_FRAME_SECONDS = 3.0

_FULL: BBox = (0.0, 0.0, 1.0, 1.0)
_RETRIES = ((90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE))


@dataclass(frozen=True)
class Box:
    track: int
    bbox: BBox  # normalized x, y, w, h


@dataclass(frozen=True)
class Plan:
    frames: list[list[Box]]
    detected: int  # frames with a detection
    held: int  # frames covered by a track the detector briefly lost
    filled: int  # frames covered from the nearest known face

    @property
    def has_faces(self) -> bool:
        return self.detected > 0


def rotated_back(bbox: BBox, rotation: int) -> BBox:
    """Map a bbox found on a frame rotated clockwise by `rotation` back to the frame."""
    x, y, w, h = bbox
    if rotation == 90:
        return (y, 1 - x - w, h, w)
    return (1 - y - h, x, h, w)


def detect_any(detector: FaceDetector, frame: np.ndarray, max_faces: int) -> list[Detection]:
    """Detect upright, and only if that finds nothing, on the frame turned sideways."""
    found = select_top(detector.detect(frame), max_faces)
    if found:
        return found
    for rotation, code in _RETRIES:
        found = select_top(detector.detect(cv2.rotate(frame, code)), max_faces)
        if found:
            return [Detection(rotated_back(d.bbox, rotation), d.score) for d in found]
    return []


def grow(bbox: BBox, t: float) -> BBox:
    """Move each edge of bbox toward the frame edge by fraction t (0 keeps, 1 = whole frame)."""
    x, y, w, h = bbox
    x0, y0 = x * (1 - t), y * (1 - t)
    x1, y1 = (x + w) + (1 - x - w) * t, (y + h) + (1 - y - h) * t
    return (x0, y0, x1 - x0, y1 - y0)


def build_plan(per_frame: list[list[Detection]], fps: float) -> Plan:
    tracker = Tracker()
    tracked = [[Box(t.id, t.bbox) for t in tracker.update(dets)] for dets in per_frame]
    n = len(per_frame)
    detected = sum(1 for dets in per_frame if dets)
    if not detected:
        return Plan([[] for _ in range(n)], 0, 0, 0)

    held = sum(1 for i in range(n) if tracked[i] and not per_frame[i])
    covered = [i for i in range(n) if tracked[i]]
    full_after = max(1.0, fps * FULL_FRAME_SECONDS)
    frames: list[list[Box]] = []
    for i in range(n):
        if tracked[i]:
            frames.append(tracked[i])
            continue
        # cover from both neighbours: the face may have moved anywhere between them
        k = bisect_left(covered, i)
        neighbours = ([covered[k - 1]] if k > 0 else []) + ([covered[k]] if k < len(covered) else [])
        frames.append([
            Box(b.track, grow(b.bbox, min(1.0, abs(i - j) / full_after)))
            for j in neighbours
            for b in tracked[j]
        ])
    return Plan(frames, detected, held, n - detected - held)

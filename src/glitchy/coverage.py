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

# a box grows to the whole frame at this distance from its detection
FULL_FRAME_SECONDS = 3.0
# a face lost and found again near the same place within this time is the same
# face, and the gap is covered
LINK_SECONDS = 3.0
# how long a face keeps being covered before it is first / after it is last
# seen: it may be undetected (turned away) rather than gone. A face whose box
# touches the frame edge most likely entered or left the picture.
END_FILL_SECONDS = 1.0
EDGE_FILL_SECONDS = 0.3
_EDGE = 0.02
_LINK_RADIUS = 3.0  # centre distance, in face sizes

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


def union(a: BBox, b: BBox) -> BBox:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return (x0, y0, x1 - x0, y1 - y0)


def _touches_edge(b: BBox) -> bool:
    x, y, w, h = b
    return x <= _EDGE or y <= _EDGE or x + w >= 1 - _EDGE or y + h >= 1 - _EDGE


def _near(a: BBox, b: BBox) -> bool:
    dx = (a[0] + a[2] / 2) - (b[0] + b[2] / 2)
    dy = (a[1] + a[3] / 2) - (b[1] + b[3] / 2)
    return (dx * dx + dy * dy) ** 0.5 <= _LINK_RADIUS * max(a[2], a[3], b[2], b[3])


def _observations(per_frame: list[list[Detection]]) -> dict[int, list[tuple[int, BBox]]]:
    """Per track, the frames it was detected on, boxed to cover both the smoothed
    track and the raw detection (the smoothing lags a moving face)."""
    tracker = Tracker()
    obs: dict[int, list[tuple[int, BBox]]] = {}
    for f, dets in enumerate(per_frame):
        for t in tracker.update(dets):
            if t.det is not None:
                obs.setdefault(t.id, []).append((f, union(t.bbox, t.det)))
    return obs


def _chains(obs: dict[int, list[tuple[int, BBox]]], fps: float) -> list[tuple[int, list[tuple[int, BBox]]]]:
    """Join tracks that are the same face lost for a while."""
    chains: list[tuple[int, list[tuple[int, BBox]]]] = []
    for tid in sorted(obs, key=lambda t: obs[t][0][0]):
        first_f, first_box = obs[tid][0]
        best = None
        for chain in chains:
            last_f, last_box = chain[1][-1]
            if 0 < first_f - last_f <= fps * LINK_SECONDS and _near(last_box, first_box):
                if best is None or last_f > best[1][-1][0]:
                    best = chain
        if best is None:
            chains.append((tid, list(obs[tid])))
        else:
            best[1].extend(obs[tid])
    return chains


def build_plan(per_frame: list[list[Detection]], fps: float) -> Plan:
    n = len(per_frame)
    detected_frames = [i for i, dets in enumerate(per_frame) if dets]
    if not detected_frames:
        return Plan([[] for _ in range(n)], 0, 0, 0)

    full_after = max(1.0, fps * FULL_FRAME_SECONDS)
    boxes: list[dict[int, BBox]] = [{} for _ in range(n)]

    def put(f: int, chain: int, box: BBox) -> None:
        boxes[f][chain] = union(boxes[f][chain], box) if chain in boxes[f] else box

    def grown(box: BBox, distance: int) -> BBox:
        return grow(box, min(1.0, distance / full_after))

    for chain, ob in _chains(_observations(per_frame), fps):
        for f, box in ob:
            put(f, chain, box)
        # between two sightings the face may be anywhere between both boxes
        for (f0, b0), (f1, b1) in zip(ob, ob[1:]):
            for f in range(f0 + 1, f1):
                put(f, chain, union(grown(b0, f - f0), grown(b1, f1 - f)))
        (first_f, first_box), (last_f, last_box) = ob[0], ob[-1]
        before = round(fps * (EDGE_FILL_SECONDS if _touches_edge(first_box) else END_FILL_SECONDS))
        after = round(fps * (EDGE_FILL_SECONDS if _touches_edge(last_box) else END_FILL_SECONDS))
        for f in range(max(0, first_f - before), first_f):
            put(f, chain, grown(first_box, first_f - f))
        for f in range(last_f + 1, min(n, last_f + after + 1)):
            put(f, chain, grown(last_box, f - last_f))

    # Frames with no face at all: the detector missed everyone, so cover from
    # the nearest sighting, growing to the whole frame (fail closed).
    held = sum(1 for i in range(n) if boxes[i] and not per_frame[i])
    filled = 0
    frames: list[list[Box]] = []
    for i in range(n):
        if not boxes[i]:
            filled += 1
            k = bisect_left(detected_frames, i)
            near = [detected_frames[j] for j in (k - 1, k) if 0 <= j < len(detected_frames)]
            j = min(near, key=lambda j: abs(i - j))
            cover = None
            for chain, box in boxes[j].items():
                cover = box if cover is None else union(cover, box)
            boxes[i][next(iter(boxes[j]))] = grown(cover, abs(i - j))
        frames.append([Box(chain, box) for chain, box in boxes[i].items()])
    return Plan(frames, len(detected_frames), held, filled)

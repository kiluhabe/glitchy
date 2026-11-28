from dataclasses import dataclass

from glitchy.detect import Detection

BBox = tuple[float, float, float, float]


@dataclass
class Track:
    id: int
    bbox: BBox
    missed: int = 0
    det: BBox | None = None  # raw detection matched this frame, None when missed


def iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    def __init__(self, alpha: float = 0.4, iou_match: float = 0.3, max_missed: int = 5):
        self.alpha = alpha
        self.iou_match = iou_match
        self.max_missed = max_missed
        self._tracks: list[Track] = []
        self._next_id = 0

    def update(self, dets: list[Detection]) -> list[Track]:
        pairs = sorted(
            (
                (iou(t.bbox, d.bbox), ti, di)
                for ti, t in enumerate(self._tracks)
                for di, d in enumerate(dets)
            ),
            reverse=True,
        )
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for score, ti, di in pairs:
            if score < self.iou_match:
                break
            if ti in matched_tracks or di in matched_dets:
                continue
            track = self._tracks[ti]
            track.bbox = tuple(
                self.alpha * n + (1 - self.alpha) * o for n, o in zip(dets[di].bbox, track.bbox)
            )
            track.missed = 0
            track.det = dets[di].bbox
            matched_tracks.add(ti)
            matched_dets.add(di)

        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.missed += 1
                track.det = None
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]

        for di, d in enumerate(dets):
            if di not in matched_dets:
                self._tracks.append(Track(id=self._next_id, bbox=d.bbox, det=d.bbox))
                self._next_id += 1
        return list(self._tracks)

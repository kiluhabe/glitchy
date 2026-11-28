from glitchy.detect import Detection
from glitchy.tracking import Tracker


def det(x, y=0.2, size=0.2, score=0.9):
    return Detection(bbox=(x, y, size, size), score=score)


def test_tracker_ema():
    tracker = Tracker(alpha=0.4)
    tracker.update([det(0.20)])
    (track,) = tracker.update([det(0.25)])
    assert 0.20 < track.bbox[0] < 0.25
    assert abs(track.bbox[0] - (0.4 * 0.25 + 0.6 * 0.20)) < 1e-9


def test_tracker_keeps_id_when_matched():
    tracker = Tracker()
    (first,) = tracker.update([det(0.20)])
    (second,) = tracker.update([det(0.22)])
    assert first.id == second.id


def test_tracker_hold_drop():
    tracker = Tracker(max_missed=5)
    tracker.update([det(0.2)])
    for _ in range(5):
        tracks = tracker.update([])
        assert len(tracks) == 1
    assert tracker.update([]) == []


def test_tracker_new_id():
    tracker = Tracker()
    (a,) = tracker.update([det(0.1)])
    tracks = tracker.update([det(0.1), det(0.7)])
    assert len(tracks) == 2
    assert {t.id for t in tracks} == {a.id, a.id + 1}


def test_tracker_resets_missed_on_rematch():
    tracker = Tracker(max_missed=2)
    tracker.update([det(0.2)])
    tracker.update([])
    (track,) = tracker.update([det(0.2)])
    assert track.missed == 0

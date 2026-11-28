import cv2
import numpy as np
import pytest

from glitchy.coverage import (
    EDGE_FILL_SECONDS,
    END_FILL_SECONDS,
    FULL_FRAME_SECONDS,
    build_plan,
    detect_any,
    grow,
    rotated_back,
)
from glitchy.detect import Detection

BOX = (0.3, 0.2, 0.2, 0.25)


def det(bbox=BOX, score=0.9) -> Detection:
    return Detection(bbox=bbox, score=score)


def white_rect_bbox(img: np.ndarray):
    ys, xs = np.nonzero(img)
    h, w = img.shape
    return (xs.min() / w, ys.min() / h, (xs.max() + 1 - xs.min()) / w, (ys.max() + 1 - ys.min()) / h)


@pytest.mark.parametrize("rotation,code", [(90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)])
def test_rotated_back_inverts_cv2_rotate(rotation, code):
    img = np.zeros((100, 200), np.uint8)
    img[20:45, 60:100] = 255
    found = white_rect_bbox(cv2.rotate(img, code))
    assert rotated_back(found, rotation) == pytest.approx(white_rect_bbox(img))


class PortraitOnly:
    """Finds the face only when the frame is rotated to portrait."""

    def __init__(self, bbox):
        self.bbox = bbox
        self.calls = []

    def detect(self, frame):
        self.calls.append(frame.shape[:2])
        h, w = frame.shape[:2]
        return [det(self.bbox)] if h > w else []


def test_detect_any_retries_rotated_and_maps_back():
    frame = np.zeros((100, 200, 3), np.uint8)
    detector = PortraitOnly((0.1, 0.3, 0.2, 0.4))
    found = detect_any(detector, frame, max_faces=3)
    assert len(found) == 1
    assert found[0].bbox == pytest.approx(rotated_back((0.1, 0.3, 0.2, 0.4), 90))
    assert detector.calls == [(100, 200), (200, 100)]


def test_detect_any_skips_rotation_when_upright_finds_a_face():
    class Upright:
        calls = 0

        def detect(self, frame):
            Upright.calls += 1
            return [det()]

    assert len(detect_any(Upright(), np.zeros((100, 200, 3), np.uint8), max_faces=3)) == 1
    assert Upright.calls == 1


def test_detect_any_drops_low_scores_and_caps_count():
    class Many:
        def detect(self, frame):
            return [det(score=s) for s in (0.2, 0.9, 0.8, 0.7)]

    found = detect_any(Many(), np.zeros((10, 10, 3), np.uint8), max_faces=2)
    assert [d.score for d in found] == [0.9, 0.8]


def test_grow_reaches_full_frame_and_clips():
    assert grow(BOX, 0.0) == pytest.approx(BOX)
    assert grow(BOX, 1.0) == pytest.approx((0.0, 0.0, 1.0, 1.0))
    x, y, w, h = grow(BOX, 0.5)
    assert x < BOX[0] and y < BOX[1] and x + w > BOX[0] + BOX[2] and 0 <= x and x + w <= 1


def test_plan_backfills_frames_before_first_detection():
    per_frame = [[]] * 5 + [[det()]] * 5
    plan = build_plan(per_frame, fps=30)
    assert all(plan.frames[i] for i in range(10))
    first = plan.frames[0][0]
    assert first.track == plan.frames[5][0].track
    assert first.bbox[2] > BOX[2]  # grown by its distance to the detection


def test_plan_holds_after_last_detection():
    plan = build_plan([[det()]] * 3 + [[]] * 20, fps=30)
    assert all(plan.frames[i] for i in range(23))


def test_plan_long_gap_grows_to_full_frame():
    fps = 10
    gap = int(fps * FULL_FRAME_SECONDS * 2) + 1
    plan = build_plan([[det()]] + [[]] * gap + [[det()]], fps=fps)
    middle = plan.frames[1 + gap // 2]
    assert any(b.bbox == pytest.approx((0.0, 0.0, 1.0, 1.0)) for b in middle)


A_BOX = (0.05, 0.3, 0.15, 0.2)
B_BOX = (0.6, 0.3, 0.15, 0.2)


def covers(boxes, bbox) -> bool:
    x, y, w, h = bbox
    return any(
        b.bbox[0] <= x + 1e-9 and b.bbox[1] <= y + 1e-9
        and b.bbox[0] + b.bbox[2] >= x + w - 1e-9 and b.bbox[1] + b.bbox[3] >= y + h - 1e-9
        for b in boxes
    )


def test_face_lost_while_another_stays_visible_is_bridged():
    fps = 30
    per_frame = [[det(A_BOX)] + ([det(B_BOX)] if i < 10 or i >= 40 else []) for i in range(60)]
    plan = build_plan(per_frame, fps=fps)
    assert all(covers(plan.frames[i], B_BOX) for i in range(60))


def test_bridged_face_keeps_one_track_id():
    per_frame = [[det(A_BOX)] + ([det(B_BOX)] if i < 10 or i >= 40 else []) for i in range(60)]
    plan = build_plan(per_frame, fps=30)
    ids_on_b = {b.track for i in (0, 25, 59) for b in plan.frames[i] if covers([b], B_BOX)}
    assert len(ids_on_b) == 1


def test_lost_face_is_covered_for_a_while_not_forever():
    fps = 30
    per_frame = [[det(A_BOX)] + ([det(B_BOX)] if i < 10 else []) for i in range(200)]
    plan = build_plan(per_frame, fps=fps)
    assert covers(plan.frames[10 + int(fps * END_FILL_SECONDS) - 1], B_BOX)
    assert len(plan.frames[199]) == 1 and covers(plan.frames[199], A_BOX)
    assert plan.frames[199][0].bbox[2] < 0.5


def test_face_leaving_at_the_edge_is_covered_only_briefly():
    fps = 30
    edge = (0.9, 0.3, 0.1, 0.2)
    per_frame = [[det(A_BOX)] + ([det(edge)] if i < 10 else []) for i in range(60)]
    plan = build_plan(per_frame, fps=fps)
    assert covers(plan.frames[10], edge)
    assert len(plan.frames[10 + int(fps * EDGE_FILL_SECONDS) + 1]) == 1


def test_detected_frames_cover_the_raw_detection_of_a_moving_face():
    per_frame = [[det((0.05 + 0.03 * i, 0.3, 0.1, 0.15))] for i in range(20)]
    plan = build_plan(per_frame, fps=30)
    for i in range(20):
        assert covers(plan.frames[i], per_frame[i][0].bbox)


def test_briefly_missed_frames_grow_from_both_detections():
    per_frame = [[det((0.1, 0.3, 0.1, 0.15))]] * 5 + [[]] * 3 + [[det((0.3, 0.3, 0.1, 0.15))]] * 5
    plan = build_plan(per_frame, fps=30)
    middle = plan.frames[6]
    assert len(middle) == 1  # one box per face, not one per neighbour
    assert covers(middle, (0.1, 0.3, 0.3, 0.15))


def test_plan_without_detections_is_empty():
    plan = build_plan([[]] * 10, fps=30)
    assert not plan.has_faces
    assert plan.frames == [[]] * 10


def test_plan_stats():
    plan = build_plan([[]] * 2 + [[det()]] * 3 + [[]] * 100, fps=30)
    assert plan.detected == 3
    assert plan.detected + plan.held + plan.filled == 105
    assert plan.held >= 2 and plan.filled > 0

from glitchy.detect import Detection, select_top


def det(score):
    return Detection(bbox=(0.1, 0.1, 0.2, 0.2), score=score)


def test_select_top_faces():
    picked = select_top([det(0.9), det(0.3), det(0.7), det(0.6)], n=2)
    assert [d.score for d in picked] == [0.9, 0.7]


def test_select_top_drops_low_scores():
    assert select_top([det(0.49), det(0.2)], n=3) == []
    assert [d.score for d in select_top([det(0.5), det(0.8)], n=5)] == [0.8, 0.5]

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from glitchy.detect import DETECTORS, MODELS_DIR, parse_detector_spec
from glitchy.errors import UsageError


def test_detector_spec_parse():
    spec = parse_detector_spec("yunet:/a/b.onnx")
    assert spec.name == "yunet" and spec.model == Path("/a/b.onnx")
    default = parse_detector_spec("mediapipe")
    assert default.model == DETECTORS["mediapipe"].default_model


def test_detector_spec_keeps_colons_in_path():
    assert parse_detector_spec("yunet:C:/m.onnx").model == Path("C:/m.onnx")


@pytest.mark.parametrize("bad", ["foo", "yunet:", ""])
def test_detector_spec_rejects(bad):
    with pytest.raises(UsageError):
        parse_detector_spec(bad)


def test_detectors_registered():
    assert set(DETECTORS) == {"mediapipe", "yunet"}
    for entry in DETECTORS.values():
        assert entry.default_model.parent == MODELS_DIR


needs_models = pytest.mark.skipif(
    not all(e.default_model.exists() for e in DETECTORS.values()),
    reason="bundled models are missing",
)


@needs_models
def test_detectors_registered_models_exist():
    for entry in DETECTORS.values():
        assert entry.default_model.is_file()


@needs_models
@pytest.mark.parametrize("name", ["mediapipe", "yunet"])
def test_detector_returns_empty_on_blank(name):
    detector = DETECTORS[name].factory(DETECTORS[name].default_model)
    try:
        assert detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []
    finally:
        detector.close()


@needs_models
@pytest.mark.skipif("GLITCHY_FACE_SAMPLE" not in os.environ, reason="no face sample given")
@pytest.mark.parametrize("name", ["mediapipe", "yunet"])
def test_detector_smoke_on_face(name):
    image = cv2.cvtColor(cv2.imread(os.environ["GLITCHY_FACE_SAMPLE"]), cv2.COLOR_BGR2RGB)
    detector = DETECTORS[name].factory(DETECTORS[name].default_model)
    try:
        dets = detector.detect(image)
    finally:
        detector.close()
    assert dets
    for d in dets:
        assert all(0.0 <= v <= 1.0 for v in d.bbox)
        assert 0.0 <= d.score <= 1.0

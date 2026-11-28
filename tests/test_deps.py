import importlib
import shutil
from pathlib import Path

import pytest

from glitchy import deps
from glitchy.detect import DetectorSpec
from glitchy.errors import DependencyError


@pytest.fixture
def model(tmp_path) -> Path:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"x")
    return path


def test_deps_ok(model):
    deps.check_dependencies(DetectorSpec("yunet", model))


def test_deps_reports_all_missing(monkeypatch, tmp_path):
    real_which, real_import = shutil.which, importlib.import_module
    monkeypatch.setattr(deps.shutil, "which", lambda b: None if b == "ffprobe" else real_which(b))

    def fake_import(name):
        if name == "mediapipe":
            raise ImportError("no mediapipe")
        return real_import(name)

    monkeypatch.setattr(deps.importlib, "import_module", fake_import)
    with pytest.raises(DependencyError) as exc:
        deps.check_dependencies(DetectorSpec("mediapipe", tmp_path / "missing.tflite"))
    message = str(exc.value)
    assert "ffprobe" in message
    assert "mediapipe" in message
    assert "missing.tflite" in message
    assert "brew install ffmpeg" in message


def test_deps_missing_encoder(monkeypatch, model):
    monkeypatch.setattr(deps, "_ffmpeg_encoders", lambda: {"libx264"})
    with pytest.raises(DependencyError, match="libx265"):
        deps.check_dependencies(DetectorSpec("yunet", model))


def test_deps_videotoolbox_needs_only_videotoolbox_encoders(monkeypatch, model):
    monkeypatch.setattr(deps, "_ffmpeg_encoders", lambda: {"hevc_videotoolbox", "h264_videotoolbox"})
    deps.check_dependencies(DetectorSpec("yunet", model), encoder="videotoolbox")


def test_deps_missing_videotoolbox(monkeypatch, model):
    monkeypatch.setattr(deps, "_ffmpeg_encoders", lambda: {"libx264", "libx265"})
    with pytest.raises(DependencyError, match="hevc_videotoolbox"):
        deps.check_dependencies(DetectorSpec("yunet", model), encoder="videotoolbox")

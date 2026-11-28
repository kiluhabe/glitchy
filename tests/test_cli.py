from pathlib import Path

import pytest

from glitchy.cli import main
from glitchy.effects.params import MOTION_NAMES
from glitchy.errors import UsageError
from glitchy.motion import MOTIONS
from glitchy.pipeline import resolve_output


def exit_code(argv: list[str]) -> int:
    try:
        return main(argv)
    except SystemExit as e:
        return e.code


def test_output_path_default_and_force(tmp_path):
    src = tmp_path / "clip.MOV"
    src.touch()
    expected = tmp_path / "clip_glitched.MOV"
    assert resolve_output(src, None, force=False) == expected
    expected.touch()
    with pytest.raises(UsageError):
        resolve_output(src, None, force=False)
    assert resolve_output(src, None, force=True) == expected


def test_output_cannot_be_input(tmp_path):
    src = tmp_path / "clip.mp4"
    src.touch()
    with pytest.raises(UsageError):
        resolve_output(src, src, force=True)


def test_motion_names_match_registry():
    assert set(MOTION_NAMES) == set(MOTIONS)


@pytest.mark.parametrize(
    "extra",
    [
        ["--intensity", "2"],
        ["--max-faces", "0"],
        ["--detector", "foo"],
        ["--effect", "blur"],
        ["--target", "person"],
    ],
)
def test_cli_rejects_bad_args(tmp_path, extra):
    src = tmp_path / "clip.mp4"
    src.touch()
    argv = [str(src), "--effect", "pixelsort", *extra]
    assert exit_code(argv) == 2


def test_cli_rejects_missing_input(tmp_path, capsys):
    assert exit_code([str(tmp_path / "nope.mp4"), "--effect", "displace"]) == 2
    assert "nope.mp4" in capsys.readouterr().err

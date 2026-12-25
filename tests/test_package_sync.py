"""Tests for syncing the packaging environment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "package"
sys.path.insert(0, str(PACKAGE_DIR))

import sync  # noqa: E402


def _git(path: Path, *args: str) -> None:
    subprocess.run(("git", "-C", str(path), *args), check=True, capture_output=True)


def _make_checkout(path: Path) -> sync.Sibling:
    path.mkdir()
    _git(path, "init", "-q")
    (path / "module.py").write_text("")
    _git(path, "add", ".")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return sync.Sibling(path.name, path)


def test_requirements_list_every_sibling_once() -> None:
    siblings = sync.read_siblings()
    names = [sibling.name for sibling in siblings]

    assert {"image2image", "image2image-io", "image2image-reg", "imzy", "pytsf"} <= set(names)
    assert len(names) == len(set(names))
    assert {sibling.name: sibling.path for sibling in siblings}["pytsf"].name == "timsMac"
    assert {sibling.name: sibling.path for sibling in siblings}["image2image"] == PACKAGE_DIR.parent
    assert all(sibling.path.is_absolute() for sibling in siblings)


def test_read_siblings_ignores_registry_packages_and_merges_marker_variants(tmp_path: Path) -> None:
    requirements = tmp_path / "package" / "requirements.in"
    requirements.parent.mkdir()
    requirements.write_text(
        "# comment\n"
        "image2image[pyqt6] @ ..\n"
        "qtextra[console] @ ../../qtextra ; sys_platform != 'win32'\n"
        "qtextra[console,sentry] @ ../../qtextra ; sys_platform == 'win32'\n"
        "pyqt6>=6.9.1\n"
    )

    assert sync.read_siblings(requirements) == [
        sync.Sibling("image2image", tmp_path.resolve()),
        sync.Sibling("qtextra", (tmp_path / ".." / "qtextra").resolve()),
    ]


def test_only_moved_or_dirty_checkouts_are_rebuilt(tmp_path: Path) -> None:
    same = _make_checkout(tmp_path / "same")
    moved = _make_checkout(tmp_path / "moved")
    dirty = _make_checkout(tmp_path / "dirty")
    new = _make_checkout(tmp_path / "new")
    not_git = sync.Sibling("plain", tmp_path)
    installed = {s.name: sync.git_commit(s.path) for s in (same, moved, dirty)}
    (moved.path / "module.py").write_text("x = 1")
    _git(moved.path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "move")
    (dirty.path / "untracked.py").write_text("")

    siblings = [same, moved, dirty, new, not_git]

    assert sync.changed_siblings(siblings, installed) == ["moved", "dirty", "new", "plain"]


def test_sync_rebuilds_changed_siblings_and_records_their_commits(tmp_path: Path) -> None:
    checkout = _make_checkout(tmp_path / "lib")
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    commands: list[tuple[list[str], dict[str, str] | None]] = []

    with (
        patch.object(sync, "read_siblings", return_value=[checkout]),
        patch.object(sync, "_run", side_effect=lambda command, dry_run, env=None: commands.append((command, env))),
    ):
        assert sync.sync_environment(python) == ["lib"]
        assert sync.sync_environment(python) == []

    resolve, first, check, second = commands[0], commands[1], commands[2], commands[3]
    assert resolve[0][:3] == ["uv", "pip", "compile"]  # a moved sibling may have changed its dependencies
    assert first[0][:3] == ["uv", "pip", "sync"]
    assert first[0][-2:] == ["--reinstall-package", "lib"]
    assert first[1] == sync.RUST_BUILD_ENV
    assert "--reinstall-package" not in second[0]
    assert check[0] == (str(python), "-c", sync.NATIVE_CHECK)
    assert json.loads((tmp_path / "venv" / sync.STATE_FILENAME).read_text()) == {"lib": sync.git_commit(checkout.path)}


def test_dry_run_does_not_record_state(tmp_path: Path) -> None:
    checkout = _make_checkout(tmp_path / "lib")
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)

    with patch.object(sync, "read_siblings", return_value=[checkout]), patch.object(sync.subprocess, "run") as run:
        sync.sync_environment(python, dry_run=True)

    assert not any(call.args[0][0] == "uv" for call in run.call_args_list)
    assert not (tmp_path / "venv" / sync.STATE_FILENAME).exists()


def test_lock_is_recompiled_when_requirements_are_newer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requirements = tmp_path / "requirements.in"
    lock = tmp_path / "requirements.txt"
    lock.write_text("")
    requirements.write_text("")
    monkeypatch.setattr(sync, "REQUIREMENTS", requirements)
    monkeypatch.setattr(sync, "LOCK", lock)
    os.utime(lock, (1, 1))

    with (
        patch.object(sync, "read_siblings", return_value=[]),
        patch.object(sync, "_run"),
        patch.object(sync, "compile_lock") as compile_lock,
    ):
        sync.sync_environment(tmp_path / "venv" / "bin" / "python", dry_run=True)
        compile_lock.assert_called_once()
        os.utime(lock, None)
        compile_lock.reset_mock()
        sync.sync_environment(tmp_path / "venv" / "bin" / "python", dry_run=True)
        compile_lock.assert_not_called()


def test_lock_overrides_point_libraries_at_checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requirements = tmp_path / "requirements.in"
    requirements.write_text("# comment\nimzy @ ../../imzy\npyqt6>=6.9.1\n")
    monkeypatch.setattr(sync, "REQUIREMENTS", requirements)
    captured: dict[str, object] = {}

    def _capture(command: list[str], **_kwargs: object) -> None:
        captured["command"] = command
        captured["overrides"] = Path(command[command.index("--overrides") + 1]).read_text()

    with patch.object(sync, "_run", side_effect=_capture):
        sync.compile_lock(tmp_path / "python", upgrade=True)

    assert captured["overrides"] == "imzy @ ../../imzy\n"
    assert captured["command"][-1] == "--upgrade"


def test_stale_build_output_is_removed_only_when_ignored(tmp_path: Path) -> None:
    ignored = _make_checkout(tmp_path / "ignored")
    tracked = _make_checkout(tmp_path / "tracked")
    for checkout in (ignored, tracked):
        (checkout.path / "build" / "lib").mkdir(parents=True)
        (checkout.path / "build" / "lib" / "deleted_module.py").write_text("")
    (ignored.path / ".gitignore").write_text("build/\n")
    no_output = _make_checkout(tmp_path / "clean")
    extension = _make_checkout(tmp_path / "extension")
    (extension.path / "build" / "lib.macosx-11.0-arm64-cpython-312").mkdir(parents=True)
    (extension.path / ".gitignore").write_text("build/\n")

    assert sync.remove_stale_build_output(extension.path)
    assert sync.remove_stale_build_output(ignored.path)
    assert not sync.remove_stale_build_output(tracked.path)
    assert not sync.remove_stale_build_output(no_output.path)
    assert not (ignored.path / "build").exists()
    assert (tracked.path / "build" / "lib" / "deleted_module.py").exists()

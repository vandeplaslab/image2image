"""Tests for the launcher window."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from image2image.main import READY_FILE_ENV
from image2image.qt._apps import APPS, GROUPS
from image2image.utils.recent import add_recent, load_recent


@pytest.mark.parametrize("is_win", [True, False])
def test_new_window_quotes_paths_only_on_windows(monkeypatch: pytest.MonkeyPatch, is_win: bool) -> None:
    """Only the Windows command line needs quoted paths; elsewhere each argument is passed through as is."""
    import koyo.system

    from image2image.qt import _dialog_base

    started = {}

    class FakeProcess:
        def setProgram(self, program: str) -> None:
            started["program"] = program

        def setArguments(self, arguments: list[str]) -> None:
            started["arguments"] = arguments

        def setNativeArguments(self, arguments: str) -> None:
            started["arguments"] = arguments

        def startDetached(self) -> None:
            started["started"] = True

    monkeypatch.setattr(koyo.system, "IS_WIN", is_win)
    monkeypatch.setattr(koyo.system, "IS_MAC", False)
    monkeypatch.setattr(_dialog_base, "QProcess", FakeProcess)
    monkeypatch.setenv("IMAGE2IMAGE_PROGRAM", "i2i")
    _dialog_base.create_new_window("register", "--project_dir", "/data/my project.i2r.json")
    if is_win:
        assert started["arguments"] == '--tool register --project_dir "/data/my project.i2r.json"'
    else:
        assert started["arguments"] == ["--tool", "register", "--project_dir", "/data/my project.i2r.json"]
    assert started["started"]


def test_every_app_has_a_known_group_and_opener() -> None:
    from image2image.qt._dialog_base import Window

    assert {app.group for app in APPS} == set(GROUPS)
    assert len({app.key for app in APPS}) == len(APPS)
    for app in APPS:
        assert callable(getattr(Window, app.opener))


def test_spinner_waits_for_ready_file(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    from image2image.qt.launcher import Launcher

    seen: list[str | None] = []
    launcher = Launcher(None)
    qtbot.addWidget(launcher)
    launcher.on_open_app(lambda: seen.append(os.environ.get(READY_FILE_ENV)))
    assert READY_FILE_ENV not in os.environ
    assert seen[0] and launcher.spinner.isVisibleTo(launcher)
    launcher._check_ready()
    assert launcher.spinner.isVisibleTo(launcher)
    Path(seen[0]).touch()
    launcher._check_ready()
    assert not launcher.spinner.isVisibleTo(launcher)
    assert not Path(seen[0]).exists()


def test_recent_panel_opens_item_in_its_app(qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from image2image.qt.launcher import Launcher

    calls = []
    monkeypatch.setattr("image2image.qt._dialog_base.create_new_window", lambda *args: calls.append(args))
    add_recent(tmp_path, "elastix", "project")
    add_recent(tmp_path / "gone", "register", "project")
    launcher = Launcher(None)
    qtbot.addWidget(launcher)
    assert launcher.recent_list.count() == 2

    launcher.on_open_recent(launcher.recent_list.item(1).data(256))
    assert calls == [("elastix", "--project_dir", str(tmp_path.resolve()))]
    launcher._ready_timer.stop()

    launcher.on_open_recent(launcher.recent_list.item(0).data(256))
    assert len(calls) == 1
    assert [item.tool for item in load_recent()] == ["elastix"]

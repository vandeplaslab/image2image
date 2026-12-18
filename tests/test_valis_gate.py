"""Tests for when the Valis app is listed and allowed to run."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from qtextra.widgets.qt_tile import QtTileWidget

from image2image.config import STATE
from image2image.qt._dialog_wsi import ImageWsiPluginWidget
from image2image.qt.launcher import Launcher

ENV_VAR = "IMAGE2IMAGE_I2REG_PATH"


@pytest.fixture
def no_valis(monkeypatch) -> None:
    """Pretend that image2image-valis is not installed and no i2reg path is set."""
    monkeypatch.setattr(type(STATE), "allow_valis", property(lambda self: False))
    monkeypatch.delenv(ENV_VAR, raising=False)


@pytest.fixture
def i2reg_file(tmp_path: Path) -> Path:
    """Stand-in for an i2reg executable."""
    path = tmp_path / "i2reg"
    path.write_text("")
    return path


def test_run_allowed_when_valis_installed(monkeypatch) -> None:
    monkeypatch.setattr(type(STATE), "allow_valis", property(lambda self: True))
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert STATE.allow_valis_run


def test_run_not_allowed_without_valis(no_valis) -> None:
    assert not STATE.allow_valis_run


def test_run_allowed_with_i2reg_path(no_valis, monkeypatch, i2reg_file: Path) -> None:
    monkeypatch.setenv(ENV_VAR, str(i2reg_file))
    assert STATE.allow_valis_run


def test_run_not_allowed_with_missing_i2reg_path(no_valis, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "missing"))
    assert not STATE.allow_valis_run


def test_setup_i2reg_path_from_config_enables_run(no_valis, monkeypatch, i2reg_file: Path) -> None:
    plugin = SimpleNamespace(RUN_DISABLED=True, CONFIG=SimpleNamespace(env_i2reg=str(i2reg_file)))
    ImageWsiPluginWidget.setup_i2reg_path(plugin)  # type: ignore[arg-type]
    assert not plugin.RUN_DISABLED


def test_setup_i2reg_path_from_environment_enables_run(no_valis, monkeypatch, i2reg_file: Path) -> None:
    """A path inherited from the environment (e.g. from the parent process) also enables running."""
    monkeypatch.setenv(ENV_VAR, str(i2reg_file))
    plugin = SimpleNamespace(RUN_DISABLED=True, CONFIG=SimpleNamespace(env_i2reg=""))
    ImageWsiPluginWidget.setup_i2reg_path(plugin)  # type: ignore[arg-type]
    assert not plugin.RUN_DISABLED


def test_setup_i2reg_path_keeps_run_disabled_without_backend(no_valis) -> None:
    plugin = SimpleNamespace(RUN_DISABLED=True, CONFIG=SimpleNamespace(env_i2reg=""))
    ImageWsiPluginWidget.setup_i2reg_path(plugin)  # type: ignore[arg-type]
    assert plugin.RUN_DISABLED


def test_launcher_lists_valis_app(qtbot) -> None:
    launcher = Launcher(None)
    qtbot.addWidget(launcher)
    titles = [tile._tile.title for tile in launcher.findChildren(QtTileWidget)]
    assert "Valis<br>App" in titles

"""Viewer test utilities."""

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QSplitter

from image2image.qt.dialog_convert import ImageConvertWindow
from image2image.qt.dialog_crop import ImageCropWindow
from image2image.qt.dialog_elastix import ImageElastixPlugin, ImageElastixWindow
from image2image.qt.dialog_elastix3d import ImageElastix3dWindow
from image2image.qt.dialog_fusion import ImageFusionWindow
from image2image.qt.dialog_merge import ImageMergeWindow
from image2image.qt.dialog_register import ImageRegistrationPlugin, ImageRegistrationWindow
from image2image.qt.dialog_runner import ImageRunnerWindow
from image2image.qt.dialog_valis import ImageValisPlugin, ImageValisWindow
from image2image.qt.dialog_viewer import ImageViewerWindow
from image2image.qt.launcher import Launcher


def _assert_unique_menu_shortcuts(window) -> None:
    """Check that the window has menu shortcuts and that no two actions share one."""
    keys = [key for key, _ in window.menu_shortcuts()]
    assert keys, "Expected at least one menu shortcut."
    assert len(keys) == len(set(keys)), f"Duplicate shortcuts: {sorted(k for k in set(keys) if keys.count(k) > 1)}"


def test_window_launcher(qtbot) -> None:
    """Test Launcher."""
    window = Launcher(None)
    qtbot.addWidget(window)
    assert isinstance(window, Launcher), "Window is not an instance of Launcher."


def test_window_window(qtbot) -> None:
    """Test ImageViewerWindow."""
    window = ImageViewerWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageViewerWindow), "Window is not an instance of ImageViewerWindow."


def test_window_crop(qtbot) -> None:
    """Test ImageCropWindow."""
    window = ImageCropWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageCropWindow), "Window is not an instance of ImageCropWindow."


def test_window_register(qtbot) -> None:
    """Test ImageRegistrationWindow."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert "Fiducials App" in window.windowTitle()


def test_window_register_loads_project(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test ImageRegistrationWindow loads a supplied project file."""
    project_path = tmp_path / "project.i2r.json"
    project_path.write_text("{}")
    loaded: list[str | Path] = []
    monkeypatch.setattr(ImageRegistrationPlugin, "_on_load_from_project", lambda _self, path: loaded.append(path))

    window = ImageRegistrationWindow(None, run_check_version=False, project_dir=project_path)
    qtbot.addWidget(window)

    assert loaded == [project_path]


def test_window_elastix(qtbot) -> None:
    """Test ImageElastixWindow."""
    window = ImageElastixWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageElastixWindow), "Window is not an instance of ImageElastixWindow."


@pytest.mark.parametrize(
    "window_class", [ImageViewerWindow, ImageElastixWindow, ImageCropWindow, ImageRegistrationWindow]
)
def test_viewer_settings_splitter(
    qtbot: QtBot, window_class: type[ImageViewerWindow | ImageElastixWindow | ImageCropWindow | ImageRegistrationWindow]
) -> None:
    """Moving the divider gives the settings pane space from the viewer."""
    window = window_class(None, run_check_version=False)
    qtbot.addWidget(window)
    splitter = window.findChild(QSplitter)
    assert isinstance(splitter, QSplitter)
    assert splitter.orientation() == Qt.Orientation.Horizontal
    assert splitter.count() == 2
    if isinstance(window, ImageRegistrationWindow):
        assert splitter.widget(0).isAncestorOf(window.view_fixed.widget)
        assert splitter.widget(0).isAncestorOf(window.view_moving.widget)
        assert splitter.widget(1).isAncestorOf(window.plugin._fixed_widget)
        assert splitter.widget(1).isAncestorOf(window.plugin._moving_widget)
    else:
        assert splitter.widget(0) is window.view.widget
        assert splitter.widget(1).isAncestorOf(window._image_widget)

    splitter.resize(1600, 800)
    splitter.setSizes([1000, 600])
    viewer_width, settings_width = splitter.sizes()
    splitter.moveSplitter(viewer_width - 100, 1)

    assert splitter.sizes() == [viewer_width - 100, settings_width + 100]


@pytest.mark.parametrize(
    ("window_class", "plugin_class"),
    [(ImageElastixWindow, ImageElastixPlugin), (ImageValisWindow, ImageValisPlugin)],
)
def test_window_wsi_loads_project(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    window_class: type[ImageElastixWindow | ImageValisWindow],
    plugin_class: type[ImageElastixPlugin | ImageValisPlugin],
) -> None:
    """Test Elastix/Valis windows load a supplied project directory."""
    project_dir = tmp_path / "project.wsireg"
    project_dir.mkdir()
    loaded: list[str | Path] = []
    monkeypatch.setattr(plugin_class, "_on_load_from_project", lambda _self, path: loaded.append(path))

    window = window_class(None, run_check_version=False, project_dir=project_dir)
    qtbot.addWidget(window)

    assert loaded == [project_dir]


def test_window_valis(qtbot) -> None:
    """Test ImageValisWindow."""
    window = ImageValisWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageValisWindow), "Window is not an instance of ImageValisWindow."


def test_window_runner(qtbot) -> None:
    """Test ImageRunnerWindow."""
    window = ImageRunnerWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageRunnerWindow), "Window is not an instance of ImageRunnerWindow."


@pytest.mark.xfail(reason="Flaky...")
def test_window_elastix3d(qtbot) -> None:
    """Test ImageElastix3dWindow."""
    window = ImageElastix3dWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageElastix3dWindow), "Window is not an instance of ImageElastix3dWindow."


def test_window_merge(qtbot) -> None:
    """Test ImageMergeWindow."""
    window = ImageMergeWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageMergeWindow), "Window is not an instance of ImageMergeWindow."


def test_window_fusion(qtbot) -> None:
    """Test ImageFusionWindow."""
    window = ImageFusionWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageFusionWindow), "Window is not an instance of ImageFusionWindow."


def test_window_convert(qtbot) -> None:
    """Test ImageConvertWindow."""
    window = ImageConvertWindow(None)
    qtbot.addWidget(window)
    _assert_unique_menu_shortcuts(window)
    assert isinstance(window, ImageConvertWindow), "Window is not an instance of ImageConvertWindow."

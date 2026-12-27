"""Serial workflow and calibrated volume controls."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from image2image.qt.dialog_elastix3d import ImageElastix3dWindow


def test_serial_tabs_and_settings(qtbot: QtBot, tmp_path: Path) -> None:
    from qtpy.QtCore import Qt

    from test_serial import make_project

    window = ImageElastix3dWindow(None, run_check_version=False, serial_mode=True)
    qtbot.addWidget(window)
    panel = window.serial_panel
    assert [panel.tabs.tabText(index) for index in range(3)] == ["Sections", "Registration", "Volume"]
    assert not panel.register_btn.isEnabled()
    window.registration = make_project(tmp_path)
    panel.refresh()
    assert panel.register_btn.isEnabled()
    assert not panel.reconstruct_btn.isEnabled()
    keys = panel.settings.ordered_keys(window.registration)
    window.registration.images[keys[-1]].is_reference = True
    assert window.check_if_can_update(window.registration.images[keys[-1]], silent=True)
    panel.set_section_number(keys[-1], 8)
    assert panel.settings.section_numbers[keys[-1]] == 8
    with pytest.raises(ValueError):
        panel.set_section_number(keys[-1], 1)
    panel.spacing.setValue(7.5)
    assert panel.settings.spacing_um == 7.5
    assert panel.settings.canvas_xywh is None
    panel.tabs.setCurrentIndex(2)
    assert not window._handle_key_press(Qt.Key.Key_Q)
    panel.dispose()
    window.serial_panel = None


def test_legacy_window_stays_available(qtbot: QtBot) -> None:
    window = ImageElastix3dWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    assert window.serial_panel is None
    assert window.project_mode.count() == 4
    assert window.table.isColumnHidden(window.TABLE_CONFIG.quality)


@pytest.mark.parametrize("rgb", [False, True])
@pytest.mark.usefixtures("skip_hidden_canvas_gpu_sync")
def test_volume_views_and_reopen(qtbot: QtBot, tmp_path: Path, rgb: bool) -> None:
    from image2image_io.volume import write_volume

    from image2image.qt._serial_volume import SerialVolumeWidget

    path = write_volume(
        tmp_path / "volume.ome.zarr",
        shape=(3 if rgb else 2, 5, 12, 14),
        dtype=np.dtype("uint8"),
        spacing=(7.5, 0.5, 0.5),
        origin=(0, -2, 3),
        channel_names=["R", "G", "B"] if rgb else ["a", "b"],
        present=[True, False, True, True, True],
        read_tile=lambda c, z, y, x, h, w: np.full((h, w), z + c, dtype=np.uint8),
        provenance={"rgb": rgb},
    )
    widget = SerialVolumeWidget()
    widget.PREVIEW_BYTES = 512
    qtbot.addWidget(widget)
    widget.open(path)
    qtbot.waitUntil(lambda: bool(widget.preview.viewer.layers), timeout=15000)
    first = widget.views[0][0].viewer
    first.dims.set_current_step((0, 1, 2), (1, 3, 4))
    assert all(view.viewer.dims.current_step == (1, 3, 4) for view, _order in widget.views)
    assert "Missing/excluded" in widget.coordinates.text()
    assert "7.500" in widget.coordinates.text()
    assert widget.preview.viewer.dims.ndisplay == 3
    assert widget.preview.viewer.layers[0].data.nbytes <= widget.PREVIEW_BYTES
    widget.contrast[0].setValue(1)
    widget.contrast[1].setValue(20)
    assert all(view.viewer.layers[0].contrast_limits == [1, 20] for view, _order in widget.views)
    assert widget.preview.viewer.layers[0].contrast_limits == [1, 20]
    assert widget.volume.levels[0][0, 0, 0, 0].compute() == 0
    widget.channel.setCurrentIndex(1)
    qtbot.waitUntil(lambda: bool(widget.preview.viewer.layers), timeout=15000)
    assert first.layers[0].name == ("G" if rgb else "b")
    widget.dispose()


def write_test_volume(path: Path, dtype: str, levels: int = 1, **kwargs: Any) -> Path:
    """Write a small volume whose voxels hold checkerboard ids, so that averaging them would show."""
    from image2image_io.volume import write_volume

    options = {"shape": (1, 5, 12, 14), "spacing": (7.5, 0.5, 0.5), "origin": (0, -2, 3), **kwargs}

    def read_tile(c: int, z: int, y: int, x: int, h: int, w: int) -> np.ndarray:
        yy, xx = np.mgrid[y : y + h, x : x + w]
        return ((yy + xx) % 2 * 100 + z).astype(dtype)

    return write_volume(
        path,
        dtype=np.dtype(dtype),
        channel_names=[f"c{index}" for index in range(options["shape"][0])],
        present=[True] * options["shape"][1],
        read_tile=read_tile,
        tile_size=512 if levels == 1 else 7,
        **options,
    )


@pytest.mark.parametrize("levels", [1, 2])
@pytest.mark.usefixtures("skip_hidden_canvas_gpu_sync")
def test_label_overlay(qtbot: QtBot, tmp_path: Path, levels: int) -> None:
    import dask.array as da
    from napari.layers import Labels

    from image2image.qt._serial_volume import SerialVolumeWidget

    path = write_test_volume(tmp_path / "volume.ome.zarr", "uint16", levels, shape=(2, 5, 12, 14))
    labels_path = write_test_volume(tmp_path / "labels.ome.zarr", "uint32")
    widget = SerialVolumeWidget()
    widget.PREVIEW_BYTES = 512
    qtbot.addWidget(widget)
    with pytest.raises(ValueError, match="Open an intensity volume"):
        widget.open_labels(labels_path)
    assert not widget.labels_btn.isEnabled()

    def layers() -> list[Labels]:
        views = [*(view for view, _order in widget.views), widget.preview]
        return [layer for view in views for layer in view.viewer.layers if isinstance(layer, Labels)]

    # The labels wait for the preview they are aligned with.
    widget.open(path)
    assert len(widget.volume.levels) == levels
    widget.open_labels(labels_path)
    assert widget.labels_controls.isEnabled()
    qtbot.waitUntil(lambda: len(layers()) == 4, timeout=15000)
    first = widget.views[0][0].viewer
    first.dims.set_current_step((0, 1, 2), (1, 3, 4))
    for view, order in widget.views:
        image, labels = view.viewer.layers
        assert view.viewer.dims.order == order
        assert view.viewer.dims.current_step == (1, 3, 4)
        np.testing.assert_allclose(labels.scale, image.scale)
        np.testing.assert_allclose(labels.translate, image.translate)
        assert labels.multiscale == image.multiscale == (levels > 1)
        arrays = list(labels.data) if levels > 1 else [labels.data]
        assert all(isinstance(array, da.Array) for array in arrays)
        assert [array.shape for array in arrays] == [level.shape[1:] for level in widget.volume.levels]
        assert set(np.unique(arrays[-1].compute()) % 100) == set(range(5))
        assert labels.get_value((7.5, -2 + 3 * 0.5, 3 + 4 * 0.5), world=True) is not None
    image, labels = widget.preview.viewer.layers
    expected = widget.labels.levels[0][0].compute()
    strides = np.round(labels.scale / widget.volume.spacing).astype(int)
    np.testing.assert_array_equal(labels.data, expected[:: strides[0], :: strides[1], :: strides[2]])
    assert labels.data.nbytes <= widget.PREVIEW_BYTES
    np.testing.assert_allclose(labels.translate, image.translate)

    widget.contrast[1].setValue(300)
    assert all(view.viewer.layers[0].contrast_limits[1] == 300 for view, _order in widget.views)
    widget.labels_visible.setChecked(False)
    widget.labels_opacity.setValue(30)
    assert all(not layer.visible and layer.opacity == 0.3 for layer in layers())
    widget.labels_visible.setChecked(True)
    assert all(layer.visible for layer in layers())
    # Changing the channel keeps the overlay.
    widget.channel.setCurrentIndex(1)
    qtbot.waitUntil(lambda: len(layers()) == 4, timeout=15000)
    assert first.layers[0].name == "c1"
    assert layers()[0].opacity == 0.3

    # The label preview is added to, or removed from, a preview that is already shown.
    widget.clear_labels()
    assert not layers()
    assert not widget.labels_controls.isEnabled()
    assert len(widget.preview.viewer.layers) == 1
    preview = widget.preview.viewer.layers[0]
    first.dims.set_current_step((0, 1, 2), (3, 5, 6))
    widget.open_labels(labels_path)
    assert all(view.viewer.dims.current_step == (3, 5, 6) for view, _order in widget.views)
    qtbot.waitUntil(lambda: len(layers()) == 4, timeout=15000)
    assert widget.preview.viewer.layers[0] is preview

    widget.open(write_test_volume(tmp_path / "other.ome.zarr", "uint16"))
    assert widget.labels is None
    assert not layers()
    qtbot.waitUntil(lambda: bool(widget.preview.viewer.layers), timeout=15000)
    assert not layers()
    widget.open_labels(labels_path)
    widget.dispose()
    qtbot.waitUntil(lambda: not widget._workers, timeout=15000)
    assert widget.labels is None
    assert not layers()


@pytest.mark.usefixtures("skip_hidden_canvas_gpu_sync")
def test_same_grid_label_preview(qtbot: QtBot, tmp_path: Path) -> None:
    """Within the memory limit, labels share the grid of an intensity preview made from a pyramid level."""
    from image2image.qt._serial_volume import SerialVolumeWidget

    widget = SerialVolumeWidget()
    widget.PREVIEW_BYTES = 300
    qtbot.addWidget(widget)
    widget.open(write_test_volume(tmp_path / "volume.ome.zarr", "uint16", 2))
    widget.open_labels(write_test_volume(tmp_path / "labels.ome.zarr", "uint8"))
    qtbot.waitUntil(lambda: len(widget.preview.viewer.layers) == 2, timeout=15000)
    image, labels = widget.preview.viewer.layers
    assert labels.data.shape == image.data.shape
    np.testing.assert_allclose(labels.scale, image.scale)
    widget.dispose()


@pytest.mark.parametrize(
    ("dtype", "options", "message"),
    [
        ("uint16", {"shape": (1, 5, 12, 13)}, "shape"),
        ("uint16", {"spacing": (7.5, 0.5, 0.6)}, "spacing"),
        ("uint16", {"origin": (0, -2, 4)}, "origin"),
        ("float32", {}, "unsigned"),
    ],
)
@pytest.mark.usefixtures("skip_hidden_canvas_gpu_sync")
def test_mismatched_labels_are_refused(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str, options: dict[str, Any], message: str
) -> None:
    from image2image.qt import _serial_volume

    widget = _serial_volume.SerialVolumeWidget()
    qtbot.addWidget(widget)
    widget.open(write_test_volume(tmp_path / "volume.ome.zarr", "uint16"))
    widget.open_labels(write_test_volume(tmp_path / "labels.ome.zarr", "uint8"))
    qtbot.waitUntil(lambda: len(widget.preview.viewer.layers) == 2, timeout=15000)
    views = [*(view for view, _order in widget.views), widget.preview]
    before = [list(view.viewer.layers) for view in views]
    labels = widget.labels
    path = write_test_volume(tmp_path / "mismatched.ome.zarr", dtype, **options)
    with pytest.raises(ValueError, match=message):
        widget.open_labels(path)
    warnings = []
    monkeypatch.setattr(_serial_volume.hp, "get_directory", lambda *_args, **_kwargs: str(path))
    monkeypatch.setattr(_serial_volume.hp, "warn_pretty", lambda _parent, text: warnings.append(text))
    widget.labels_btn.click()
    assert message in warnings[0]
    assert widget.labels is labels
    assert [list(view.viewer.layers) for view in views] == before
    widget.dispose()


def test_registration_quality(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qtpy.QtCore import Qt

    from image2image.qt._wsi._quality import QualityDialog
    from image2image.utils.serial import save_serial_project
    from test_serial import add_identity_registration, add_quality, make_project, make_quality

    project = make_project(tmp_path)
    add_identity_registration(project, tmp_path / "registered")
    add_quality(project, {"1": make_quality(), "3": make_quality("fail", ["tissue overlap 0.40 below 0.64"])})
    path = tmp_path / "stack.i2wsiprep.json"
    save_serial_project(path, project)
    window = ImageElastix3dWindow(None, run_check_version=False, serial_mode=True, project_dir=path)
    qtbot.addWidget(window)
    panel, table, column = window.serial_panel, window.table, window.TABLE_CONFIG.quality
    qtbot.waitUntil(lambda: window.data_model.n_paths == 3 and table.rowCount() == 3, timeout=15000)
    assert not table.isColumnHidden(column)

    def rows() -> dict[int, int]:
        return {table.get_value(window.TABLE_CONFIG.image_order, row): row for row in range(table.rowCount())}

    def statuses() -> dict[int, str]:
        return {number: table.get_value(column, row) for number, row in rows().items()}

    qtbot.waitUntil(lambda: statuses() == {1: "pass", 2: "", 3: "fail"}, timeout=15000)
    colors = {
        number: table.model().index(row, column).data(Qt.ItemDataRole.BackgroundRole).color().name()
        for number, row in rows().items()
    }
    assert colors[1] != colors[3]
    assert panel.quality_tooltip(rows()[3]) == "Registered to section 2: fail\n- tissue overlap 0.40 below 0.64"
    assert panel.quality_tooltip(rows()[2]) == ""
    assert "Check 1 of 2 measured pairs: 3 -> 2 (fail)" in panel.quality_label.text()

    dialogs = []
    monkeypatch.setattr(QualityDialog, "exec_", lambda dialog: dialogs.append(dialog), raising=False)
    panel.quality_btn.click()
    assert dialogs[0].table.item(0, 0).text().endswith("section 2: pass")
    assert dialogs[0].measure_btn.isHidden()

    # A stale registration has no current quality.
    panel.preset.setCurrentIndex(1)
    assert set(statuses().values()) == {""}
    assert panel.quality_label.text() == ""
    assert not panel.quality_btn.isEnabled()
    panel.preset.setCurrentIndex(0)
    assert statuses()[3] == "fail"

    # Results registered before the quality was recorded stay usable.
    add_quality(window.registration, {})
    panel.refresh()
    assert statuses() == {1: "n/a", 2: "", 3: "n/a"}
    assert "not measured" in panel.quality_tooltip(rows()[1])
    assert "not measured" in panel.quality_label.text()
    assert panel.reconstruct_btn.isEnabled()


@pytest.mark.usefixtures("skip_hidden_canvas_gpu_sync")
def test_real_queue_reconstruction_and_cancellation(qtbot: QtBot, tmp_path: Path) -> None:
    from image2image_io.volume import open_volume
    from qtextra.typing import TaskState

    from test_serial import add_identity_registration, make_project

    window = ImageElastix3dWindow(None, run_check_version=False, serial_mode=True)
    qtbot.addWidget(window)
    window.registration = make_project(tmp_path)
    add_identity_registration(window.registration, tmp_path / "registered")
    panel = window.serial_panel
    panel.refresh()
    panel._queue("register", tmp_path)
    task = panel.task
    qtbot.waitUntil(lambda: task.state == TaskState.RUNNING, timeout=15000)
    panel.cancel()
    qtbot.waitUntil(lambda: panel.task is None, timeout=15000)
    assert "cancelled" in panel.status.text()
    output_dir = tmp_path / "output with spaces"
    output_dir.mkdir()
    output = output_dir / "volume.ome.zarr"
    panel._queue("reconstruct", output_dir, output)
    qtbot.waitUntil(lambda: panel.task is None, timeout=30000)
    assert output.is_dir(), panel.status.text()
    assert panel.settings.volume_path == str(output)
    assert panel.tabs.currentIndex() == 2
    assert open_volume(output).levels[0].shape == (2, 3, 24, 28)


def test_launcher_serial_tile(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    from image2image.qt.launcher import AppCard, Launcher

    calls = []
    monkeypatch.setattr("image2image.qt._dialog_base.create_new_window", lambda *args: calls.append(args))
    launcher = Launcher(None)
    qtbot.addWidget(launcher)
    card = next(card for card in launcher.findChildren(AppCard) if card.app.title == "Serial Sections")
    card.func()
    assert calls == [("serial",)]
    launcher._ready_timer.stop()


def test_serial_project_reopens_without_renumbering(qtbot: QtBot, tmp_path: Path) -> None:
    from image2image.utils.serial import save_serial_project
    from test_serial import make_project

    project = make_project(tmp_path)
    project.serial.section_numbers["section10.ome"] = 12
    project.images["section10.ome"].keep = False
    path = tmp_path / "reopen.i2wsiprep.json"
    save_serial_project(path, project)
    window = ImageElastix3dWindow(None, run_check_version=False, serial_mode=True, project_dir=path)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.data_model.n_paths == 3, timeout=15000)
    qtbot.waitUntil(lambda: window.table.rowCount() >= 3, timeout=15000)
    assert window.table.rowCount() == 3, list(window.registration.images)
    from image2image_io.readers import get_key

    expected_numbers = {
        get_key(project.images[key].path): number for key, number in project.serial.section_numbers.items()
    }
    assert window.registration.serial.section_numbers == expected_numbers
    assert not window.registration.images[get_key(project.images["section10.ome"].path)].keep
    # Sorting the displayed rows does not alter physical order.
    window.table.sortByColumn(window.TABLE_CONFIG.key)
    assert window.registration.serial.ordered_keys(window.registration, False) == [
        get_key(project.images[key].path) for key in project.serial.ordered_keys(project, False)
    ]


def test_snapshot_and_queue_state(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qtextra.queue.task import Task

    from image2image.qt._serial import QUEUE
    from image2image.utils.serial import load_serial_project
    from test_serial import make_project

    queued = []
    monkeypatch.setattr(QUEUE, "add_task", queued.append)
    window = ImageElastix3dWindow(None, run_check_version=False, serial_mode=True)
    qtbot.addWidget(window)
    window.registration = make_project(tmp_path)
    panel = window.serial_panel
    panel.refresh()
    panel._queue("register", tmp_path)
    task = queued[0]
    assert isinstance(task, Task)
    assert task.commands[0][-4:-2] == ["serial", "register"]
    assert load_serial_project(panel.snapshot).serial.spacing_um == 5
    assert not panel.register_btn.isEnabled()
    assert panel.cancel_btn.isEnabled()
    panel.on_failed(task, "Synthetic processing failure")
    assert panel.register_btn.isEnabled()
    assert "Synthetic processing failure" in panel.status.text()
    panel._queue("register", tmp_path)
    panel.on_cancelled(queued[-1])
    assert "cancelled" in panel.status.text()
    assert not panel.cancel_btn.isEnabled()

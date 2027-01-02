"""Qt controls, native entry points, and asynchronous result ownership."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from click.testing import CliRunner
from pytestqt.qtbot import QtBot
from qtpy.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from qtpy.QtGui import QDragEnterEvent, QDropEvent, QTextDocument, QWheelEvent
from qtpy.QtWidgets import QApplication, QDialog, QInputDialog, QTableWidget, QWidget

import image2image.constants as constants
from image2image.cli import cli
from image2image.models.validation import (
    ImageGeometry,
    LandmarkRepeat,
    MaskCorrespondence,
    ValidationDecoy,
    ValidationImage,
    ValidationLandmark,
    ValidationPair,
    ValidationSession,
    ValidationStudy,
)
from image2image.qt import dialog_validate
from image2image.qt.dialog_validate import ImageValidationWindow
from image2image.utils.validation import (
    analyze_validation_session,
    discover_validation_candidates,
    inspect_validation_image,
    save_validation_session,
    save_validation_study,
)
from test_validation import make_elastix_project, make_validation_session, make_validation_study


@pytest.fixture
def validation_window(qtbot: QtBot, skip_hidden_canvas_gpu_sync: None) -> ImageValidationWindow:
    window = ImageValidationWindow(run_check_version=False)

    def before_close(widget: ImageValidationWindow) -> None:
        widget._dirty = False
        widget._cancel.set()
        qtbot.waitUntil(
            lambda: not widget._workers and not widget._transform_workers and not widget._assist_workers,
            timeout=15000,
        )

    qtbot.addWidget(window, before_close_func=before_close)
    return window


def _drop_paths(window: ImageValidationWindow, paths: list[Path | str]) -> QDropEvent:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    enter = QDragEnterEvent(
        QPoint(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(window, enter)
    assert enter.isAccepted()
    drop = QDropEvent(
        QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(window, drop)
    return drop


def _load_images(window: ImageValidationWindow, monkeypatch: pytest.MonkeyPatch, *paths: Path | str) -> None:
    """Choose image files through the load button, accepting their calibration."""
    monkeypatch.setattr(
        "image2image.qt.dialog_validate.QFileDialog.getOpenFileNames", lambda *_args: ([str(p) for p in paths], "")
    )
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    window.load_btn.click()


def _add_pair(window: ImageValidationWindow, fixed: int, moving: int) -> None:
    """Choose two images by their position in the study and add them as a pair."""
    for combo in window.image_combos:
        combo.setCurrentIndex(-1)
    window._chosen = [None, None]
    window.image_combos[0].setCurrentIndex(fixed)
    window.image_combos[1].setCurrentIndex(moving)
    window.add_pair_btn.click()


def _load_pairs(window: ImageValidationWindow, monkeypatch: pytest.MonkeyPatch, *paths: Path | str) -> None:
    """Load images and add a pair for every two images that are not paired yet, keeping an open pair open."""
    opened = window._pair_id if window.session.moving is not None else None
    _load_images(window, monkeypatch, *paths)
    images = [entry.image for entry in window.study.images]
    paired = [{id(pair.session.fixed), id(pair.session.moving)} for pair in window.study.pairs]
    for fixed, moving in combinations(range(len(images)), 2):
        if {id(images[fixed]), id(images[moving])} not in paired:
            _add_pair(window, fixed, moving)
    window._open_pair(opened or window.study.pairs[0].id)


def _copies(source: Path | str, *names: str) -> list[Path]:
    paths = [Path(source).with_name(f"{name}.ome.tiff") for name in names]
    for path in paths:
        path.write_bytes(Path(source).read_bytes())
    return paths


def _modes(window: ImageValidationWindow) -> list[str]:
    return [window.result_mode.itemData(index) for index in range(window.result_mode.count())]


def _result_tabs(window: ImageValidationWindow) -> list[str]:
    details = window.result_details
    return [details.tabText(index) for index in range(details.count()) if details.isTabVisible(index)]


def _with_masks(session: ValidationSession, tmp_path: Path) -> ValidationSession:
    labels = np.zeros((32, 40), dtype=np.uint8)
    labels[8:24, 8:30] = 1
    for name in ("fixed", "moving"):
        path = tmp_path / f"{name}-labels.tiff"
        tifffile.imwrite(path, labels)
        setattr(session, f"{name}_mask", inspect_validation_image(path, (2, 2)))
    session.mask_pairs = [MaskCorrespondence(name="tissue", fixed_label=1, moving_label=1)]
    return session


def _column(window: ImageValidationWindow, column: int) -> list[str]:
    return [window.pair_table.item(row, column).text() for row in range(window.pair_table.rowCount())]


def _scroll_over(control: QWidget) -> None:
    """Scroll down and up over a focused control, which must leave the wheel events to its page."""
    control.setFocus()
    for step in (-120, 120):
        center = QPointF(control.rect().center())
        event = QWheelEvent(
            center,
            control.mapToGlobal(center),
            QPoint(),
            QPoint(0, step),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(control, event)
        assert not event.isAccepted(), "Qt offers only unaccepted events to the scroll area."


def test_dropped_images_are_paired_only_on_request(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    monkeypatch.setattr(window, "_confirm_calibration", lambda _image: True)
    [other] = _copies(source.moving.path, "other")
    assert _drop_paths(window, [source.fixed.path, source.moving.path, other]).isAccepted()
    assert window.image_table.rowCount() == 3 and window.pair_table.rowCount() == 0
    assert not window.add_pair_btn.isEnabled() and not window.remove_pair_btn.isEnabled()
    window.begin_pair()
    assert not window._adding_pair and "Add an image pair" in window.statusbar.currentMessage()
    _add_pair(window, 0, 1)
    # The middle image is moving in the first pair and fixed in the second.
    _add_pair(window, 1, 2)
    assert _column(window, 0) == ["moving.ome.tiff", "other.ome.tiff"]
    assert _column(window, 1) == ["fixed.ome.tiff", "moving.ome.tiff"]
    assert set(_column(window, 2)) == {"Already aligned"}
    assert Path(window.session.moving.path).name == "other.ome.tiff" and not window.add_pair_btn.isEnabled()
    assert _drop_paths(window, [other]).isAccepted()
    assert window.pair_table.rowCount() == 2 and "already loaded" in window.statusbar.currentMessage()
    assert all(not view.widget.acceptDrops() for view in (*window.views, window.result_view))


@pytest.mark.parametrize("kind", ["registration", ".elastix", ".wsireg", "study"])
def test_drop_native_inputs(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    window = validation_window
    monkeypatch.setattr(window, "_confirm_calibration", lambda _image: True)
    is_project = kind in {".elastix", ".wsireg"}
    if is_project:
        path = make_elastix_project(tmp_path, multiple=True)
        assert path.suffix == ".elastix"
        if kind == ".wsireg":
            path = path.rename(path.with_suffix(kind))
    else:
        session = make_validation_session(tmp_path)
        path = (
            session.candidates[0].path
            if kind == "registration"
            else save_validation_session(tmp_path / "study", session)
        )
    assert _drop_paths(window, [path]).isAccepted()
    assert all(pair.session.fixed and pair.session.moving for pair in window.study.pairs)
    assert _column(window, 2) == ["Registered"] * (2 if is_project else 1)
    if kind == "study":
        assert window._session_path == path and not window._dirty
        assert len(window.session.landmarks) == 2


@pytest.mark.parametrize("kind", ["registrations", "mixed", "studies", "unsupported"])
def test_drop_rejects_invalid_batches(validation_window: ImageValidationWindow, tmp_path: Path, kind: str) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    path = Path(session.candidates[0].path)
    if kind == "registrations":
        paths = [path, path]
    elif kind == "mixed":
        paths = [path, Path(session.moving.path)]
    elif kind == "studies":
        study = save_validation_session(tmp_path / "study", session)
        paths = [study, study]
    else:
        path = tmp_path / "unsupported.txt"
        path.write_text("unsupported")
        paths = [path]
    before = window.study.model_dump()
    assert not _drop_paths(window, paths).isAccepted()
    assert window.study.model_dump() == before
    assert "Drop" in window.statusbar.currentMessage()


def test_drop_study_checks_unsaved_changes_and_busy_state(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    study = save_validation_session(tmp_path / "study", make_validation_session(tmp_path))
    calls = []
    monkeypatch.setattr(window, "open_path", calls.append)
    monkeypatch.setattr(window, "_may_discard", lambda: False)
    window._dirty = True
    assert not _drop_paths(window, [study]).isAccepted()
    assert calls == [] and window._dirty
    monkeypatch.setattr(window, "_may_discard", lambda: True)
    window._workers.append(object())
    try:
        assert not _drop_paths(window, [study]).isAccepted()
        assert calls == []
    finally:
        window._workers.clear()
    assert _drop_paths(window, [study]).isAccepted()
    assert calls == [study]


def test_controls_annotations_and_zoom(validation_window: ImageValidationWindow, tmp_path: Path) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    assert [window.tabs.tabText(i) for i in range(4)] == [
        "Inputs",
        "Landmarks",
        "Region overlap (optional)",
        "Analysis",
    ]
    window.begin_pair()
    window._pair_click(0, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 24, 20)))
    window._pair_click(1, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 28, 23)))
    assert window.session.landmarks[0].fixed == (20, 24)
    assert window.session.landmarks[0].moving == (23, 28)
    np.testing.assert_array_equal(window.point_layers[0].data, [[24, 20]])
    window.landmark_table.item(0, 2).setText("21")
    assert window.session.landmarks[0].fixed == (21, 24)
    window.landmark_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert not window.session.landmarks[0].enabled
    window.point_layers[1].data = np.array([[30, 25]])
    assert window.session.landmarks[0].moving == (25, 30)
    window.views[0].viewer.scene.camera.zoom = 3
    assert window.views[1].viewer.scene.camera.zoom == 3
    window.landmark_table.selectRow(0)
    window.delete_pair()
    assert window.session.landmarks == []
    assert window.point_layers[0].data.shape == (0, 2)


def test_analysis_views_and_invalidation(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(save_validation_session(tmp_path / "session", session))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is not None, window.statusbar.currentMessage()
    assert window.analysis.candidates[0].validation["rms"] == 5
    assert window.export_btn.isEnabled()
    for index in range(window.result_mode.count()):
        window.result_mode.setCurrentIndex(index)
        assert len(window.result_view.viewer.layers) > 0
        assert window.diagnostic_help.toolTip() == constants.DIAGNOSTIC_HELP[window.result_mode.currentData()]
    old_directory = window._result_directory.name
    window.downsample.setValue(2)
    assert window.analysis is None
    assert not window.export_btn.isEnabled()
    assert not Path(old_directory).exists()
    assert not window.result_view.viewer.layers


def test_stale_results_and_cancel(validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(save_validation_session(tmp_path / "session", session))
    with TemporaryDirectory() as directory:
        result = analyze_validation_session(session, directory)
        with TemporaryDirectory() as stale:
            # Input revisions must reject successful but obsolete worker output.
            window.accept_analysis(window._generation - 1, stale, result)
        assert window.analysis is None
    window.start_analysis()
    window.cancel_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is None
    assert not window.export_btn.isEnabled()


def test_mask_controls_and_failed_worker(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    monkeypatch.setattr("image2image.qt.dialog_validate.hp.confirm", lambda *_args: True)
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    for index, name in enumerate(("fixed", "moving")):
        path = tmp_path / f"{name}-mask.tiff"
        tifffile.imwrite(path, np.ones((32, 40), dtype=np.uint8) * (index + 1))
        window.set_mask(index, inspect_validation_image(path, (2, 2)))
    window.tabs.setCurrentIndex(2)
    assert all(view.viewer.layers["Region labels"].visible for view in window.views)
    assert window.session.mask_pairs == []
    window.add_mask_pair()
    window.mask_table.item(0, 2).setText("2")
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis.candidates[0].masks[0]["dice"] == 1
    assert window.analysis.candidates[0].masks[0]["joint_coverage"] == 1
    window.clear_masks()
    assert window.analysis is None
    assert window.session.fixed_mask is None and window.session.moving_mask is None
    assert all("Region labels" not in view.viewer.layers for view in window.views)
    Path(session.candidates[0].path).unlink()
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is None
    assert "Registration missing" in window.statusbar.currentMessage()
    assert window.export_btn.isEnabled()
    assert "Registration missing" in window._failures[window._pair_id]


def test_cli_validate_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "session.i2validate.json"
    path.write_text("{}")
    calls = []
    monkeypatch.setattr("image2image.cli._cli_setup", lambda *args, **kwargs: (10, False))
    monkeypatch.setattr("image2image.main.run", lambda **kwargs: calls.append(kwargs))
    result = CliRunner().invoke(cli, ["-t", "validate", "-p", str(path)])
    assert result.exit_code == 0, result.output
    assert calls[0]["tool"] == "validate"
    assert calls[0]["project_dir"] == str(path)


def test_launcher_validate_tile(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    from image2image.qt.launcher import AppCard, Launcher

    calls = []
    monkeypatch.setattr("image2image.qt._dialog_base.create_new_window", lambda *args: calls.append(args))
    launcher = Launcher(None)
    qtbot.addWidget(launcher)
    card = next(card for card in launcher.findChildren(AppCard) if card.app.title == "Validate")
    card.func()
    launcher._ready_timer.stop()
    assert calls == [("validate",)]


def test_runner_validation_action(qtbot: QtBot, tmp_path: Path) -> None:
    from image2image.qt._runner._card import QtRunnerProjectCard
    from image2image.qt._runner._constants import RunnerProject

    project = RunnerProject(
        "elastix", tmp_path, SimpleNamespace(name="demo", modalities={}, output_dir=tmp_path, project_dir=tmp_path)
    )
    card = QtRunnerProjectCard(project)
    qtbot.addWidget(card)
    assert not card.validate_btn.isEnabled()
    (tmp_path / "registered-project.config.json").write_text("{}")
    card.refresh_actions()
    assert card.validate_btn.isEnabled()
    with qtbot.waitSignal(card.evt_validate) as signal:
        qtbot.mouseClick(card.validate_btn, Qt.MouseButton.LeftButton)
    assert signal.args == [tmp_path]
    card.set_status("Running")
    assert not card.validate_btn.isEnabled()


def test_register_validation_menu(qtbot: QtBot) -> None:
    from image2image.qt.dialog_register import ImageRegistrationWindow

    window = ImageRegistrationWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    menus = [action.menu() for action in window.menubar.actions() if action.menu()]
    assert any(action.text() == "Validate registration..." for menu in menus for action in menu.actions())


def test_native_pyramid_calibration_and_display_state(validation_window: ImageValidationWindow, tmp_path: Path) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    image = window.session.fixed
    image.geometry.spacing, image.geometry.origin = (2, 3), (10, 20)
    window._load_views()
    assert window.native_splitter.orientation() == Qt.Orientation.Vertical
    assert not window.views[0].toolbar.toolbar_right.isHidden()
    layer = window.views[0].viewer.layers["Image"]
    np.testing.assert_array_equal(layer.scale, (3, 2))
    np.testing.assert_array_equal(layer.translate, (20, 10))
    np.testing.assert_array_equal(layer.data, np.arange(32 * 40, dtype=np.uint16).reshape(32, 40))
    layer.gamma, layer.opacity, layer.contrast_limits = 1.7, 0.4, (20, 200)
    generation = window._generation
    window.views[0].viewer.scene.camera.zoom = 2
    reader = window._readers[0]
    window._load_views()
    updated = window.views[0].viewer.layers["Image"]
    assert updated.gamma == 1.7 and updated.opacity == 0.4
    assert updated.contrast_limits == [20, 200]
    assert window._readers[0] is reader
    assert window.views[0].viewer.scene.camera.zoom == 2 and window._generation == generation
    window.begin_pair()
    window._pair_click(0, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 29, 18)))
    window._pair_click(1, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 28, 23)))
    assert window.session.landmarks[-1].fixed == (18, 29)
    assert image.path == window.image_labels[0].toolTip()
    window.views[0].viewer.cursor.position = (0, 29, 18)
    assert window.coordinate_labels[0].text() == "X: 18 um, Y: 29 um"


def test_study_switching_keeps_results_and_invalidates_only_edited_pair(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    study = make_validation_study(tmp_path)
    window.open_path(save_validation_study(tmp_path / "study", study))
    first_reader = window._readers[1]
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert len(window._results) == 2, window.statusbar.currentMessage()
    assert window.analysis.candidates[0].validation["rms"] == 5
    directory = Path(window._result_directory.name)
    window.pair_table.selectRow(1)
    assert window.analysis.candidates[0].validation["rms"] == 10
    assert first_reader.fh is None
    window.downsample.setValue(2)
    assert window.analysis is None and len(window._results) == 1 and directory.exists()
    window.pair_table.selectRow(0)
    assert window.analysis.candidates[0].validation["rms"] == 5
    window.downsample.setValue(2)
    assert not window._results and not directory.exists()


def test_results_without_independent_evidence(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is not None, window.statusbar.currentMessage()
    assert "add held-out landmark" in window.missing_label.text()
    assert window.summary_table.isHidden() and window.summary_title.isHidden()
    assert _modes(window) == ["overlap", "area_change", "signed_jacobian"]
    assert _result_tabs(window) == ["Fitting residuals", "Deformation"]
    assert window.fitting_table.item(0, 1).text() == "3"
    assert window.deformation_table.item(0, 1).text() == "100.0%"
    assert "No segmentation masks supplied" in window.missing_label.text()
    generation = window._generation
    window.views[0].viewer.layers["Image"].gamma = 1.5
    assert window.analysis is not None and window._generation == generation


def test_calibration_confirmation_and_cancellation(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = make_validation_session(tmp_path)
    image = inspect_validation_image(session.fixed.path)
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Rejected)
    assert not validation_window._confirm_calibration(image)
    assert not image.calibration_confirmed
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    assert validation_window._confirm_calibration(image)
    assert image.calibration_confirmed and image.calibration_source == "user"


def test_rgb_pyramid_channel_selection(validation_window: ImageValidationWindow, tmp_path: Path) -> None:
    path = tmp_path / "rgb.ome.tiff"
    pixels = np.zeros((32, 40, 3), dtype=np.uint8)
    pixels[..., 1], pixels[..., 2] = 55, 77
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(pixels, subifds=1, photometric="rgb", metadata={"axes": "YXS"})
        writer.write(pixels[::2, ::2], subfiletype=1, photometric="rgb")
    image = inspect_validation_image(path, (2, 3))
    image.geometry.origin = (10, 20)
    study = ValidationStudy(pairs=[ValidationPair(session=ValidationSession(fixed=image))])
    window = validation_window
    window.open_path(save_validation_study(tmp_path / "rgb-study", study))
    assert window.channels[0].currentText() == "RGB"
    rgb_layer = window.views[0].viewer.layers["Image"]
    assert rgb_layer.rgb and rgb_layer.data[0].shape == (32, 40, 3)
    window.channels[0].setCurrentText("G")
    layer = window.views[0].viewer.layers["Image"]
    assert layer.multiscale and window.channels[0].currentText() == "G"
    assert [level.shape for level in layer.data] == [(32, 40), (16, 20)]
    np.testing.assert_array_equal(layer.data[0].compute(), 55)
    np.testing.assert_array_equal(layer.scale, (3, 2))
    np.testing.assert_array_equal(layer.translate, (20, 10))
    layer.gamma = 1.8
    window.channels[0].setCurrentText("B")
    np.testing.assert_array_equal(window.views[0].viewer.layers["Image"].data[0].compute(), 77)
    window.channels[0].setCurrentText("G")
    assert window.views[0].viewer.layers["Image"].gamma == 1.8
    legacy = window.study.model_dump()
    legacy.pop("images")
    legacy["schema_version"] = "2.2"
    saved_image = legacy["pairs"][0]["session"]["fixed"]
    saved_image.pop("display_channel")
    saved_image.pop("is_rgb")
    saved_image["channel"] = 1
    legacy_path = tmp_path / "legacy-rgb.i2validate.json"
    legacy_path.write_text(json.dumps(legacy))
    window.open_path(legacy_path)
    assert window.channels[0].currentText() == "G" and window.channels[0].count() == 4
    assert not window.views[0].viewer.layers["Image"].rgb and window.session.fixed.display_channel is None


def test_reader_reopens_when_scene_changes_and_cancelled_add_keeps_study(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    reader = window._readers[1]
    window.session.moving.reader_kws = {"scene_index": 0}
    window._load_views()
    assert window._readers[1] is not reader and reader.fh is None
    monkeypatch.setattr("image2image.qt.dialog_validate.QFileDialog.getOpenFileNames", lambda *_args: ([], ""))
    pair_id = window._pair_id
    window.choose_images()
    assert len(window.study.pairs) == 1 and window._pair_id == pair_id


def test_linked_camera_centers_and_image_selection(validation_window: ImageValidationWindow, tmp_path: Path) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    window._reset_native_views()
    fixed, moving = (view.viewer for view in window.views)
    assert fixed.camera.center == moving.camera.center
    fixed.camera.center = (0, 34, 25)
    fixed.camera.zoom = 7
    assert moving.camera.center == fixed.camera.center and moving.camera.zoom == 7
    moving.camera.center = (0, 17, 14)
    assert fixed.camera.center == moving.camera.center
    window.synchronize_zoom.setChecked(False)
    fixed.camera.center = (0, 20, 20)
    assert moving.camera.center != fixed.camera.center
    window.synchronize_zoom.setChecked(True)
    assert moving.camera.center == fixed.camera.center
    assert all(view.viewer.layers.selection.active is view.viewer.layers["Image"] for view in window.views)
    fixed.layers.selection.active = window.point_layers[0]
    assert fixed.layers.selection.active is fixed.layers["Image"]
    window.begin_pair()
    assert all(
        view.viewer.layers.selection.active is point
        for view, point in zip(window.views, window.point_layers, strict=True)
    )
    window._pair_click(0, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 20, 20)))
    window._pair_click(1, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 24, 23)))
    # Adding continues for the next landmark until it is stopped.
    assert window._adding_pair and all(layer.mode == "pan_zoom" for layer in window.point_layers)
    window.cancel_pair()
    assert all(view.viewer.layers.selection.active is view.viewer.layers["Image"] for view in window.views)
    window.edit_landmarks.setChecked(True)
    assert fixed.layers.selection.active is window.point_layers[0]
    window.tabs.setCurrentIndex(0)
    assert fixed.layers.selection.active is fixed.layers["Image"]


def test_landmark_tools_switch_exclusive_modes(validation_window: ImageValidationWindow, tmp_path: Path) -> None:
    window = validation_window
    window.add_btn.click()
    # adding needs both images, so the toolbar falls back to pan/zoom
    assert window.pan_btn.isChecked() and not window._adding_pair
    window.open_path(make_validation_session(tmp_path).candidates[0].path)
    window.add_btn.click()
    assert window._adding_pair and all(layer.mode == "pan_zoom" for layer in window.point_layers)
    window.edit_landmarks.click()
    assert not window._adding_pair and all(layer.mode == "select" for layer in window.point_layers)
    assert all(
        view.viewer.layers.selection.active is point
        for view, point in zip(window.views, window.point_layers, strict=True)
    )
    window.pan_btn.click()
    assert all(view.viewer.layers.selection.active is view.viewer.layers["Image"] for view in window.views)


def test_direct_image_analysis_and_section_controls(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    Path(source.candidates[0].path).unlink()
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path)
    assert window.session.candidates == [] and _column(window, 2) == ["Already aligned"]
    window.begin_pair()
    window._pair_click(0, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 24, 20)))
    window._pair_click(1, None, SimpleNamespace(type="mouse_press", button=1, position=(0, 28, 23)))
    assert _column(window, 3) == ["1"] and _column(window, 4) == [""]
    window.start_analysis()
    assert not window.load_btn.isEnabled() and not window.swap_btn.isEnabled()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.load_btn.isEnabled() and _column(window, 4) == ["Yes"]
    assert window.analysis is not None, window.statusbar.currentMessage()
    assert window.analysis.candidates[0].validation["rms"] == 5
    assert window.summary_table.item(0, 4).text() == "5"
    assert "original registration deformation is unknown" in window.result_detail.text()
    # An identity mapping has neither fitting residuals nor deformation, which is not a missing measurement.
    assert _modes(window) == ["overlap", "validation_errors"] and _result_tabs(window) == ["Landmark residuals"]
    assert "Fitting" not in window.missing_label.text() and "Deformation" not in window.missing_label.text()


def test_geometry_edit_remaps_native_annotations_and_invalidates_shared_results(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.open_path(save_validation_study(tmp_path / "study", make_validation_study(tmp_path)))
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    old_fixed = window.session.fixed.geometry.model_copy()
    original = [pair.session.landmarks[0].fixed for pair in window.study.pairs]
    window.views[0].viewer.layers["Image"].gamma = 1.7

    def confirm(image: ValidationImage, force: bool = False) -> bool:
        image.geometry = ImageGeometry(shape=image.geometry.shape, spacing=(3, 5), origin=(7, 11))
        image.calibration_source, image.calibration_confirmed = "user", True
        return True

    with monkeypatch.context() as patcher:
        patcher.setattr(window, "_confirm_calibration", confirm)
        window.image_table.selectRow(0)
        window.edit_image_btn.click()
    assert not window._results
    assert window.views[0].viewer.layers["Image"].gamma == 1.7
    for pair, coordinates in zip(window.study.pairs, original, strict=True):
        geometry = pair.session.fixed.geometry
        np.testing.assert_allclose(
            pair.session.landmarks[0].fixed, geometry.to_physical(old_fixed.to_pixels(np.asarray(coordinates)))
        )
        assert geometry.spacing == (3, 5) and geometry.origin == (7, 11)
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert len(window._results) == 2 and not window._failures, window.statusbar.currentMessage()


def test_removing_images_lists_and_removes_their_pairs(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.open_path(save_validation_study(tmp_path / "multiple", make_validation_study(tmp_path)))
    paths = [Path(entry.image.path) for entry in window.study.images]
    before = window.study.model_dump()
    prompts = []

    def confirm(_parent: object, message: str) -> bool:
        prompts.append(message)
        return len(prompts) > 1

    monkeypatch.setattr("image2image.qt.dialog_validate.hp.confirm", confirm)
    fixed_reader, moving_reader = window._readers
    window.image_table.selectRow(1)
    window.remove_image_btn.click()
    assert window.study.model_dump() == before
    assert "moving.ome.tiff -> fixed.ome.tiff (2 landmarks)" in prompts[0].replace("&gt;", ">")
    window.remove_image_btn.click()
    assert _column(window, 0) == ["moving-second.ome.tiff"] and len(window.study.images) == 2
    assert window.session.candidates and window._readers[0] is fixed_reader and moving_reader.fh is None
    window.image_table.selectRow(0)
    window.remove_image_btn.click()
    assert window.pair_table.rowCount() == 0 and len(window.study.images) == 1
    assert not window.session.candidates and not window.session.landmarks
    assert None in window._readers and fixed_reader.fh is None
    window.image_table.selectRow(0)
    window.remove_image_btn.click()
    assert window.study.images == [] and window._readers == [None, None] and len(prompts) == 3
    assert all(path.exists() for path in paths)


def test_analysis_layout_help_and_escaped_messages(validation_window: ImageValidationWindow) -> None:
    from qtextra.config import THEMES

    window = validation_window
    THEMES.set_theme_stylesheet(window)
    window.ensurePolished()
    analysis = window.tabs.widget(3)
    for widget in (
        window.run_btn,
        window.run_all_btn,
        window.cancel_btn,
        window.export_btn,
        window.downsample,
        window.grid_label,
    ):
        assert analysis.isAncestorOf(widget)
    layout = analysis.layout()
    controls = window.run_btn.parentWidget().layout()
    buttons = next(
        item.layout()
        for item in (controls.itemAt(i) for i in range(controls.count()))
        if item.layout() is not None and item.layout().indexOf(window.run_btn) >= 0
    )
    assert [buttons.itemAt(i).widget() for i in range(3)] == [window.run_btn, window.run_all_btn, window.cancel_btn]
    assert layout.itemAt(layout.count() - 1).widget() is window.export_btn
    assert not window.report_include_paths.isChecked()
    assert analysis.isAncestorOf(window.report_include_paths)
    landmarks = window.tabs.widget(1).layout()
    csv_controls = landmarks.itemAt(1).layout()
    assert [csv_controls.itemAt(i).widget().text() for i in range(3)] == ["Import CSV...", "Export CSV...", "CSV units"]
    # manual landmark tools live in a mini toolbar directly above the landmark table
    toolbar = landmarks.itemAt(5).widget()
    assert all(toolbar.isAncestorOf(btn) for btn in (window.pan_btn, window.add_btn, window.edit_landmarks))
    assert landmarks.itemAt(6).widget() is window.landmark_table
    window._set_status("Cannot load <sample&1>.tiff\nTry another image.", "Input error")
    # the status bar shows plain text, so markup characters are displayed verbatim
    assert window.statusbar.currentMessage() == "Input error: Cannot load <sample&1>.tiff\nTry another image."


def test_all_elastix_paths_navigation_and_duplicate_import(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    monkeypatch.setattr("image2image.qt.dialog_validate.hp.confirm", lambda *_args: True)
    path = make_elastix_project(tmp_path, multiple=True)
    window.open_path(path)
    statuses = ["Registered", "Registered"]
    assert _column(window, 2) == statuses
    window.open_path(path)
    assert _column(window, 2) == statuses and len(window.study.pairs) == 2
    assert "skipped duplicate" in window.statusbar.currentMessage()
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert len(window._results) == 2 and not window._failures, window.statusbar.currentMessage()
    assert _column(window, 4) == ["Yes", "Yes"]
    first_id = window._pair_id
    window.pair_table.selectRow(1)
    assert window._pair_id != first_id
    assert window.result_candidate.currentData() == window.session.candidates[0].id
    assert window.registration_combo.currentData() == window.session.candidates[0].id
    assert window.analysis is window._results[window._pair_id]
    window.views[1].viewer.layers["Image"].gamma = 1.9
    window.pair_table.selectRow(0)
    assert window._pair_id == first_id
    window.pair_table.selectRow(1)
    assert window.views[1].viewer.layers["Image"].gamma == 1.9
    window.remove_candidate()
    assert not window.session.candidates and window._pair_status() == "aligned"
    assert first_id in window._results and len(window.study.pairs[0].session.candidates) == 1


def test_project_with_several_fixed_images_imports_every_valid_path(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_elastix_project(tmp_path, multiple=True)
    config_path = path / "project.config.json"
    config = json.loads(config_path.read_text())
    [other_fixed] = _copies(tmp_path / "fixed.ome.tiff", "other-fixed")
    config["modalities"]["other-fixed"] = {**config["modalities"]["fixed"], "path": str(other_fixed)}
    config["registration_paths"]["other"] = {"source": "moving", "target": "other-fixed"}
    config["registration_paths"]["missing"] = {"source": "missing", "target": "fixed"}
    config_path.write_text(json.dumps(config))
    transforms = next(path.glob("**/moving_to_fixed_transformations.json"), None)
    if transforms is not None:
        transforms.with_name("moving_to_other-fixed_transformations.json").write_bytes(transforms.read_bytes())
    monkeypatch.setattr(QInputDialog, "getItem", lambda *_args, **_kwargs: pytest.fail("No prompt is expected"))
    window = validation_window
    window.open_path(path)
    registered = [pair for pair in window.study.pairs if pair.session.candidates]
    assert [Path(pair.session.fixed.path).name for pair in registered].count("other-fixed.ome.tiff") == 1
    assert len(registered) == 3 and len(window.study.images) == 4 and window.pair_table.rowCount() == 3
    assert "missing to fixed" in window.statusbar.currentMessage()
    before = window.study.model_dump()
    window.open_path(path)
    assert window.study.model_dump() == before
    assert "skipped duplicate" in window.statusbar.currentMessage()


def test_cancelled_bulk_import_preserves_live_study(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    path = make_elastix_project(tmp_path, multiple=True)
    before, generation = window.study.model_dump(), window._generation
    monkeypatch.setattr(window, "_confirm_calibration", lambda image: "moving-second" not in image.path)
    window.open_path(path)
    assert window.study.model_dump() == before and window._generation == generation
    assert not window._dirty and not window.pair_table.rowCount()


def test_reused_points_need_only_the_other_side(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [third] = _copies(source.moving.path, "third")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, third)
    assert not window.reuse_btn.isEnabled()
    window.begin_pair()
    for fixed, moving in (((20, 24), (23, 28)), ((30, 34), (33, 38)), ((40, 44), (43, 48))):
        _click(window, 0, fixed)
        _click(window, 1, moving)
    first = window.session
    first.landmarks[0].note = "Vessel branch"
    snapshot = first.model_dump()
    window.pair_table.selectRow(1)
    assert not window.session.landmarks and window.reuse_btn.isEnabled()
    window.reuse_points()
    assert "3 point(s) left" in window.statusbar.currentMessage()
    _click(window, 0, (10, 10))  # The shared side is already placed.
    assert not window.session.landmarks
    _click(window, 1, (21, 25))
    window.skip_reused_point()
    _click(window, 1, (41, 45))
    assert [(p.id, p.fixed, p.moving) for p in window.session.landmarks] == [
        (first.landmarks[0].id, (20, 24), (21, 25)),
        (first.landmarks[2].id, (40, 44), (41, 45)),
    ]
    assert window.session.landmarks[0].note == "Vessel branch"
    assert not window._adding_pair and not window._reuse and first.model_dump() == snapshot
    # The remaining point can be continued later, and Esc stops without storing anything.
    window.reuse_points()
    assert "1 point(s) left" in window.statusbar.currentMessage()
    window.cancel_pair()
    assert not window._reuse and len(window.session.landmarks) == 2
    window.undo_stack.undo()
    assert len(window.session.landmarks) == 1


def test_reused_points_can_be_shared_by_the_moving_image(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [third] = _copies(source.moving.path, "third")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, third)
    for row in (0, 1):
        window.pair_table.selectRow(row)
        window.begin_pair()
        _click(window, 0, (20, 24))
        _click(window, 1, (23 + row, 28))
    window.pair_table.selectRow(2)
    options = []

    def choose(_parent: object, _title: str, _label: str, items: list[str], **_kwargs: object) -> tuple[str, bool]:
        options.extend(items)
        return items[1], True

    monkeypatch.setattr(QInputDialog, "getItem", choose)
    window.reuse_points()
    assert len(options) == 2 and "on the moving image" in options[1]
    _click(window, 0, (12, 13))
    assert window.session.landmarks[0].fixed == (12, 13) and window.session.landmarks[0].moving == (24, 28)


def _header_click(table: QTableWidget, column: int, qtbot: QtBot) -> None:
    header = table.horizontalHeader()
    position = QPoint(header.sectionViewportPosition(column) + header.sectionSize(column) // 2, header.height() // 2)
    qtbot.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=position)


def test_image_table_sorts_and_keeps_its_selection(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.show()
    sizes = {"section-10": (32, 40), "section-2": (200, 9), "section-1": (100, 100)}
    for name, shape in sizes.items():
        metadata = {"axes": "YX", "PhysicalSizeX": 2, "PhysicalSizeY": 2}
        tifffile.imwrite(tmp_path / f"{name}.ome.tiff", np.ones(shape, dtype=np.uint8), metadata=metadata)
    _load_images(window, monkeypatch, *(tmp_path / f"{name}.ome.tiff" for name in sizes))
    table = window.image_table

    def names() -> list[str]:
        return [table.item(row, 0).text().split(".")[0] for row in range(table.rowCount())]

    assert names() == list(sizes)  # Loading order until a header is clicked.
    _header_click(table, 0, qtbot)
    assert names() == ["section-1", "section-2", "section-10"]
    table.selectRow(0)
    window.set_image_group("b")
    # Refreshing the table must not move the selection to another image, or the next action would change that one.
    assert [Path(entry.image.path).name for entry in window._selected_images()] == ["section-1.ome.tiff"]
    assert [entry.group for entry in window.study.images] == ["", "", "b"]
    table.selectRow(2)
    window.set_image_group("a")
    assert [entry.group for entry in window.study.images] == ["a", "", "b"]
    _header_click(table, 1, qtbot)
    assert names() == ["section-2", "section-10", "section-1"]
    _header_click(table, 3, qtbot)
    assert names() == ["section-10", "section-2", "section-1"]  # By area: 1280, 1800 and 10000 pixels.
    _header_click(table, 3, qtbot)
    assert names() == ["section-1", "section-2", "section-10"]
    monkeypatch.setattr("image2image.qt.dialog_validate.hp.confirm", lambda *_args: True)
    table.selectRow(0)
    window.remove_image_btn.click()
    assert names() == ["section-2", "section-10"] and not window._selected_images()


def test_pair_table_sorts_by_every_column(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.show()
    source = make_validation_session(tmp_path)
    _load_images(window, monkeypatch, *_copies(source.fixed.path, "a", "b", "c", "d"))
    for fixed, moving in ((3, 0), (1, 2), (2, 1 + 2)):
        _add_pair(window, fixed, moving)
    counts = (2, 10, 0)
    for pair, count in zip(window.study.pairs, counts, strict=True):
        window._open_pair(pair.id)
        window._set_landmarks([ValidationLandmark(fixed=(i, 2), moving=(i, 3)) for i in range(count)], "Add")
    window._failures = {window.study.pairs[2].id: "broken"}
    window._update_pair_progress()
    for column, expected in (
        (0, ["a.ome.tiff", "c.ome.tiff", "d.ome.tiff"]),
        (1, ["b.ome.tiff", "c.ome.tiff", "d.ome.tiff"]),
        (2, ["Already aligned"] * 3),
        (3, ["", "2", "10"]),
        (4, ["", "", "Failed"]),
    ):
        opened = window._pair_id
        _header_click(window.pair_table, column, qtbot)
        assert _column(window, column) == expected
        _header_click(window.pair_table, column, qtbot)
        assert _column(window, column) == expected[::-1]
        row = window.pair_table.currentRow()
        assert window._pair_id == opened == window.pair_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
    # Rows that move while their values change keep opening their own pair.
    _header_click(window.pair_table, 3, qtbot)
    for row in range(3):
        window.pair_table.selectRow(row)
        assert str(len(window.session.landmarks) or "") == window.pair_table.item(row, 3).text()
        name = Path(window.session.moving.path).name
        assert window.pair_table.item(row, 0).text() == name and window.pair_combo.currentText().startswith(name)


def test_chosen_images_change_the_study_only_when_added(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_images(window, monkeypatch, *_copies(source.fixed.path, "a", "b", "c"))
    fixed, moving = window.image_combos
    _add_pair(window, 0, 1)
    session, readers = window.session, list(window._readers)
    # The image of one card cannot be chosen in the other.
    assert not moving.model().item(0).isEnabled() and not fixed.model().item(1).isEnabled()
    moving.setCurrentIndex(2)
    assert window.add_pair_btn.isEnabled() and window.image_labels[1].toolTip().endswith("c.ome.tiff")
    assert window.session is session and window._readers == readers and window.pair_table.rowCount() == 1
    # Other changes to the study keep the choice.
    _load_images(window, monkeypatch, *_copies(source.fixed.path, "d"))
    assert moving.currentIndex() == 2 and session.moving is window.study.images[1].image
    window.add_pair_btn.click()
    assert window.pair_table.rowCount() == 2 and window.session.moving is window.study.images[2].image
    # Opening a listed pair shows its images again.
    window.pair_table.selectRow(0)
    assert (fixed.currentIndex(), moving.currentIndex()) == (0, 1)


def test_removing_a_pair_asks_before_losing_annotations(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [other] = _copies(source.moving.path, "other")
    _load_images(window, monkeypatch, source.fixed.path, source.moving.path, other)
    _add_pair(window, 0, 1)
    window._set_landmarks(source.landmarks, "Add")
    _add_pair(window, 0, 2)
    prompts, answers = [], [False, True]
    monkeypatch.setattr(
        "image2image.qt.dialog_validate.hp.confirm", lambda _parent, text: prompts.append(text) or answers.pop(0)
    )
    window.remove_pair_btn.click()
    assert _column(window, 0) == ["moving.ome.tiff"] and not prompts  # Nothing was lost, so nothing was asked.
    window.max_grid.setValue(8.0)
    window.remove_pair_btn.click()
    assert len(window.session.landmarks) == 2 and len(prompts) == 1
    window.remove_pair_btn.click()
    assert window.pair_table.rowCount() == 0 and len(window.study.images) == 3 and not window.session.landmarks
    assert window.undo_stack.count() == 0 and window._readers == [None, None]
    _add_pair(window, 0, 1)
    assert window.session.max_pixels == 8_000_000 and not window.session.landmarks


def test_tabs_offer_only_the_pairs_they_can_use(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_images(window, monkeypatch, *_copies(source.fixed.path, "a", "b", "c", "d", "e"))
    for moving in range(1, 4):
        _add_pair(window, 0, moving)
    first, second, third = (pair.id for pair in window.study.pairs)
    window._open_pair(first)
    window._set_landmarks(source.landmarks, "Add")

    def offered() -> list[str]:
        return [window.pair_combo.itemData(index) for index in range(window.pair_combo.count())]

    window.tabs.setCurrentIndex(1)
    assert offered() == [first, second, third]  # Every pair the user added, and no other combination.
    for index in (2, 3):
        window.tabs.setCurrentIndex(index)
        assert offered() == [first]
        assert not window.next_pair_btn.isEnabled() and not window.previous_pair_btn.isEnabled()
    # The open pair is offered even without evidence, so that it can receive a mask or be analyzed.
    window._open_pair(third)
    assert offered() == [first, third] and window.pair_combo.currentData() == third
    window.add_mask_pair()
    window._open_pair(first)
    assert offered() == [first, third]
    window._failures = {second: "broken"}
    window._update_pair_progress()
    assert offered() == [first, second, third]


def test_tab_contents_share_their_margins(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    from qtextra.config import THEMES

    window = validation_window
    # Styled as in the app. The native macOS style adds margins of its own.
    THEMES.set_theme_stylesheet(window)
    window.show()
    window.open_path(save_validation_session(tmp_path / "session", make_validation_session(tmp_path)))
    edges = []
    for index in (1, 2, 3):
        window.tabs.setCurrentIndex(index)
        qtbot.waitUntil(window.pair_bar.isVisible)
        page = window.tabs.widget(index)
        QApplication.processEvents()
        bar = window.pair_bar
        corner = bar.mapTo(page, QPoint(0, 0))
        edges.append((corner.x(), corner.y(), page.width() - corner.x() - bar.width()))
        margins = page.layout().contentsMargins()
        assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (4, 4, 4, 4)
        assert page.layout().spacing() == 4
    assert len(set(edges)) == 1
    line = window.run_btn.parentWidget()
    # Qt keeps one pixel around the contents of a styled scroll area.
    assert line.mapTo(window.tabs.widget(3), QPoint(0, 0)).x() - edges[0][0] in (0, 1)


def test_analysis_grid_spacing_is_rounded_for_display(validation_window: ImageValidationWindow, tmp_path: Path) -> None:
    window = validation_window
    window.open_path(save_validation_session(tmp_path / "session", make_validation_session(tmp_path)))
    window.session.fixed.geometry.spacing = (0.65, 0.65)
    window.downsample.setValue(9)
    assert 0.65 * 9 != 5.85  # The source of the surplus digits.
    assert "spacing XY 5.85 x 5.85 um" in window.grid_label.text(), window.grid_label.text()
    assert window.session.fixed.geometry.spacing == (0.65, 0.65)


def test_swap_moves_annotations_and_clears_results(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path)
    window.begin_pair()
    _click(window, 0, (20, 24))
    _click(window, 1, (23, 28))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is not None, window.statusbar.currentMessage()
    before = window.session.model_dump()
    window.swap_btn.click()
    assert window.session.landmarks[0].fixed == (23, 28) and window.analysis is None and not window._results
    assert _column(window, 0) == ["fixed.ome.tiff"]
    np.testing.assert_array_equal(window.point_layers[0].data, [[28, 23]])
    window.swap_btn.click()
    assert window.session.model_dump() == before


@pytest.mark.parametrize("registered", [False, True])
def test_registration_import_meets_a_pair_in_the_opposite_direction(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    path = source.candidates[0].path
    if registered:
        window.open_path(path)
        assert not window.swap_btn.isEnabled()
        fixed = window.session.fixed
        _add_pair(window, 1, 0)
        assert "opposite direction" in window.statusbar.currentMessage()
        assert window.session.fixed is fixed and len(window.study.pairs) == 1
        return
    _load_pairs(window, monkeypatch, source.moving.path, source.fixed.path)
    window.begin_pair()
    _click(window, 0, (23, 28))
    _click(window, 1, (20, 24))
    pair_id = window._pair_id
    window.open_path(path)
    assert window._pair_id == pair_id and _column(window, 2) == ["Registered"]
    assert "exchanged in 1 pair" in window.statusbar.currentMessage()
    assert Path(window.session.fixed.path).name == "fixed.ome.tiff"
    assert window.session.landmarks[0].fixed == (20, 24) and window.session.landmarks[0].moving == (23, 28)


def test_adding_a_pair_in_reverse_opens_it_in_its_existing_direction(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_images(window, monkeypatch, *_copies(source.fixed.path, "a", "b", "c"))
    _add_pair(window, 1, 2)
    window.begin_pair()
    _click(window, 0, (20, 24))
    _click(window, 1, (23, 28))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    pair_id = window._pair_id
    assert list(window._results) == [pair_id], window.statusbar.currentMessage()
    _add_pair(window, 0, 1)
    _add_pair(window, 2, 1)
    assert window._pair_id == pair_id and window.session.fixed is window.study.images[1].image
    assert window.session.landmarks[0].fixed == (20, 24) and len(window.study.pairs) == 2
    assert window.analysis is not None and window.undo_stack.count() == 1
    assert "Use Swap" in window.statusbar.currentMessage()
    assert [combo.currentIndex() for combo in window.image_combos] == [1, 2]


def test_import_drops_results_of_pairs_it_shows_to_be_unaligned(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [other] = _copies(source.moving.path, "other")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, other)
    for row in range(3):
        window.pair_table.selectRow(row)
        window.start_analysis()
        qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert _column(window, 4) == ["Yes"] * 3, window.statusbar.currentMessage()
    window.open_path(source.candidates[0].path)
    assert _column(window, 2) == ["Registered", "Already aligned", "No registration"]
    assert _column(window, 4) == ["", "Yes", ""] and len(window._results) == 1


def test_analyzed_column_follows_invalidated_results(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    window.open_path(save_validation_study(tmp_path / "study", make_validation_study(tmp_path)))

    def analyze() -> None:
        window.start_analysis_all()
        qtbot.waitUntil(lambda: not window._workers, timeout=30000)
        assert _column(window, 4) == ["Yes", "Yes"], window.statusbar.currentMessage()

    analyze()
    window.max_grid.setValue(8.0)
    assert _column(window, 4) == ["", ""]
    analyze()
    window.add_mask_pair()
    assert sorted(_column(window, 4)) == ["", "Yes"]
    window.delete_mask_pair()
    analyze()
    # An undo step of a pair that is not open also updates its row.
    window._set_landmarks(window.session.landmarks[:1], "Delete landmark")
    window.pair_table.selectRow(1)
    analyze()
    window.undo_stack.undo()
    assert _column(window, 3) == ["2", "2"] and _column(window, 4) == ["", "Yes"]


def test_registrations_in_both_directions_are_separate_pairs(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    path = Path(source.candidates[0].path)
    config = json.loads(path.read_text())
    for name in ("paths", "points_yx_px"):
        config[f"fixed_{name}"], config[f"moving_{name}"] = config[f"moving_{name}"], config[f"fixed_{name}"]
    reverse = path.with_name("reverse.i2r.json")
    reverse.write_text(json.dumps(config))
    window.open_path(path)
    window.open_path(reverse)
    assert _column(window, 0) == ["moving.ome.tiff", "fixed.ome.tiff"]
    assert _column(window, 2) == ["Registered", "Registered"]
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert len(window._results) == 2 and not window._failures, window.statusbar.currentMessage()


@pytest.mark.parametrize("change", ["undo", "decoys"])
def test_changing_another_pair_discards_a_running_analysis(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, change: str
) -> None:
    window = validation_window
    window.open_path(save_validation_study(tmp_path / "study", make_validation_study(tmp_path)))
    if change == "undo":
        window._set_landmarks(window.session.landmarks[:1], "Delete landmark")
        window.pair_table.selectRow(1)
        window.start_analysis_all()
        window.undo_stack.undo()
    else:
        window._trials.start_decoys(2)
        _click(window, 1, (10, 10))
        window.start_analysis_all()
        window.pair_table.selectRow(1)  # stores the completed trial in the first pair
        assert window.study.pairs[0].session.decoys
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert not window._results and _column(window, 4) == ["", ""]


def test_unregistered_pairs_are_blocked_until_confirmed_as_aligned(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    window.open_path(make_elastix_project(tmp_path, multiple=True))
    moving = [i for i, entry in enumerate(window.study.images) if "moving" in entry.image.path]
    _add_pair(window, *moving)
    assert window._pair_status() == "unregistered" and "No registration" in window.evidence_label.text()
    assert window.registration_combo.currentText() == "None" and window._transform_key() is None
    window.start_analysis()
    assert not window._workers and "Compare as aligned" in window.statusbar.currentMessage()
    window.align_btn.click()
    assert _column(window, 2) == ["Registered", "Registered", "Already aligned"]
    path = save_validation_study(tmp_path / "aligned", window.study)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is not None, window.statusbar.currentMessage()
    window._dirty = False
    window.open_path(path)
    assert "Already aligned" in _column(window, 2)


def test_mask_is_offered_to_pairs_sharing_its_image(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [third] = _copies(source.moving.path, "third")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, third)
    prompts = []
    monkeypatch.setattr(
        "image2image.qt.dialog_validate.hp.confirm", lambda _parent, message: prompts.append(message) or True
    )
    path = tmp_path / "mask.tiff"
    tifffile.imwrite(path, np.ones((32, 40), dtype=np.uint8))
    window.set_mask(1, inspect_validation_image(path, (2, 2)))
    first, second, third_pair = (pair.session for pair in window.study.pairs)
    assert len(prompts) == 1 and "moving.ome.tiff" in prompts[0]
    assert first.moving_mask is not None and third_pair.fixed_mask is not None
    assert second.fixed_mask is None and second.moving_mask is None and third_pair.moving_mask is None


def test_shared_mask_initializes_label_pairs_of_every_pair(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [third] = _copies(source.moving.path, "third")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, third)
    monkeypatch.setattr("image2image.qt.dialog_validate.hp.confirm", lambda *_args: True)
    masks = []
    for name, labels in (("one", (1, 2)), ("two", (2, 3)), ("three", (3, 4))):
        array = np.full((32, 40), labels[0], dtype=np.uint8)
        array[:, 20:] = labels[1]
        tifffile.imwrite(tmp_path / f"{name}.tiff", array)
        masks.append(inspect_validation_image(tmp_path / f"{name}.tiff", (2, 2)))
    window.pair_table.selectRow(1)  # third -> fixed
    window.set_mask(1, masks[0])
    window.pair_table.selectRow(0)  # moving -> fixed
    window.set_mask(0, masks[1])
    second = window.study.pairs[1].session
    assert [(p.fixed_label, p.moving_label) for p in second.mask_pairs] == [(2, 2)]
    # Labels that belonged to the replaced mask are not kept.
    window.set_mask(0, masks[2])
    assert second.mask_pairs == []


def test_rgb_display_during_analysis_keeps_measurements_and_native_background(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    source = make_validation_session(tmp_path)
    path = tmp_path / "histology.ome.tiff"
    pixels = np.broadcast_to(np.array([11, 77, 203], dtype=np.uint8), (32, 40, 3)).copy()
    tifffile.imwrite(path, pixels, photometric="rgb", metadata={"axes": "YXS"})
    [copy] = _copies(path, "histology-second")
    source.fixed, source.moving = (inspect_validation_image(name, (2, 3)) for name in (path, copy))
    source.candidates = []
    window = validation_window
    window.open_path(save_validation_session(tmp_path / "rgb-analysis", source))
    qtbot.wait(30)
    reader = window._readers[0]
    window.views[0].viewer.scene.camera.center = (0, 30, 22)
    window.views[0].viewer.scene.camera.zoom = 2.5
    window.views[0].viewer.layers["Image"].gamma = 1.4
    window.start_analysis_all()
    generation = window._generation
    window.channels[0].setCurrentText("G")
    assert window._generation == generation and not window._cancel.is_set()
    assert window._readers[0] is reader and window.session.fixed.channel == 0
    assert window.views[0].viewer.scene.camera.zoom == 2.5
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis is not None
    # With no registration, both supplied landmarks are eligible: errors are 5 um and 0 um.
    assert window.analysis.candidates[0].validation["rms"] == pytest.approx(5 / np.sqrt(2))
    window.result_mode.setCurrentIndex(1)
    assert window.result_view.viewer.layers["Native moving"].rgb
    result, map_path = window.analysis, window.analysis.candidates[0].map_path
    window.channels[1].setCurrentText("B")
    assert not window.result_view.viewer.layers["Native moving"].rgb
    assert window.analysis is result and map_path.exists() and window.export_btn.isEnabled()
    window.channels[0].setCurrentText("RGB")
    assert window.views[0].viewer.layers["Image"].gamma == 1.4
    assert window.views[0].viewer.layers.selection.active.name == "Image"


def test_validation_error_legend_labels_and_shared_color_scale(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    session = make_validation_session(tmp_path)
    session.landmarks.append(ValidationLandmark(id="zero-error", fixed=(30, 35), moving=(30, 35)))
    translated = tmp_path / "translated.i2r.json"
    definition = json.loads(Path(session.candidates[0].path).read_text())
    definition["matrix_yx_px"][0][2] = 6
    translated.write_text(json.dumps(definition))
    session.candidates.append(discover_validation_candidates(translated)[0][0])
    window = validation_window
    window.open_path(save_validation_session(tmp_path / "legend", session))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    window.result_mode.setCurrentIndex(1)
    assert not window.validation_legend.isHidden() and not window.result_candidate.isHidden()
    summary = window.validation_summary.text()
    assert "2/2 eligible landmarks evaluated" in summary and "3 supplied, 1 excluded" in summary
    assert "Mean: 2.5 um" in summary and "Max: 5 um" in summary
    layer = window.result_view.viewer.layers["Validation error (um)"]
    assert layer.face_colorbar.visible and layer.face_colorbar.position == "top_right"
    maximum = max(
        point["error_um"]
        for result in window.analysis.candidates
        for point in result.landmarks
        if point["error_um"] is not None
    )
    assert layer.face_contrast_limits == (0, maximum)
    assert list(layer.features["landmark_id"]) == ["independent", "zero-error"]
    assert list(layer.text.values) == ["independent: 5 um", "zero-error: 0 um"]
    vectors = window.result_view.viewer.layers["Residual G(fixed)-moving"]
    assert vectors.vector_style == "arrow" and vectors.length == 1
    assert vectors.blending == "translucent_no_depth"
    np.testing.assert_array_equal(vectors.data[0, 0] + vectors.data[0, 1], [24, 20])
    analysis, generation = window.analysis, window._generation
    window.error_labels.setChecked(False)
    assert not layer.text.visible and window.analysis is analysis and window._generation == generation
    window.result_candidate.setCurrentIndex(1)
    layer = window.result_view.viewer.layers["Validation error (um)"]
    assert not layer.text.visible and layer.face_contrast_limits == (0, maximum)
    window.result_mode.setCurrentIndex(0)
    assert window.validation_legend.isHidden()
    assert "Validation error (um)" not in window.result_view.viewer.layers
    window.result_mode.setCurrentIndex(1)
    window.downsample.setValue(2)
    assert window.validation_legend.isHidden() and not window.validation_summary.text()


@pytest.mark.parametrize("evidence", ["missing", "fitting", "disabled"])
def test_missing_landmark_accuracy_is_explained_and_not_offered(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, evidence: str
) -> None:
    session = make_validation_session(tmp_path)
    if evidence == "missing":
        session.landmarks = []
    elif evidence == "fitting":
        session.landmarks = session.landmarks[1:]
    else:
        session.landmarks = session.landmarks[:1]
        session.landmarks[0].enabled = False
        session.landmarks[0].note = "Excluded <sample&1>"
    window = validation_window
    window.open_path(save_validation_session(tmp_path / "unavailable-legend", session))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert "validation_errors" not in _modes(window) and window.validation_legend.isHidden()
    assert ("Landmark residuals" in _result_tabs(window)) == (evidence != "missing")
    expected = {
        "missing": "add held-out landmark pairs",
        "fitting": "Reuses a known fitting landmark",
        "disabled": "Excluded &lt;sample&amp;1&gt;",
    }
    assert expected[evidence] in window.missing_label.text()


def test_validation_zero_errors_have_real_values_and_visible_color_scale(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    session = make_validation_session(tmp_path)
    session.landmarks[0].moving = session.landmarks[0].fixed
    window = validation_window
    window.open_path(save_validation_session(tmp_path / "zero-legend", session))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    window.result_mode.setCurrentIndex(1)
    layer = window.result_view.viewer.layers["Validation error (um)"]
    assert layer.face_colorbar.visible and layer.face_contrast_limits == (0, 1)
    assert "Mean: 0 um" in window.validation_summary.text()
    assert "All measured errors are zero" in window.result_detail.text()
    assert list(layer.text.values) == ["independent: 0 um"]


def test_load_button_accepts_multiple_and_additional_images(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    second, third = _copies(source.moving.path, "second", "third")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path)
    readers, session = list(window._readers), window.session
    _load_images(window, monkeypatch, second, third)
    assert len(window.study.images) == 4 and len(window.study.pairs) == window.pair_table.rowCount() == 1
    assert window.session is session and window._readers == readers
    previous = list(window.study.pairs)
    _load_images(window, monkeypatch, second)
    assert all(a is b for a, b in zip(window.study.pairs, previous, strict=True))


def test_loading_images_preserves_annotated_pairs_and_results(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.open_path(save_validation_study(tmp_path / "load-pairs", make_validation_study(tmp_path)))
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    sessions = [pair.session for pair in window.study.pairs]
    snapshots = [session.model_dump() for session in sessions]
    results = dict(window._results)
    assert len(results) == 2
    [third] = _copies(sessions[0].moving.path, "moving-third")
    _load_pairs(window, monkeypatch, third)
    assert len(window.study.pairs) == 6
    assert all(window.study.pairs[i].session is session for i, session in enumerate(sessions))
    assert [session.model_dump() for session in sessions] == snapshots
    assert window._results == results and window.analysis is results[window._pair_id]


def test_cancelled_batch_leaves_existing_pairs_and_readers_unchanged(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    before, generation, readers = window.study.model_dump(), window._generation, list(window._readers)
    monkeypatch.setattr(window, "_confirm_calibration", lambda image: Path(image.path).name == "fixed.ome.tiff")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path)
    assert window.study.model_dump() == before and window._generation == generation and not window._dirty
    assert window._readers == readers


def test_analysis_measurement_tables_fill_their_panels(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    session = _with_masks(make_validation_session(tmp_path), tmp_path)
    window.open_path(save_validation_session(tmp_path / "session", session))
    window.show()
    window.resize(1600, 1000)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    details = window.result_details
    for index, table in enumerate(
        (window.error_table, window.fitting_table, window.overlap_table, window.deformation_table)
    ):
        assert details.isTabVisible(index)
        details.setCurrentIndex(index)
        qtbot.waitUntil(lambda table=table: table.isVisible() and table.height() > 100)
        panel = table.parentWidget()
        assert table.height() >= panel.contentsRect().height() - 2
        assert table.width() >= panel.contentsRect().width() - 45
    height = window.deformation_table.height()
    window.resize(1600, 1700)
    qtbot.waitUntil(lambda: window.deformation_table.height() > height + 100)


def test_results_appear_only_with_measurements(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    session = _with_masks(make_validation_session(tmp_path), tmp_path)
    results = (window.summary_table, window.result_mode, window.result_details)
    window.tabs.setCurrentIndex(3)
    assert all(widget.isHidden() for widget in (*results, window.missing_label))
    assert window.view_stack.currentIndex() == 0  # The images, not an empty result viewer.
    window.open_path(save_validation_session(tmp_path / "session", session))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert not any(widget.isHidden() for widget in (*results, window.missing_label))
    assert window.view_stack.currentIndex() == 1 and window.result_candidate.isHidden()  # Only one registration.
    assert _modes(window) == ["overlap", "validation_errors", "mask_disagreement", "area_change", "signed_jacobian"]
    assert _result_tabs(window) == ["Landmark residuals", "Fitting residuals", "Region overlap", "Deformation"]
    hidden = [window.summary_table.isColumnHidden(column) for column in range(window.summary_table.columnCount())]
    assert hidden == [False] * 7 + [True] * 2
    missing = window.missing_label.text()
    assert all(name in missing for name in ("Residual shift map", "Automatic landmarks", "Direction bias"))
    assert "Region overlap" not in missing and "Deformation" not in missing
    window.tabs.setCurrentIndex(0)
    assert window.view_stack.currentIndex() == 0
    window.tabs.setCurrentIndex(3)
    window.downsample.setValue(2)
    assert all(widget.isHidden() for widget in (*results, window.missing_label))
    assert window.view_stack.currentIndex() == 0


def test_empty_tables_are_replaced_by_messages(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    tables = (window.image_table, window.pair_table, window.landmark_table, window.mask_table)
    assert all(table.isHidden() for table in tables) and not window.pair_message.isHidden()
    _load_images(window, monkeypatch, source.fixed.path)
    assert not window.image_table.isHidden() and window.pair_table.isHidden()
    assert "at least two images" in window.pair_message.text()
    _load_images(window, monkeypatch, source.moving.path)
    assert window.pair_table.isHidden() and "use Add pair" in window.pair_message.text()
    _add_pair(window, 0, 1)
    assert not window.pair_table.isHidden() and window.pair_message.isHidden()
    window.add_mask_pair()
    assert not window.mask_table.isHidden()
    window.mask_table.selectRow(0)
    window.delete_mask_pair()
    assert window.mask_table.isHidden()
    window._set_landmarks(source.landmarks, "Add")
    assert not window.landmark_table.isHidden()
    window.undo_stack.undo()
    assert window.landmark_table.isHidden()
    window.remove_pair_btn.click()
    assert window.pair_table.isHidden() and window.pair_bar.isHidden()


def test_pair_picker_switches_results_in_every_tab(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.show()
    source = make_validation_session(tmp_path)
    assert window.pair_bar.isHidden()
    [other] = _copies(source.moving.path, "other")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, other)
    combo = window.pair_combo
    assert combo.count() == window.pair_table.rowCount() == 3 and combo.currentIndex() == 0
    assert not window.previous_pair_btn.isEnabled() and window.next_pair_btn.isEnabled()
    window._set_landmarks(source.landmarks[:1], "Add")
    for index in (1, 2, 3):
        window.tabs.setCurrentIndex(index)
        assert window.tabs.widget(index).isAncestorOf(window.pair_bar)
        qtbot.waitUntil(window.pair_bar.isVisible)
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert [combo.itemText(index) for index in range(combo.count())] == ["moving.ome.tiff -> fixed.ome.tiff (analyzed)"]
    assert _column(window, 4) == ["Yes", "", ""]
    first = window.analysis
    window._open_pair(window.study.pairs[1].id)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    second = window.analysis
    combo.setCurrentIndex(0)
    assert window.analysis is first
    window.next_pair_btn.click()
    assert combo.currentIndex() == 1 and window._pair_id == combo.currentData()
    assert window.pair_table.currentRow() == 1 and window.previous_pair_btn.isEnabled()
    assert window.tabs.currentIndex() == 3 and window.analysis is second
    assert second is not None and second is not first
    window.result_mode.setCurrentIndex(window.result_mode.findData("overlap"))
    combo.setCurrentIndex(0)
    assert window.analysis is first
    window.result_mode.setCurrentIndex(window.result_mode.findData("validation_errors"))
    # The preferred image returns after a pair that does not offer it.
    combo.setCurrentIndex(1)
    assert window.analysis is second and window.result_mode.currentData() == "overlap"
    combo.setCurrentIndex(0)
    assert window.result_mode.currentData() == "validation_errors"
    assert "Validation error (um)" in window.result_view.viewer.layers


def test_analyze_all_opens_a_measured_pair_when_the_selected_one_was_skipped(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [other] = _copies(source.fixed.path, "other")
    window.open_path(source.candidates[0].path)
    _load_pairs(window, monkeypatch, other)
    registered = window._pair_id
    window.pair_combo.setCurrentIndex(window.pair_combo.count() - 1)
    assert window._pair_id != registered
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window._pair_id == registered and window.analysis is not None
    assert window.pair_combo.currentData() == registered and window.view_stack.currentIndex() == 1


def test_scrolling_over_analysis_controls_keeps_settings_and_results(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.show()
    source = make_validation_session(tmp_path)
    [other] = _copies(source.moving.path, "other")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, other)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    pair_id = window._pair_id
    assert pair_id in window._results
    controls = (window.downsample, window.max_grid, window.auto_tile, window.matcher_jitter)
    combos = (window.pair_combo, window.result_candidate, window.result_mode, window.direction_source)
    before = [box.value() for box in controls], [combo.currentIndex() for combo in combos]
    for control in (*controls, *combos):
        _scroll_over(control)
    assert ([box.value() for box in controls], [combo.currentIndex() for combo in combos]) == before
    assert window._pair_id == pair_id and pair_id in window._results


def test_scrolling_over_input_choices_keeps_the_pair(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    window.show()
    source = make_validation_session(tmp_path)
    [other] = _copies(source.moving.path, "other")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, other)
    window.pair_combo.setCurrentIndex(1)
    combos = (*window.image_combos, *window.channels, window.registration_combo)
    pair_id, before = window._pair_id, [combo.currentIndex() for combo in combos]
    for combo in combos:
        _scroll_over(combo)
    assert window._pair_id == pair_id and [combo.currentIndex() for combo in combos] == before
    assert len(window.study.pairs) == 3


@pytest.mark.parametrize("fails", [False, True])
def test_pair_list_shows_an_outcome_that_arrives_while_another_pair_is_open(
    validation_window: ImageValidationWindow,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [other] = _copies(source.moving.path, "other")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, other)
    if fails:

        def fail(*_args: object, **_kwargs: object) -> None:
            raise ValueError("broken")

        monkeypatch.setattr("image2image.qt.dialog_validate.analyze_validation_session", fail)
    window.start_analysis()
    window.pair_combo.setCurrentIndex(1)
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.pair_combo.currentIndex() == 1 and window.analysis is None
    assert _column(window, 4) == ["Failed" if fails else "Yes", "", ""]
    assert window.pair_combo.itemText(0).endswith("(failed)" if fails else "(analyzed)")


def test_long_pair_names_are_shown_in_full_below_the_picker(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path)
    assert window.pair_label.isVisibleTo(window.pair_bar) == (len(window.pair_combo.currentText()) > 40)
    names = [f"SAMPLE-01-SECTION-02-{name}_registered" for name in ("AF-before", "PAS-after", "CODEX-cycle01")]
    _load_pairs(window, monkeypatch, *_copies(source.moving.path, *names))
    shown = set()
    for index in range(window.pair_combo.count()):
        window.pair_combo.setCurrentIndex(index)
        assert window.pair_label.text().replace("\n", " ") == window.pair_combo.currentText()
        if window.pair_combo.currentText().count("SAMPLE") == 2:
            assert window.pair_label.isVisibleTo(window.pair_bar)
        shown.add(window.pair_label.text())
    assert len(shown) == window.pair_combo.count() == 10


def test_pair_progress_reads_the_study_once(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, *_copies(source.moving.path, "a", "b"))
    calls = []
    for name in ("study_image_labels", "registered_moving_keys"):
        function = getattr(dialog_validate, name)
        monkeypatch.setattr(
            dialog_validate, name, lambda study, name=name, function=function: calls.append(name) or function(study)
        )
    window._update_pair_progress()
    assert window.pair_table.rowCount() == 6 and sorted(calls) == ["registered_moving_keys", "study_image_labels"]


def test_measured_zero_shift_is_shown(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    pixels = np.random.default_rng(0).integers(0, 60000, (256, 256), dtype=np.uint16)
    for name in ("first", "second"):
        tifffile.imwrite(
            tmp_path / f"{name}.ome.tiff",
            pixels,
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 2, "PhysicalSizeY": 2},
        )
    _load_pairs(window, monkeypatch, tmp_path / "first.ome.tiff", tmp_path / "second.ome.tiff")
    window.auto_residual_map.setChecked(True)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    assert window.analysis.candidates[0].residual_map["median"] == 0
    table = window.automatic_table
    shown = {table.item(row, 0).text(): table.item(row, 1).text() for row in range(table.rowCount())}
    assert shown["Median (um)"] == shown["Max (um)"] == "0"
    assert table.isColumnHidden(2)


def test_click_precision_is_shown_without_landmarks(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    session.landmarks = []
    session.decoys = [
        ValidationDecoy(image=image, point=(20, 20), offset=(1, 1), clicked=(21 + shift, 21 - shift))
        for image in ("fixed", "moving")
        for shift in np.linspace(-1, 1, 10)
    ]
    window.open_path(save_validation_session(tmp_path / "session", session))
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    table = window.localization_table
    shown = {table.item(row, 0).text(): table.item(row, 1).text() for row in range(table.rowCount())}
    assert "Localization" in _result_tabs(window)
    assert shown["Fixed click SD XY (um)"] and shown["Moving click SD XY (um)"]
    assert "Residuals with a noise estimate" not in shown
    assert not table.isColumnHidden(1) and table.isColumnHidden(2)


def test_validation_fonts_are_consistent_and_follow_theme_changes(
    validation_window: ImageValidationWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtextra.config import THEMES

    window = validation_window
    THEMES.set_theme_stylesheet(window)
    window.ensurePolished()
    widgets = [
        window.result_detail,
        window.validation_summary,
        window.grid_label,
        window.image_labels[0],
        window.channels[0],
        window.units,
        window.run_all_btn,
        window.summary_table,
        window.summary_table.horizontalHeader(),
        window.landmark_table,
        window.pair_table,
        window.image_table,
    ]
    size = max(11, THEMES.get_font_size())
    assert all(widget.font().pointSize() == size for widget in widgets)
    assert window.tabs.tabBar().elideMode() == Qt.TextElideMode.ElideNone
    assert all(view.viewer.canvas.overlays.scale_bar.font_size == size for view in window.views)
    assert not window.result_detail.styleSheet()
    generation = window._generation
    monkeypatch.setattr(THEMES, "get_font_size", lambda: size + 2)
    THEMES.evt_theme_changed.emit()
    window.ensurePolished()
    assert all(widget.font().pointSize() == size + 2 for widget in widgets)
    assert window._generation == generation


def test_validation_help_uses_readable_rich_text_sections(qapp: QApplication) -> None:
    import image2image.constants as constants

    messages = [
        constants.LANDMARK_HELP,
        constants.FITTING_HELP,
        constants.OVERLAP_HELP,
        constants.DOWNSAMPLE_HELP,
        constants.DEFORMATION_HELP,
        *constants.DIAGNOSTIC_HELP.values(),
    ]
    for message in messages:
        document = QTextDocument(qapp)
        document.setHtml(message)
        assert document.blockCount() >= 3
        assert "<b>" in message and "<p>" in message
        assert "<br>" not in document.toPlainText() and "  " not in document.toPlainText()


def test_report_leaves_out_an_unused_first_pair(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    [third] = _copies(source.moving.path, "third")
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path, third)
    window.pair_table.selectRow(1)
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=30000)
    exported = []
    monkeypatch.setattr(
        "image2image.qt.dialog_validate.export_validation_study_report",
        lambda analysis, *_args, **_kwargs: exported.append(analysis),
    )
    monkeypatch.setattr("image2image.qt.dialog_validate.QFileDialog.getExistingDirectory", lambda *_args: str(tmp_path))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("report", True))
    window.choose_export()
    assert [pair.pair_id for pair in exported[0].pairs] == [window._pair_id]


@pytest.mark.parametrize("include_paths", [False, True])
def test_export_uses_path_privacy_setting(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_paths: bool
) -> None:
    import qtextra.helpers as hp

    from image2image.models.validation import StudyAnalysis

    study = ValidationStudy()
    window = SimpleNamespace(
        study=study,
        _results={},
        _failures={study.pairs[0].id: "Analysis failed"},
        report_include_paths=hp.make_checkbox(None, "Include source directory paths", value=include_paths),
        _try=lambda function: function(),
        _set_status=lambda message: None,
    )
    calls = []

    def export(analysis: StudyAnalysis, directory: Path, *, include_paths: bool) -> Path:
        calls.append((directory, include_paths, analysis.pairs[0].error))
        return directory / "report.html"

    monkeypatch.setattr("image2image.qt.dialog_validate.QFileDialog.getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("report", True))
    monkeypatch.setattr("image2image.qt.dialog_validate.export_validation_study_report", export)
    ImageValidationWindow.choose_export(window)
    assert calls == [(tmp_path / "report", include_paths, "Analysis failed")]


def _textured_pair(tmp_path: Path, dx: float = 3.0, dy: float = -2.0) -> tuple[Path, Path]:
    from scipy.ndimage import gaussian_filter, shift

    rng = np.random.default_rng(0)
    fixed = gaussian_filter(rng.random((160, 200)), 2.5)
    fixed = ((fixed - fixed.min()) / np.ptp(fixed) * 60000).astype(np.uint16)
    moving = shift(fixed.astype(float), (dy, dx), order=3, mode="reflect").astype(np.uint16)
    paths = []
    for name, array in (("fixed", fixed), ("moving", moving)):
        path = tmp_path / f"{name}-textured.ome.tiff"
        tifffile.imwrite(
            path, array, photometric="minisblack", metadata={"axes": "YX", "PhysicalSizeX": 1, "PhysicalSizeY": 1}
        )
        paths.append(path)
    return paths[0], paths[1]


def _click(window: ImageValidationWindow, index: int, xy: tuple[float, float]) -> None:
    window._pair_click(index, None, SimpleNamespace(type="mouse_press", button=1, position=(0, xy[1], xy[0])))


def test_views_link_through_selected_registration(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    from image2image.utils.validation import ValidationTransform

    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    qtbot.waitUntil(lambda: window._transform_key() in window._transforms, timeout=15000)
    assert window.synchronize_zoom.text().startswith("Link views through")
    # Replace the loaded identity registration with a known scaling and translation.
    matrix = np.array([[2.0, 0, 5.0], [0, 2.0, -3.0], [0, 0, 1]])
    window._transforms[window._transform_key()] = ValidationTransform(window.session.candidates[0], matrix=matrix)
    fixed, moving = (view.viewer.scene.camera for view in window.views)
    fixed.zoom = 4
    fixed.center = (0, 20, 10)
    assert moving.center[-2:] == pytest.approx((37, 25))
    assert moving.zoom == pytest.approx(2)
    moving.center = (0, 17, 45)
    assert fixed.center[-2:] == pytest.approx((10, 20))
    # Landmark focus always uses each image's own coordinates.
    window.session.landmarks = [ValidationLandmark(id="a", fixed=(12, 14), moving=(30, 20))]
    window._refresh_landmarks()
    window.landmark_table.selectRow(0)
    assert fixed.center[-2:] == pytest.approx((14, 12)) and moving.center[-2:] == pytest.approx((20, 30))
    # Live residuals use the cached registration: G(12, 14) = (29, 25) against (30, 20).
    assert window.landmark_table.item(0, 8).text() == f"{np.hypot(1, 5):.4g}"


def test_landmark_undo_redo_and_csv_renames(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(session.candidates[0].path)
    window.begin_pair()
    _click(window, 0, (20, 24))
    _click(window, 1, (23, 28))
    _click(window, 0, (30, 20))
    _click(window, 1, (31, 21))
    assert len(window.session.landmarks) == 2 and window._adding_pair
    window.landmark_table.selectAll()
    window.delete_pair()
    assert window.session.landmarks == []
    window.undo_stack.undo()
    assert len(window.session.landmarks) == 2 and len(window.point_layers[1].data) == 2
    window.undo_stack.undo()
    assert len(window.session.landmarks) == 1
    window.undo_stack.redo()
    window.undo_stack.redo()
    assert window.session.landmarks == []
    window.undo_stack.undo()
    # Table edits change only the edited cell and keep full precision elsewhere.
    window.landmark_table.item(0, 2).setText("20.5")
    assert window.session.landmarks[0].fixed == (20.5, 24)
    assert window.landmark_table.item(0, 2).text() == "20.5000"
    first = window.session.landmarks[0].id
    path = tmp_path / "landmarks.csv"
    path.write_text(f"id,fixed_x,fixed_y,moving_x,moving_y,enabled,note\n{first},1,2,3,4,false,blurry\n")
    monkeypatch.setattr("image2image.qt.dialog_validate.QFileDialog.getOpenFileName", lambda *_args: (str(path), ""))
    window.units.setCurrentText("um")
    window.choose_landmarks()
    imported = window.session.landmarks[-1]
    assert imported.id == f"{first}-2" and not imported.enabled and imported.note == "blurry"
    assert "Renamed duplicate IDs" in window.statusbar.currentMessage()
    window.cancel_pair()
    assert not window._adding_pair


def test_assisted_landmark_and_fixed_image_choice(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    fixed, moving = _textured_pair(tmp_path)
    _load_pairs(window, monkeypatch, fixed, moving)
    window.assist.setChecked(True)
    window.begin_pair()
    _click(window, 1, (80, 70))
    assert "fixed image first" in window.statusbar.currentMessage()
    _click(window, 0, (500, 70))
    assert "inside the image" in window.statusbar.currentMessage() and window._pending_pair is None
    _click(window, 0, (80, 70))
    qtbot.waitUntil(lambda: window._suggestion is not None, timeout=15000)
    assert "Suggested landmark" in window.views[1].viewer.layers
    window.accept_suggestion()
    point = window.session.landmarks[0]
    assert point.source == "assisted" and point.score > 0.9
    assert point.moving == pytest.approx((83, 68), abs=0.2)
    assert window.landmark_table.item(0, 7).text().startswith("assisted")
    # A manual click in the moving image replaces the suggestion and is stored as manual.
    _click(window, 0, (120, 90))
    qtbot.waitUntil(lambda: window._suggestion is not None, timeout=15000)
    _click(window, 1, (121, 91))
    assert window.session.landmarks[1].source == "manual"
    window.cancel_pair()
    # Another fixed image opens another pair; landmarks stay with the images they were placed on.
    [other] = _copies(moving, "other")
    _load_images(window, monkeypatch, other)
    _add_pair(window, 2, 1)
    assert Path(window.session.fixed.path) == other.resolve() and window.session.landmarks == []
    window.pair_table.selectRow(0)
    assert Path(window.session.fixed.path) == fixed.resolve() and len(window.session.landmarks) == 2


def test_detected_landmarks_fill_table_and_automatic_modes(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    fixed, moving = _textured_pair(tmp_path)
    _load_pairs(window, monkeypatch, fixed, moving)
    window.begin_pair()
    _click(window, 0, (100, 80))
    _click(window, 1, (103, 78))
    window.cancel_pair()
    window.detect_count.setValue(20)
    window.detect_landmarks()
    qtbot.waitUntil(lambda: not window._assist_workers, timeout=60000)
    automatic = [point for point in window.session.landmarks if point.source == "automatic"]
    assert 5 <= len(automatic) <= 20, window.statusbar.currentMessage()
    assert window.landmark_table.rowCount() == len(window.session.landmarks)
    assert window.landmark_table.item(1, 7).text().startswith("automatic (")
    assert window.landmark_table.item(1, 8).text() not in ("", "No registration loaded")
    assert "automatic landmarks" in window.statusbar.currentMessage()
    # One undo removes the whole detection; Remove automatic keeps manual landmarks.
    window.undo_stack.undo()
    assert [point.source for point in window.session.landmarks] == ["manual"]
    window.undo_stack.redo()
    assert len(window.session.landmarks) == len(automatic) + 1

    window.auto_residual_map.setChecked(True)
    window.auto_tile.setValue(48)
    assert window.session.auto_residual_map and window.session.auto_tile_um == 48
    window.start_analysis_all()
    qtbot.waitUntil(lambda: not window._workers, timeout=60000)
    result = window.analysis.candidates[0]
    assert result.validation["total"] == 1 and result.validation["median"] == pytest.approx(np.hypot(3, 2))
    assert result.automatic["median"] == pytest.approx(np.hypot(3, 2), abs=0.3)
    assert result.residual_map["median"] == pytest.approx(np.hypot(3, 2), abs=0.3)
    assert window.summary_table.item(0, 1).text() == "1/1" and window.summary_table.item(0, 7).text() != "Unavailable"
    window.result_mode.setCurrentText("Validation errors")
    assert len(window.result_view.viewer.layers["Validation error (um)"].data) == 1
    assert "1/1 eligible landmarks evaluated" in window.validation_summary.text()
    window.result_mode.setCurrentText("Automatic landmarks")
    assert len(window.result_view.viewer.layers["Automatic error (um)"].data) == result.automatic["count"]
    window.result_mode.setCurrentText("Residual shift map")
    assert "Residual shift" in window.result_view.viewer.layers
    assert window.automatic_table.item(0, 1).text() == "Measured"
    assert window.automatic_table.item(0, 2).text() == "Measured"
    window.start_analysis_all()
    assert not window._workers and "current results" in window.statusbar.currentMessage()
    window.remove_automatic()
    assert [point.source for point in window.session.landmarks] == ["manual"]


def _click(window: ImageValidationWindow, index: int, xy: tuple[float, float]) -> None:
    window._pair_click(index, None, SimpleNamespace(type="mouse_press", button=1, position=(0, xy[1], xy[0])))


def test_reclick_trials_hide_markers_and_store_repeats(
    validation_window: ImageValidationWindow, tmp_path: Path
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(save_validation_session(tmp_path / "session", session))
    manual = [p for p in window.session.landmarks if p.enabled and p.source == "manual"]
    window.synchronize_zoom.setChecked(True)
    window._trials.start_reclick(2)
    assert window._trials.active and not window.synchronize_zoom.isChecked()
    assert not any(layer.visible for layer in window.point_layers)
    assert not window.coordinate_labels[0].isVisible()
    assert "Search hint" in window.views[0].viewer.layers
    for _ in range(min(2, len(manual))):
        point = next(p for p in manual if p.id == window._trials._queue[0].id)
        _click(window, 0, (point.fixed[0] + 0.1, point.fixed[1]))
        assert "Search hint" in window.views[1].viewer.layers
        _click(window, 1, (point.moving[0], point.moving[1] - 0.1))
    assert not window._trials.active
    assert all(layer.visible for layer in window.point_layers) and window.synchronize_zoom.isChecked()
    assert "Search hint" not in window.views[0].viewer.layers
    repeated = [p for p in window.session.landmarks if p.repeats]
    assert len(repeated) == min(2, len(manual)) and "Re-clicks: 2" in window.localization_label.text()
    window.undo_stack.undo()
    assert not any(p.repeats for p in window.session.landmarks)


def test_decoy_trials_store_known_offsets_and_survive_save(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    window.open_path(save_validation_session(tmp_path / "session", session))
    window._trials.start_decoys(3)
    assert {"Decoy reference", "Decoy point"} <= {layer.name for layer in window.views[0].viewer.layers}
    assert not window.views[0].viewer.layers["Image"].visible
    first = window._trials._current
    _click(window, 0, (1.0, 1.0))  # the reference view does not take answers
    assert window._trials._current is first
    target = np.add(first.point, first.offset)
    _click(window, 1, (float(target[0]) + 0.5, float(target[1])))
    window.cancel_pair()  # Esc: stop early and keep completed trials
    assert not window._trials.active and window.views[0].viewer.layers["Image"].visible
    assert "Decoy target" not in window.views[1].viewer.layers
    assert len(window.session.decoys) == 1 and window.session.decoys[0].image == "fixed"
    assert np.allclose(np.subtract(window.session.decoys[0].clicked, target), (0.5, 0))
    monkeypatch.setattr("qtextra.helpers.confirm", lambda *_args, **_kwargs: True)
    path = save_validation_study(tmp_path / "study", window.study)
    window.clear_localization()
    assert window.session.decoys == []
    reopened = json.loads(path.read_text())
    assert reopened["schema_version"] == "2.3" and len(reopened["pairs"][0]["session"]["decoys"]) == 1


@pytest.mark.parametrize("change", ["swap", "calibration"])
def test_detection_is_discarded_when_the_pair_changes(
    validation_window: ImageValidationWindow,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    window = validation_window
    _load_pairs(window, monkeypatch, *_textured_pair(tmp_path))
    window.detect_landmarks()
    assert window._assist_workers
    if change == "swap":
        window.swap_btn.click()
    else:
        _recalibrate(window, monkeypatch)
    qtbot.waitUntil(lambda: not window._assist_workers, timeout=60000)
    assert not window.session.landmarks and "changed during detection" in window.statusbar.currentMessage()


def _recalibrate(window: ImageValidationWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """Double the pixel spacing of the first image through its edit button."""

    def confirm(image: ValidationImage, force: bool = False) -> bool:
        spacing = image.geometry.spacing
        image.geometry = image.geometry.model_copy(update={"spacing": (spacing[0] * 2, spacing[1] * 2)})
        return True

    with monkeypatch.context() as patcher:
        patcher.setattr(window, "_confirm_calibration", confirm)
        window.image_table.selectRow(0)
        window.edit_image_btn.click()


@pytest.mark.parametrize("change", ["swap", "calibration", "import"])
def test_running_trials_are_stored_before_the_pair_changes(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    paths = [source.fixed.path, source.moving.path]
    # The registration maps moving to fixed, so importing it turns a pair listed the other way round.
    _load_pairs(window, monkeypatch, *(reversed(paths) if change == "import" else paths))
    for offset in (0, 10):
        window.begin_pair()
        _click(window, 0, (20 + offset, 24))
        _click(window, 1, (23 + offset, 28))
    window.cancel_pair()
    window._trials.start_reclick(2)
    point = window._trials._queue[0].model_copy()
    _click(window, 0, (point.fixed[0] + 0.5, point.fixed[1]))
    _click(window, 1, (point.moving[0], point.moving[1] + 0.5))
    assert window._trials.active
    if change == "swap":
        window.swap_btn.click()
    elif change == "import":
        window.open_path(source.candidates[0].path)
    else:
        _recalibrate(window, monkeypatch)
    assert not window._trials.active
    [stored] = [item for item in window.session.landmarks if item.repeats]
    if change != "calibration":
        assert stored.fixed == point.moving
        assert stored.repeats[0].fixed == (point.moving[0], point.moving[1] + 0.5)
        assert stored.repeats[0].moving == (point.fixed[0] + 0.5, point.fixed[1])
    else:
        # A shift of half a unit on the image becomes one unit once its spacing is doubled.
        np.testing.assert_allclose(np.subtract(stored.repeats[0].fixed, stored.fixed), (1, 0))
        np.testing.assert_allclose(np.subtract(stored.repeats[0].moving, stored.moving), (0, 0.5))


def test_running_decoy_trials_follow_a_swap(
    validation_window: ImageValidationWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = validation_window
    source = make_validation_session(tmp_path)
    _load_pairs(window, monkeypatch, source.fixed.path, source.moving.path)
    window._trials.start_decoys(2)
    decoy = window._trials._current
    assert decoy.image == "fixed"
    _click(window, 1, tuple(np.add(decoy.point, decoy.offset)))
    window.swap_btn.click()
    assert not window._trials.active and [item.image for item in window.session.decoys] == ["moving"]


def test_localization_direction_and_grid_controls(
    validation_window: ImageValidationWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = validation_window
    session = make_validation_session(tmp_path)
    session.landmarks = [
        ValidationLandmark(
            id=f"point-{index}",
            fixed=(x, y),
            moving=(x + dx, y + 2),
            repeats=[LandmarkRepeat(fixed=(x + 0.5, y - 0.5), moving=(x + dx - 0.5, y + 2.5))],
        )
        for index, (x, y, dx) in enumerate(((20, 24, 3), (30, 35, 2), (45, 20, 4)))
    ]
    window.open_path(save_validation_session(tmp_path / "session", session))
    window.max_grid.setValue(8.0)
    window.auto_residual_map.setChecked(True)
    assert all(pair.session.max_pixels == 8_000_000 for pair in window.study.pairs)
    assert "GB peak memory" in window.grid_label.text()
    window.matcher_jitter.setValue(2)
    assert window.session.matcher_jitter == 2
    window.start_analysis()
    qtbot.waitUntil(lambda: not window._workers, timeout=60000)
    assert window.analysis is not None, window.statusbar.currentMessage()
    statistics = [window.localization_table.item(row, 0).text() for row in range(window.localization_table.rowCount())]
    assert "Corrected RMS (um)" in statistics
    assert window.error_table.horizontalHeaderItem(5).text() == "Click noise (um)"
    assert {"Localization", "Direction bias"} <= set(_result_tabs(window))
    assert window.localization_table.isColumnHidden(2) and not window.localization_table.isColumnHidden(1)
    assert window.direction_source.findData("independent") == 0 and window.direction_source.findData("automatic") < 0
    for index in range(window.direction_source.count()):
        window.direction_source.setCurrentIndex(index)
        assert len(window.direction_view.figure.figure.axes) == 2

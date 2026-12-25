"""Register app."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from napari.layers import Image
from napari.layers.base import ActionType
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent

from image2image.qt._register._fiducials import FiducialsDialog
from image2image.qt._register._guess import GuessDialog
from image2image.qt._register._preprocess import PreprocessMovingDialog
from image2image.qt._register._select import ImportSelectDialog
from image2image.qt.dialog_register import (
    ImageRegistrationPlugin,
    ImageRegistrationWindow,
    _is_changing_points_data_event,
)
from image2image.utils.utilities import get_simple_contrast_limits


class CanvasKeyEvent:
    """Minimal napari-style event wrapper with a native Qt key event."""

    def __init__(self, native: QKeyEvent) -> None:
        self.native = native


class DummyFiducialsDialog:
    """Minimal fiducials dialog for on_run tests."""

    def __init__(self) -> None:
        self.load_count = 0

    def on_load(self) -> None:
        """Track fiducials table refreshes."""
        self.load_count += 1


def make_register_plugin_for_key_tests() -> ImageRegistrationPlugin:
    """Return a minimal plugin instance for shortcut handling tests."""
    plugin = ImageRegistrationPlugin.__new__(ImageRegistrationPlugin)
    plugin._last_canvas_shortcut = None
    return plugin


def test_register_updates_contrast_for_visible_modality_images() -> None:
    """Test automatic contrast adjustment affects only visible images in its modality."""
    pyramid = [np.arange(64, dtype=np.float32).reshape(8, 8), np.array([[0, 10], [20, 100]], dtype=np.float32)]
    visible_image = Image(pyramid, multiscale=True, name="visible")
    hidden_image = Image(pyramid, multiscale=True, name="hidden", visible=False)
    moving_data = np.array([[0, 10], [20, 100]], dtype=np.float32)
    moving_image = Image(moving_data, name="moving")
    hidden_initial_limits = hidden_image.contrast_limits
    moving_initial_limits = moving_image.contrast_limits
    ignored_layer = SimpleNamespace(visible=True)
    plugin = ImageRegistrationPlugin.__new__(ImageRegistrationPlugin)
    plugin.view_fixed = SimpleNamespace(layers=[visible_image, hidden_image, ignored_layer])
    plugin.view_moving = SimpleNamespace(layers=[moving_image])

    expected_limits, expected_range = get_simple_contrast_limits(pyramid)
    plugin.on_update_contrast_limits("fixed")

    assert tuple(visible_image.contrast_limits) == expected_limits
    if expected_range is not None:
        assert tuple(visible_image.contrast_limits_range) == expected_range
    assert hidden_image.contrast_limits == hidden_initial_limits
    assert moving_image.contrast_limits == moving_initial_limits
    assert not hasattr(ignored_layer, "contrast_limits")

    plugin.on_update_contrast_limits("moving")

    moving_limits, moving_range = get_simple_contrast_limits(moving_data)
    assert tuple(moving_image.contrast_limits) == moving_limits
    if moving_range is not None:
        assert tuple(moving_image.contrast_limits_range) == moving_range


def test_register_contrast_toolbar_buttons_target_their_modalities(qtbot, monkeypatch: MonkeyPatch) -> None:
    """Test fixed and moving contrast buttons call their respective modality actions."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    calls: list[str] = []
    monkeypatch.setattr(window.plugin, "on_update_contrast_limits", calls.append)

    window.plugin.fixed_contrast_btn.click()
    window.plugin.moving_contrast_btn.click()

    assert calls == ["fixed", "moving"]


def test_fiducials(qtbot) -> None:
    """Test FiducialsDialog."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    assert isinstance(window, ImageRegistrationWindow), "Window is not an instance of ImageRegistrationWindow."

    widget = FiducialsDialog(window)
    qtbot.addWidget(widget)
    assert isinstance(widget, FiducialsDialog), "Window is not an instance of FiducialsDialog."


def test_preprocess(qtbot) -> None:
    """Test PreprocessMovingDialog."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    assert isinstance(window, ImageRegistrationWindow), "Window is not an instance of ImageRegistrationWindow."

    widget = PreprocessMovingDialog(window)
    qtbot.addWidget(widget)
    assert isinstance(widget, PreprocessMovingDialog), "Window is not an instance of PreprocessMovingDialog."
    assert widget.initial_model.rotate == 0, "Initial rotation should be 0."
    assert widget.initial_model.flip_lr is False, "Initial flip_lr should be False."

    # flip left-right
    widget.on_flip_lr()
    assert widget.initial_model.flip_lr is True, "Initial flip_lr should be True."

    # rotate right
    widget.on_rotate("right")
    assert widget.initial_model.rotate == 15, "Rotation should be 15 after rotating right."
    # rotate left
    widget.on_rotate("left")
    assert widget.initial_model.rotate == 0, "Rotation should be 0 after rotating left."
    widget.on_rotate("left")
    assert widget.initial_model.rotate == -15, "Rotation should be 345 after rotating left again."

    # set rotate to 350 and rotate right
    widget.on_set_rotate(300)
    assert widget.initial_model.rotate == 300, "Rotation should be 300 after setting it."

    # reset transform
    widget.on_reset()
    assert widget.initial_model.rotate == 0, "Initial rotation should be 0."
    assert widget.initial_model.flip_lr is False, "Initial flip_lr should be False."


@pytest.mark.parametrize("multiscale_first", [False, True])
@pytest.mark.parametrize(
    "rotation, flip, expected",
    [
        (180, False, [[-1, 0, 961], [0, -1, 384], [0, 0, 1]]),
        (0, True, [[1, 0, 0], [0, -1, 384], [0, 0, 1]]),
        (180, True, [[-1, 0, 961], [0, 1, 0], [0, 0, 1]]),
    ],
)
def test_preprocess_uses_full_image_pixel_centres(
    qtbot: QtBot, multiscale_first: bool, rotation: int, flip: bool, expected: list[list[int]]
) -> None:
    """Preview and accept the same pixel-centred affine for plain and multiscale images."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    pixels = np.zeros((962, 385), dtype=np.uint8)
    layers = [Image(pixels), Image([pixels, pixels[::2, ::2]], multiscale=True)]
    if multiscale_first:
        layers.reverse()
    window.plugin.moving_image_layer = layers
    widget = PreprocessMovingDialog(window)
    qtbot.addWidget(widget)

    widget.on_set_rotate(rotation)
    if flip:
        widget.on_flip_lr()

    for layer in layers:
        np.testing.assert_allclose(layer.affine.affine_matrix, expected, atol=1e-10)
    widget.accept()
    np.testing.assert_allclose(window.transform_model.moving_initial_affine, expected, atol=1e-10)


def test_preprocess_reset_clears_preview_and_accepted_affine(qtbot: QtBot) -> None:
    """Reset clears rotation and flips on every layer and accepts the identity as None."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    pixels = np.zeros((17, 9), dtype=np.uint8)
    layers = [Image(pixels), Image([pixels, pixels[::2, ::2]], multiscale=True)]
    window.plugin.moving_image_layer = layers
    window.transform_model.moving_initial_affine = np.diag([-1, -1, 1])
    widget = PreprocessMovingDialog(window)
    qtbot.addWidget(widget)
    widget.on_set_rotate(180)
    widget.on_flip_lr()

    widget.on_reset()

    for layer in layers:
        np.testing.assert_allclose(layer.affine.affine_matrix, np.eye(3), atol=1e-10)
    widget.accept()
    assert window.transform_model.moving_initial_affine is None


def test_guess(qtbot) -> None:
    """Test GuessDialog."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    assert isinstance(window, ImageRegistrationWindow), "Window is not an instance of ImageRegistrationWindow."

    widget = GuessDialog(window)
    qtbot.addWidget(widget)
    assert isinstance(widget, GuessDialog), "Window is not an instance of GuessDialog."


def test_select(qtbot) -> None:
    """Test GuessDialog."""
    widget = ImportSelectDialog(None)
    qtbot.addWidget(widget)
    assert isinstance(widget, ImportSelectDialog), "Window is not an instance of ImportSelectDialog."
    assert widget.fixed_image_check.isVisibleTo(widget), "Fixed image check should be visible."
    assert widget.moving_image_check.isVisibleTo(widget), "Moving image check should be visible."
    assert widget.fixed_fiducial_check.isVisibleTo(widget), "Fixed fiducial check should be visible."
    assert widget.moving_fiducial_check.isVisibleTo(widget), "Moving fiducial check should be visible."
    config = widget.get_config()
    assert isinstance(config, dict), "Config is not an instance of config."
    assert len(config) == 4, "Config does not have 4 entries."

    widget = ImportSelectDialog(None, disable=("fixed_image", "moving_image", "fixed_points", "moving_points"))
    qtbot.addWidget(widget)
    assert isinstance(widget, ImportSelectDialog), "Window is not an instance of ImportSelectDialog."
    assert not widget.fixed_image_check.isVisibleTo(widget), "Fixed image check should be visible."
    assert not widget.moving_image_check.isVisibleTo(widget), "Moving image check should be visible."
    assert not widget.fixed_fiducial_check.isVisibleTo(widget), "Fixed fiducial check should be visible."
    assert not widget.moving_fiducial_check.isVisibleTo(widget), "Moving fiducial check should be visible."
    config = widget.get_config()
    assert len(config) == 4, "Config should be empty."
    assert all(value is False for value in config.values()), "All config values should be False."


def test_register_points_data_changing_event_is_deferred(monkeypatch: MonkeyPatch) -> None:
    """Test that in-progress point edits are deferred before recomputing."""
    plugin = ImageRegistrationPlugin.__new__(ImageRegistrationPlugin)
    fiducials_dlg = DummyFiducialsDialog()
    run_count = 0

    def on_run() -> None:
        nonlocal run_count
        run_count += 1

    plugin._fiducials_dlg = fiducials_dlg
    monkeypatch.setattr(plugin, "_on_run", on_run)

    changing_event = SimpleNamespace(action=ActionType.CHANGING)
    changed_event = SimpleNamespace(action=ActionType.CHANGED)
    on_run_without_decorators = ImageRegistrationPlugin.on_run.__wrapped__.__wrapped__

    assert _is_changing_points_data_event(changing_event) is True, "Changing point edits should be deferred."
    assert _is_changing_points_data_event(changed_event) is False, "Completed point edits should be accepted."
    assert _is_changing_points_data_event(None) is False, "Manual recompute calls should be accepted."
    on_run_without_decorators(plugin, changing_event)
    assert run_count == 0, "Changing point edits should not recompute the transform."
    assert fiducials_dlg.load_count == 0, "Changing point edits should not refresh the fiducials table."

    on_run_without_decorators(plugin, changed_event)
    assert run_count == 1, "Completed point edits should recompute the transform."
    assert fiducials_dlg.load_count == 1, "Completed point edits should refresh the fiducials table."

    on_run_without_decorators(plugin)
    assert run_count == 2, "Manual recompute calls should still recompute the transform."
    assert fiducials_dlg.load_count == 2, "Manual recompute calls should refresh the fiducials table."


def test_register_shortcut_is_not_double_fired(monkeypatch: MonkeyPatch) -> None:
    """Test that canvas and Qt delivery of one key only run one shortcut."""
    plugin = make_register_plugin_for_key_tests()
    modes: list[tuple[str, object]] = []

    def on_toggle_mode(which: str, mode: object) -> None:
        modes.append((which, mode))

    monkeypatch.setattr(plugin, "on_toggle_mode", on_toggle_mode)
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier)

    plugin._on_canvas_key_press(CanvasKeyEvent(event))
    plugin.keyPressEvent(event)

    assert len(modes) == 1, "Shortcut should only be handled once."
    assert event.isAccepted(), "Handled shortcut event should be accepted."


def test_register_unhandled_key_is_not_marked_handled() -> None:
    """Test that unknown keys are reported as unhandled."""
    plugin = make_register_plugin_for_key_tests()

    assert plugin._handle_key_press(Qt.Key.Key_B) is False, "Unknown shortcut should be unhandled."


def test_get_random_image_is_lazy_and_stable() -> None:
    """Test that the random view keeps every pyramid level, masks background and is stable per tile."""
    import dask.array as da

    from image2image.qt.dialog_register import get_random_image

    level0 = np.ones((2048, 2048), dtype=np.uint16)
    level0[:10, :10] = 0
    pyramid = [level0, level0[::2, ::2]]
    random = get_random_image(pyramid)
    assert len(random) == 2
    assert all(isinstance(level, da.Array) for level in random)
    assert random[0].shape == level0.shape
    assert random[0].dtype == np.float32
    first = random[0][:16, :16].compute()
    assert np.isnan(first[:10, :10]).all()
    assert np.nanmin(first) >= 0.5
    np.testing.assert_array_equal(first, random[0][:16, :16].compute())


def test_fiducials_table_shows_errors_and_flags_outlier(qtbot) -> None:
    """The fiducials table lists each point's error and marks the far-off point as an outlier."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    rng = np.random.default_rng(0)
    moving = rng.uniform(0, 500, size=(12, 2))
    fixed = moving + rng.normal(0, 0.5, size=moving.shape)
    fixed[5] += [12.0, -9.0]
    with plugin.fixed_points_layer.events.data.blocker(), plugin.moving_points_layer.events.data.blocker():
        plugin.fixed_points_layer.data = fixed
        plugin.moving_points_layer.data = moving
    plugin._on_run()
    dialog = plugin.fiducials_dlg
    dialog.on_load()

    assert dialog.errors is not None and len(dialog.errors) == 12
    assert int(np.argmax(dialog.errors)) == 5
    fit_column = dialog.TABLE_CONFIG.find_col_id("fit")
    error_column = dialog.TABLE_CONFIG.find_col_id("error_um")
    model = dialog.table.model()
    assert model.index(5, fit_column).data() == "outlier"
    assert model.index(0, fit_column).data() == ""
    assert float(model.index(5, error_column).data()) == pytest.approx(dialog.errors[5], abs=1e-3)
    assert "(#6)" in plugin.transform_error.text()


def test_flicker_blinks_transformed_image_and_restores_it(qtbot, monkeypatch: MonkeyPatch) -> None:
    """F starts blinking the transformed moving image; pressing it again restores the visibility."""
    from image2image_io.config import CONFIG as READER_CONFIG

    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    layer = SimpleNamespace(visible=True)
    monkeypatch.setattr(ImageRegistrationPlugin, "transformed_moving_image_layer", property(lambda _self: layer))
    assert plugin.on_handle_key_press(Qt.Key.Key_F)
    assert plugin._flicker_timer.isActive()
    plugin._on_flicker()
    assert layer.visible is False
    plugin.on_handle_key_press(Qt.Key.Key_F)
    assert not plugin._flicker_timer.isActive()
    assert layer.visible is READER_CONFIG.show_transformed


def test_undo_redo_restores_fiducials(qtbot) -> None:
    """Ctrl+Z undoes a fiducial edit and Ctrl+Shift+Z redoes it."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    plugin.fixed_points_layer.data = np.array([[1.0, 2.0]])
    plugin.moving_points_layer.data = np.array([[3.0, 4.0]])
    plugin.fixed_points_layer.data = np.array([[1.0, 2.0], [5.0, 6.0]])

    plugin.on_undo()
    np.testing.assert_array_equal(plugin.fixed_points_layer.data, [[1.0, 2.0]])
    plugin.on_undo()
    assert len(plugin.moving_points_layer.data) == 0
    plugin.on_redo()
    np.testing.assert_array_equal(plugin.moving_points_layer.data, [[3.0, 4.0]])
    assert plugin._autosave_dirty


def test_deleting_table_rows_is_one_undo_step(qtbot) -> None:
    """Deleting a pair in the fiducials table removes it from both layers and undoes in one step."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    plugin.fixed_points_layer.data = np.array([[1.0, 2.0], [5.0, 6.0]])
    plugin.moving_points_layer.data = np.array([[3.0, 4.0], [7.0, 8.0]])
    dlg = plugin.fiducials_dlg
    dlg.on_load()
    dlg.table.selectRow(0)

    dlg.on_delete_row()
    assert len(plugin.fixed_points_layer.data) == len(plugin.moving_points_layer.data) == 1
    plugin.on_undo()
    assert len(plugin.fixed_points_layer.data) == len(plugin.moving_points_layer.data) == 2


def test_compare_views_follow_fixed_and_transformed_layers(qtbot) -> None:
    """The compare views use the fixed and transformed layers, also after the transformed layer is re-created."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    fixed = plugin.view_fixed.viewer.add_image(np.zeros((40, 60), np.float32), name="fixed")
    plugin.fixed_image_layer = [fixed]
    transformed = plugin.view_fixed.viewer.add_image(np.ones((40, 60), np.float32), name="Transformed")

    plugin.compare_choice.setCurrentText("Checkerboard")
    comparison = plugin._comparison
    assert comparison.mode == "checkerboard"
    assert comparison.layers == (fixed, transformed)
    assert comparison.tile_size == pytest.approx(59 / 8)  # napari measures the extent between pixel centers
    assert "alternate" in plugin.compare_info.text()

    plugin.compare_choice.setCurrentText("Swipe")
    plugin.compare_slider.setValue(30)
    assert comparison.position == pytest.approx(0.3)

    plugin.view_fixed.viewer.layers.remove(transformed)
    replacement = plugin.view_fixed.viewer.add_image(np.ones((40, 60), np.float32), name="Transformed")
    assert comparison.layers == (fixed, replacement)
    assert comparison.mode == "swipe"

    plugin.compare_choice.setCurrentText("Off")
    assert comparison.mode == "none"
    assert not plugin.compare_slider.isVisible()


def test_close_during_export_asks_first(qtbot, monkeypatch: MonkeyPatch) -> None:
    """Closing while an image is exported asks before leaving a partial file behind."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    plugin._transform_worker = SimpleNamespace(is_running=True)
    asked = []
    monkeypatch.setattr("qtextra.helpers.confirm", lambda *args, **kwargs: asked.append(args) or False)
    assert plugin.close() is False
    assert asked
    plugin._transform_worker = None


def test_export_onto_source_image_is_refused(qtbot, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """Choosing the moving image itself as output warns and never starts the (deleting) export."""
    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    source = tmp_path / "moving.ome.tiff"
    source.write_bytes(b"original")
    reader = SimpleNamespace(path=source, allow_extraction=False)
    monkeypatch.setattr(plugin, "_get_transform_model", lambda: SimpleNamespace(to_dict=lambda **kwargs: {}))
    monkeypatch.setattr(plugin, "_get_moving_key", lambda: "moving")
    monkeypatch.setattr(type(plugin.moving_model), "get_reader_for_key", lambda self, key: reader)
    monkeypatch.setattr("image2image_io.utils.warp.ImageWarper", lambda *args, **kwargs: object())
    monkeypatch.setattr("qtextra.helpers.get_save_filename", lambda *args, **kwargs: str(source))
    warned = []
    monkeypatch.setattr("qtextra.helpers.warn_pretty", lambda *args, **kwargs: warned.append(args))
    started = []
    monkeypatch.setattr("image2image.qt.dialog_register.create_worker", lambda *args, **kwargs: started.append(args))

    plugin.on_transform_moving()

    assert warned
    assert not started
    assert plugin._transform_worker is None
    assert source.read_bytes() == b"original"


def test_autosave_is_offered_after_a_crash(qtbot, monkeypatch: MonkeyPatch) -> None:
    """An autosave file whose session is gone is offered once and then removed."""
    from image2image.qt._register._recovery import find_orphaned, get_recovery_dir

    window = ImageRegistrationWindow(None)
    qtbot.addWidget(window)
    plugin = window.plugin
    assert plugin._recovery is not None
    plugin._recovery.path.write_text("{}")
    assert find_orphaned("register") == []  # this session is still running

    crashed = get_recovery_dir() / "register-crashed.i2r.json"
    crashed.write_text("{}")
    loaded = []
    monkeypatch.setattr(plugin, "_on_load_from_project", lambda path, recovered: loaded.append((path, recovered)))
    monkeypatch.setattr("qtextra.helpers.confirm", lambda *args, **kwargs: True)
    plugin.on_offer_recovery()
    assert loaded == [(crashed, True)]
    assert not crashed.exists()

    plugin._recovery.discard()
    assert not plugin._recovery.path.exists()


def test_autosave_writes_a_loadable_project(qtbot, tmp_path) -> None:
    """The autosave file is an ordinary project file that the importer can read back."""
    import tifffile

    from image2image.models.transformation import load_transform_from_file

    rng = np.random.default_rng(0)
    for name in ("fixed.tiff", "moving.tiff"):
        tifffile.imwrite(tmp_path / name, rng.integers(0, 255, (128, 128), dtype=np.uint8))
    window = ImageRegistrationWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    plugin = window.plugin
    plugin._fixed_widget.on_set_path([str(tmp_path / "fixed.tiff")])
    plugin._moving_widget.on_set_path([str(tmp_path / "moving.tiff")])
    qtbot.waitUntil(lambda: plugin.fixed_model.n_paths == 1 and plugin.moving_model.n_paths == 1, timeout=20_000)
    qtbot.waitUntil(lambda: bool(plugin._moving_widget.dataset_choice.currentText()), timeout=20_000)

    points = np.array([[10.0, 10.0], [10.0, 100.0], [100.0, 10.0], [100.0, 100.0], [50.0, 60.0]])
    plugin.fixed_points_layer.data = points
    plugin.moving_points_layer.data = points + 2
    plugin._on_run()
    assert plugin.transform_model.is_valid() and plugin._autosave_dirty
    plugin.on_autosave()
    assert plugin._recovery.path.exists() and not plugin._autosave_dirty

    result = load_transform_from_file(plugin._recovery.path, fixed_image=True, moving_image=True)
    fixed_paths, fixed_points, moving_paths, moving_points = result[1], result[3], result[6], result[8]
    assert [Path(p).name for p in fixed_paths] == ["fixed.tiff"]
    assert [Path(p).name for p in moving_paths] == ["moving.tiff"]
    np.testing.assert_allclose(fixed_points, points)
    np.testing.assert_allclose(moving_points, points + 2)

"""Landmark Warp app."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from image2image_reg.workflows.fiducial import FiducialTransform, fit_landmarks, load_landmarks
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot

from image2image import config
from image2image.config import WarpConfig
from image2image.qt import dialog_warp
from image2image.qt.dialog_warp import (
    READER_CONFIG,
    LandmarkTableDialog,
    LandmarkWarpWindow,
    detection_hint,
    linear_display_affine,
)
from image2image.utils.warp_preview import warp_preview

FIXED_XY = np.array([[10, 12], [180, 20], [30, 140], [170, 150], [100, 80], [60, 40]], dtype=float)
MATRIX = np.array([[0.9, -0.1, 12.0], [0.08, 0.95, -6.0]])  # fixed XY px -> moving XY px


def _fit(nonlinear_model: str | None = None, fixed_spacing: float = 1.0, moving_spacing: float = 1.0):
    moving_xy = FIXED_XY @ MATRIX[:, :2].T + MATRIX[:, 2]
    return fit_landmarks(
        FIXED_XY,
        moving_xy,
        reference_size=(200, 160),
        reference_spacing=(fixed_spacing, fixed_spacing),
        moving_size=(220, 170),
        moving_spacing=(moving_spacing, moving_spacing),
        nonlinear_model=nonlinear_model,
    )


def test_linear_display_affine_maps_moving_pixels_onto_fixed_pixels() -> None:
    fit = _fit(fixed_spacing=0.5, moving_spacing=0.8)
    matrix_yx = linear_display_affine(fit.transform)
    moving_xy = fit.transform.map_reference_points(FIXED_XY)
    moving_yx1 = np.column_stack((moving_xy[:, ::-1], np.ones(len(moving_xy))))
    np.testing.assert_allclose((moving_yx1 @ matrix_yx.T)[:, :2], FIXED_XY[:, ::-1], atol=1e-6)


@pytest.mark.parametrize("pyramid", [False, True])
def test_warp_preview_resamples_moving_image_in_fixed_grid(pyramid: bool) -> None:
    yy, xx = np.mgrid[:170, :220]
    moving = (xx + 2 * yy).astype(np.float32)
    data = [moving, moving[::2, ::2]] if pyramid else moving
    fit = _fit("tps")
    image, scale = warp_preview(fit.transform, data, max_side=50, grid_step=4)
    assert scale == pytest.approx(4.0)
    assert image.shape == (40, 50)
    py, px = np.mgrid[:40, :50]
    fixed = np.column_stack((px.ravel(), py.ravel())) * scale
    mapped = fit.transform.map_reference_points(fixed)
    inside = np.all((mapped > 2) & (mapped < [217, 167]), axis=1)
    assert inside.sum() > 1000
    # a linear ramp survives bilinear resampling, up to half a pixel from the stride-subsampled pyramid level
    np.testing.assert_allclose(image.ravel()[inside], (mapped @ [1, 2])[inside], atol=2)


def test_warp_preview_accepts_napari_multiscale_data() -> None:
    from napari.layers import Image

    yy, xx = np.mgrid[:170, :220]
    moving = (xx + 2 * yy).astype(np.float32)
    levels = [moving, moving[::2, ::2]]
    fit = _fit("tps")
    expected, _ = warp_preview(fit.transform, levels, max_side=25, grid_step=4)
    # MultiScaleData is a Sequence but not a list; it must not be treated as a single array
    image, _ = warp_preview(fit.transform, Image(levels, multiscale=True).data, max_side=25, grid_step=4)
    np.testing.assert_array_equal(image, expected)


@pytest.fixture
def warp_config_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    """Keep the warp settings out of the user config directory and start from defaults."""
    monkeypatch.setattr(WarpConfig, "USER_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config, "WARP_CONFIG", None)
    return tmp_path


def _reader(shape: tuple[int, int], name: str, channels: tuple[str, ...] = ("C01",), rgb: bool = False):
    return SimpleNamespace(
        image_shape=shape, resolution=1.0, path=Path(name), channel_names=list(channels), is_rgb=rgb, reader_kws={}
    )


@pytest.fixture
def window(qtbot: QtBot, monkeypatch: MonkeyPatch, warp_config_dir: Path) -> LandmarkWarpWindow:
    window = LandmarkWarpWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    plugin = window.plugin
    fixed = _reader((160, 200), "fixed.ome.tiff")
    moving = _reader((170, 220), "moving.ome.tiff")
    monkeypatch.setattr(plugin, "get_current_fixed_reader", lambda: fixed)
    monkeypatch.setattr(plugin, "get_current_moving_reader", lambda: moving)
    plugin.moving_image_layer = [plugin.view_moving.viewer.add_image(np.ones((170, 220), dtype=np.float32))]
    plugin.CONFIG.enable_prediction = False
    return window


def _place_landmarks(plugin: dialog_warp.LandmarkWarpPlugin) -> None:
    moving_xy = FIXED_XY @ MATRIX[:, :2].T + MATRIX[:, 2]
    moving_xy[4] += [3, -2]
    plugin._update_layer_points(plugin.fixed_points_layer, FIXED_XY[:, ::-1])
    plugin._update_layer_points(plugin.moving_points_layer, moving_xy[:, ::-1])


def _wait_for_preview(qtbot: QtBot, plugin: dialog_warp.LandmarkWarpPlugin) -> None:
    qtbot.waitUntil(lambda: plugin._preview_worker is None, timeout=10_000)


def test_warp_window_fits_and_previews_linear_and_tps(qtbot: QtBot, window: LandmarkWarpWindow) -> None:
    plugin = window.plugin
    _place_landmarks(plugin)
    plugin._on_run()
    assert plugin.landmark_fit is not None
    assert plugin.landmark_fit.errors.max() > 1
    assert "max" in plugin.transform_error.text()
    layer = plugin.transformed_moving_image_layer
    assert layer is not None
    np.testing.assert_allclose(layer.affine.affine_matrix, linear_display_affine(plugin.landmark_fit.transform))
    # the project export (.i2r.json) re-estimates the transform from the landmarks and must get the same matrix
    np.testing.assert_allclose(plugin.transform_model.compute().params, plugin.transform.params, atol=1e-8)

    plugin.model_choice.setCurrentText("tps (non-linear)")
    plugin._on_run()
    assert plugin.landmark_fit.transform.tps is not None
    assert plugin.landmark_fit.errors.max() < 0.5
    _wait_for_preview(qtbot, plugin)
    assert plugin._raster_preview
    assert plugin.transformed_moving_image_layer.data.shape == (160, 200)

    plugin.model_choice.setCurrentText("affine (linear)")
    plugin._on_run()
    assert not plugin._raster_preview
    assert plugin.transformed_moving_image_layer.data.shape == (170, 220)

    table = LandmarkTableDialog(plugin)
    assert table._extra_values(0) != [""]
    assert table._extra_values(100) == [""]


def test_warp_window_needs_pairs(window: LandmarkWarpWindow) -> None:
    plugin = window.plugin
    plugin._update_layer_points(plugin.fixed_points_layer, FIXED_XY[:3, ::-1])
    plugin._update_layer_points(plugin.moving_points_layer, FIXED_XY[:2, ::-1])
    plugin._on_run()
    assert plugin.landmark_fit is None
    plugin._update_layer_points(plugin.moving_points_layer, np.array([[0, 0], [10, 10], [20, 20]], dtype=float))
    plugin._update_layer_points(plugin.fixed_points_layer, np.array([[0, 0], [10, 10], [20, 20]], dtype=float))
    plugin._on_run()
    assert plugin.landmark_fit is None
    assert "degenerate" in plugin.transform_info.text()


def test_warp_window_keeps_transform_while_pair_is_incomplete(window: LandmarkWarpWindow) -> None:
    plugin = window.plugin
    _place_landmarks(plugin)
    plugin._on_run()
    assert plugin.transform is not None
    # one unmatched point keeps the previous transform for prediction and view sync, but not the landmark fit
    plugin._update_layer_points(plugin.moving_points_layer, plugin.moving_points_layer.data[:-1])
    plugin._on_run()
    assert plugin.transform is not None
    assert plugin.landmark_fit is None
    assert "equal" in plugin.transform_info.text()
    plugin._update_layer_points(plugin.moving_points_layer, plugin.moving_points_layer.data[:2])
    plugin._on_run()
    assert plugin.transform is None


def test_warp_window_rejects_scenes_for_detection_and_export(
    window: LandmarkWarpWindow, monkeypatch: MonkeyPatch
) -> None:
    plugin = window.plugin
    _place_landmarks(plugin)
    plugin._on_run()
    warnings: list[str] = []
    monkeypatch.setattr(
        dialog_warp.hp, "warn_pretty", lambda _parent, message, *args, **kwargs: warnings.append(message)
    )
    monkeypatch.setattr(dialog_warp.hp, "get_save_filename", lambda *args, **kwargs: pytest.fail("dialog opened"))
    moving = SimpleNamespace(
        image_shape=(170, 220), resolution=1.0, path=Path("slide.czi"), reader_kws={"scene_index": 1}
    )
    monkeypatch.setattr(plugin, "get_current_moving_reader", lambda: moving)
    plugin.on_detect_landmarks()
    plugin.on_transform_moving()
    assert plugin._worker is None
    assert len(warnings) == 2
    assert all("slide.czi" in message for message in warnings)


def test_warp_window_saves_and_loads_landmarks(
    window: LandmarkWarpWindow, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    plugin = window.plugin
    plugin.model_choice.setCurrentText("tps (non-linear)")
    _place_landmarks(plugin)
    plugin._on_run()
    monkeypatch.setattr(dialog_warp.hp, "get_save_filename", lambda *args, **kwargs: str(tmp_path / "pair"))
    monkeypatch.setattr(dialog_warp.hp, "long_toast", lambda *args, **kwargs: None)
    plugin.on_save_warp()
    transform = FiducialTransform.load(tmp_path / "pair.transform.json")
    assert transform.tps is not None
    fixed_xy, moving_xy = load_landmarks(tmp_path / "pair.landmarks.csv")
    np.testing.assert_allclose(fixed_xy, FIXED_XY)

    plugin._update_layer_points(plugin.fixed_points_layer, np.zeros((0, 2)))
    plugin._update_layer_points(plugin.moving_points_layer, np.zeros((0, 2)))
    monkeypatch.setattr(dialog_warp.hp, "get_filename", lambda *args, **kwargs: str(tmp_path / "pair.landmarks.csv"))
    plugin.on_load_landmarks()
    np.testing.assert_allclose(plugin.fixed_points_layer.data, FIXED_XY[:, ::-1])
    np.testing.assert_allclose(plugin.moving_points_layer.data, moving_xy[:, ::-1])


def test_model_choice_combines_linear_and_nonlinear_models(window: LandmarkWarpWindow) -> None:
    plugin = window.plugin
    expected = {
        "affine (linear)": ("affine", None),
        "similarity (linear)": ("similarity", None),
        "tps (non-linear)": ("affine", "tps"),
        "bspline (non-linear)": ("affine", "bspline"),
    }
    assert [plugin.model_choice.itemText(i) for i in range(plugin.model_choice.count())] == list(expected)
    for text, (linear, nonlinear) in expected.items():
        plugin.model_choice.setCurrentText(text)
        assert (plugin.linear_model, plugin.nonlinear_model) == (linear, nonlinear)
        assert plugin._detection_kwargs()["model"] == linear


def test_detection_settings_are_passed_to_detection(window: LandmarkWarpWindow) -> None:
    plugin = window.plugin
    plugin.detector_choice.setCurrentText("orb")
    plugin.matcher_choice.setCurrentText("mutual")
    assert not plugin.ratio_spin.isEnabled()
    plugin.matcher_choice.setCurrentText("ratio")
    assert plugin.ratio_spin.isEnabled()
    plugin.ratio_spin.setValue(0.9)
    plugin.selection_choice.setCurrentText("ransac")
    plugin.max_side_choice.setCurrentText("4096")
    plugin.max_features_spin.setValue(10000)
    plugin.ransac_threshold_spin.setValue(8)
    plugin.min_inliers_spin.setValue(5)
    plugin.max_landmarks.setValue(50)
    assert plugin._detection_kwargs() == {
        "detector": "orb",
        "matcher": "ratio",
        "selection": "ransac",
        "model": "affine",
        "max_side": 4096,
        "max_features": 10000,
        "ratio": pytest.approx(0.9),
        "ransac_threshold": pytest.approx(8),
        "min_inliers": 5,
        "max_landmarks": 50,
    }


@pytest.mark.parametrize(
    ("message", "advice"),
    [
        ("Reference image has only 3 usable keypoints.", "Max features"),
        ("Only 4 candidate matches, need at least 10.", "mutual"),
        ("Only 5 of 80 matches supported the linear fit.", "RANSAC threshold"),
        ("No nondegenerate linear fit found.", "RANSAC threshold"),
        ("Linear inliers have insufficient spatial coverage.", "Resolution"),
        ("Hematoxylin preprocessing requires RGB input without an explicit channel.", "RGB"),
        ("Something else", "Detection settings"),
    ],
)
def test_detection_hint_suggests_settings(message: str, advice: str) -> None:
    hint = detection_hint(message)
    assert advice in hint
    assert "mirrored" in hint


def test_detection_failure_explains_and_opens_settings(window: LandmarkWarpWindow, monkeypatch: MonkeyPatch) -> None:
    plugin = window.plugin
    messages: list[str] = []
    monkeypatch.setattr(
        dialog_warp.hp, "warn_pretty", lambda _parent, message, *args, **kwargs: messages.append(message)
    )
    assert not plugin.detection_settings.isExpanded()
    plugin._on_detection_failed(ValueError("Only 4 candidate matches, need at least 10."))
    assert plugin.detection_settings.isExpanded()
    assert "Only 4 candidate matches" in messages[0]
    assert "preprocessing" in messages[0]


def test_preview_reuses_source_and_layer(qtbot: QtBot, window: LandmarkWarpWindow, monkeypatch: MonkeyPatch) -> None:
    """Later previews re-warp the cached moving level and update the same layer instead of re-adding it."""
    from image2image.utils import warp_preview as module

    loads = []
    original = module.load_preview_source
    monkeypatch.setattr(module, "load_preview_source", lambda *args: loads.append(1) or original(*args))
    plugin = window.plugin
    _place_landmarks(plugin)
    plugin.model_choice.setCurrentText("tps (non-linear)")
    plugin._on_run()
    _wait_for_preview(qtbot, plugin)
    layer = plugin.transformed_moving_image_layer
    first = layer.data.copy()

    fixed = plugin.fixed_points_layer.data.copy()
    fixed[0] += 5
    plugin._update_layer_points(plugin.fixed_points_layer, fixed)
    plugin._on_run()
    _wait_for_preview(qtbot, plugin)
    assert plugin.transformed_moving_image_layer is layer
    assert not np.array_equal(layer.data, first)
    assert len(loads) == 1


def test_preview_keeps_only_newest_request(qtbot: QtBot, window: LandmarkWarpWindow) -> None:
    """Edits made while a preview is computed queue one more preview, not one per edit."""
    plugin = window.plugin
    _place_landmarks(plugin)
    plugin.model_choice.setCurrentText("tps (non-linear)")
    plugin._on_run()
    assert plugin._preview_worker is not None
    plugin._on_run()
    plugin._on_run()
    assert plugin._preview_pending is not None
    _wait_for_preview(qtbot, plugin)
    assert plugin._preview_pending is None
    assert plugin._raster_preview


def test_preview_checkbox_and_description(qtbot: QtBot, window: LandmarkWarpWindow, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(READER_CONFIG, "show_transformed", True)
    plugin = window.plugin
    assert "at least 3" in plugin.preview_info.text()
    _place_landmarks(plugin)
    plugin._on_run()
    assert "affine transform at full resolution" in plugin.preview_info.text()
    plugin.model_choice.setCurrentText("tps (non-linear)")
    plugin._on_run()
    _wait_for_preview(qtbot, plugin)
    assert "tps model at reduced resolution" in plugin.preview_info.text()

    plugin.preview_check.setChecked(False)
    assert not plugin.transformed_moving_image_layer.visible
    assert READER_CONFIG.show_transformed is False
    plugin.on_toggle_transformed_visibility()  # shortcut V
    assert plugin.preview_check.isChecked()
    assert READER_CONFIG.show_transformed is True
    assert plugin.transformed_moving_image_layer.visible

    # an unmatched point keeps the last fit in the preview and says so
    plugin._update_layer_points(plugin.moving_points_layer, plugin.moving_points_layer.data[:-1])
    plugin._on_run()
    assert "last complete fit" in plugin.preview_info.text()


def test_generate_fiducials_button_is_hidden(window: LandmarkWarpWindow) -> None:
    assert window.plugin.guess_btn.isHidden()


def test_detection_uses_selected_channels(window: LandmarkWarpWindow, monkeypatch: MonkeyPatch) -> None:
    plugin = window.plugin
    fixed = _reader((160, 200), "fixed.ome.tiff", rgb=True, channels=("RGB",))
    moving = _reader((170, 220), "moving.ome.tiff", channels=("DAPI", "GFP", "CD31"))
    monkeypatch.setattr(plugin, "get_current_fixed_reader", lambda: fixed)
    monkeypatch.setattr(plugin, "get_current_moving_reader", lambda: moving)
    plugin._update_channel_choices()
    # RGB images are detected on all colors, so there is nothing to choose
    assert [plugin.fixed_channel_choice.itemText(i) for i in range(plugin.fixed_channel_choice.count())] == ["RGB"]
    assert not plugin.fixed_channel_choice.isEnabled()
    assert plugin.moving_channel_choice.currentText() == "DAPI"
    assert plugin.moving_channel_choice.isEnabled()
    plugin.moving_channel_choice.setCurrentText("GFP")
    assert plugin.WARP_CONFIG.channel_moving == "GFP"

    calls: list[tuple] = []
    signal = SimpleNamespace(connect=lambda _callback: None)
    worker = SimpleNamespace(returned=signal, errored=signal)
    monkeypatch.setattr(dialog_warp, "create_worker", lambda func, *args, **kwargs: calls.append(args) or worker)
    monkeypatch.setattr(plugin, "_start_worker", lambda *args: None)
    plugin.on_detect_landmarks()
    fixed_image, moving_image = calls[0]
    assert fixed_image.channel is None
    assert moving_image.channel == 1

    # the remembered channel is reselected for another image that has it, and ignored otherwise
    other = _reader((170, 220), "other.ome.tiff", channels=("CD31", "GFP"))
    monkeypatch.setattr(plugin, "get_current_moving_reader", lambda: other)
    plugin._update_channel_choices()
    assert plugin.moving_channel_choice.currentText() == "GFP"
    assert plugin._channel_index(other, "GFP") == 1
    single = _reader((170, 220), "single.ome.tiff")
    monkeypatch.setattr(plugin, "get_current_moving_reader", lambda: single)
    plugin._update_channel_choices()
    assert plugin.moving_channel_choice.currentText() == "C01"
    assert plugin.WARP_CONFIG.channel_moving == "GFP"


def test_warp_settings_persist(qtbot: QtBot, warp_config_dir: Path, monkeypatch: MonkeyPatch) -> None:
    window = LandmarkWarpWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    plugin = window.plugin
    # display and path settings stay shared with the Fiducials App
    assert window.CONFIG is plugin.CONFIG is config.get_register_config()
    plugin.model_choice.setCurrentText("bspline (non-linear)")
    plugin.detector_choice.setCurrentText("orb")
    plugin.matcher_choice.setCurrentText("mutual")
    plugin.selection_choice.setCurrentText("ransac")
    plugin.moving_preprocessing.setCurrentText("invert")
    plugin.max_side_choice.setCurrentText("4096")
    plugin.max_features_spin.setValue(10000)
    plugin.ransac_threshold_spin.setValue(8)
    plugin.min_inliers_spin.setValue(5)
    plugin.max_landmarks.setValue(50)
    assert (warp_config_dir / WarpConfig.USER_CONFIG_FILENAME).exists()

    # a new session reads the saved settings
    monkeypatch.setattr(config, "WARP_CONFIG", None)
    restored = LandmarkWarpWindow(None, run_check_version=False)
    qtbot.addWidget(restored)
    plugin = restored.plugin
    assert plugin.model_choice.currentText() == "bspline (non-linear)"
    assert plugin.detector_choice.currentText() == "orb"
    assert plugin.matcher_choice.currentText() == "mutual"
    assert not plugin.ratio_spin.isEnabled()
    assert plugin.selection_choice.currentText() == "ransac"
    assert plugin.fixed_preprocessing.currentText() == "intensity"
    assert plugin.moving_preprocessing.currentText() == "invert"
    assert plugin._detection_kwargs()["max_side"] == 4096
    assert plugin.max_features_spin.value() == 10000
    assert plugin.ransac_threshold_spin.value() == pytest.approx(8)
    assert plugin.min_inliers_spin.value() == 5
    assert plugin.max_landmarks.value() == 50


def test_closing_last_fixed_image_clears_channels(qtbot: QtBot, warp_config_dir: Path) -> None:
    import image2image_io.readers  # noqa: F401  # resolves a circular import of the wrapper module
    from image2image_io.wrapper import ImageWrapper

    window = LandmarkWarpWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    plugin = window.plugin
    plugin.fixed_channel_choice.addItems(["DAPI", "GFP"])
    # the dataset dialog keeps an empty wrapper after its last image is removed
    plugin.fixed_model.wrapper = ImageWrapper(None)
    plugin.on_close_fixed(plugin.fixed_model)
    assert plugin.get_current_fixed_reader() is None
    assert plugin.fixed_channel_choice.count() == 0


def test_label_settings_apply_in_warp_app(qtbot: QtBot, warp_config_dir: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(config.RegisterConfig, "USER_CONFIG_DIR", warp_config_dir)
    window = LandmarkWarpWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    plugin = window.plugin
    plugin._update_layer_points(plugin.fixed_points_layer, np.array([[10.0, 10.0], [20.0, 30.0]]), block=True)
    size = plugin.text_size.value() + 7
    plugin.text_size.setValue(size)
    plugin.on_update_text(refresh=True)
    assert plugin.fixed_points_layer.text.size == size

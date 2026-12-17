"""Landmark Warp app."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from image2image_reg.workflows.fiducial import FiducialTransform, fit_landmarks, load_landmarks
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot

from image2image.qt import dialog_warp
from image2image.qt.dialog_warp import LandmarkTableDialog, LandmarkWarpWindow, linear_display_affine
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
def window(qtbot: QtBot, monkeypatch: MonkeyPatch) -> LandmarkWarpWindow:
    window = LandmarkWarpWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    plugin = window.plugin
    fixed = SimpleNamespace(image_shape=(160, 200), resolution=1.0, path=Path("fixed.ome.tiff"))
    moving = SimpleNamespace(image_shape=(170, 220), resolution=1.0, path=Path("moving.ome.tiff"))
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


def test_warp_window_fits_and_previews_linear_and_tps(window: LandmarkWarpWindow) -> None:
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

    plugin.nonlinear_choice.setCurrentText("tps")
    plugin._on_run()
    assert plugin.landmark_fit.transform.tps is not None
    assert plugin.landmark_fit.errors.max() < 0.5
    assert plugin._raster_preview
    assert plugin.transformed_moving_image_layer.data.shape == (160, 200)

    plugin.nonlinear_choice.setCurrentText("none")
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
    plugin.nonlinear_choice.setCurrentText("tps")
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

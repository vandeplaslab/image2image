"""Tests for automatic mask generation in the Elastix mask dialog."""

from __future__ import annotations

import threading
import typing as ty
from collections import OrderedDict, defaultdict
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import qtextra.helpers as hp
from image2image_io.readers.array_reader import ArrayImageReader
from image2image_reg.models import Modality, Preprocessing
from image2image_reg.utils.preprocessing import preprocess_preview
from qtextraplot._napari.image.components.viewer_model import Viewer

from image2image.qt._wsi._mask import MaskDialog, simplify_polygon
from image2image.qt.dialog_elastix import ImageElastixPlugin

EXPAND_UM = 200.0
SIMPLIFY_UM = 5.0


def _make_dialog(reader: ArrayImageReader, modality: Modality) -> ty.Any:
    """Create a minimal stand-in for `MaskDialog` that uses real napari layers without a Qt canvas."""
    viewer = Viewer()
    parent = SimpleNamespace(
        data_model=SimpleNamespace(get_wrapper=lambda: SimpleNamespace(get_reader_for_path=lambda _path: reader)),
        _image_cache=OrderedDict(),
        _image_cache_lock=threading.Lock(),
    )
    parent._read_image = partial(ImageElastixPlugin._read_image, parent)
    parent._read_and_preprocess = partial(ImageElastixPlugin._read_and_preprocess, parent)

    class MaskDialogHarness:
        MASK_NAME = MaskDialog.MASK_NAME
        MASK_OR_CROP = MaskDialog.MASK_OR_CROP
        MAX_SHAPES = MaskDialog.MAX_SHAPES
        mask_layer = MaskDialog.mask_layer
        _get_crop_area_for_index = MaskDialog._get_crop_area_for_index
        _transform_to_preprocessing = MaskDialog._transform_to_preprocessing
        evt_mask = SimpleNamespace(emit=lambda _modality: None)
        view = SimpleNamespace(
            viewer=viewer,
            layers=viewer.layers,
            widget=SimpleNamespace(canvas=SimpleNamespace(layer_to_visual=defaultdict(SimpleNamespace))),
            select_one_layer=lambda layer: setattr(viewer.layers.selection, "active", layer),
        )
        _parent = parent
        current_modality = modality
        auto_expand = SimpleNamespace(value=lambda: EXPAND_UM)
        auto_min_size = SimpleNamespace(value=lambda: 100.0)
        auto_smooth = SimpleNamespace(value=lambda: 20.0)
        auto_simplify = SimpleNamespace(value=lambda: SIMPLIFY_UM)

        def on_update_crop_from_canvas(self, _event: ty.Any = None) -> None:
            """Ignore canvas events."""

    return MaskDialogHarness()


@pytest.mark.parametrize(
    "spatial",
    [{}, {"rotate_counter_clockwise": 90}, {"flip": "h"}, {"translate_x": 300, "translate_y": -200}],
)
def test_auto_generate_mask_follows_preprocessing(spatial: dict) -> None:
    """The stored mask should match the tissue in the pre-processed image (channel selection + spatial changes)."""
    array = np.zeros((2, 3000, 4000), dtype=np.uint16)
    array[1, 500:1500, 500:2000] = 1000  # tissue in the selected channel
    array[0, 2000:2900, 3000:3900] = 1000  # structure in a channel that is not selected
    reader = ArrayImageReader("test", array, resolution=1.0)
    preprocessing = Preprocessing.fluorescence(channel_names=reader.channel_names, channel_indices=[1], **spatial)
    modality = Modality(name="mask", path="test.tif", pixel_size=1.0, preprocessing=preprocessing)
    dialog = _make_dialog(reader, modality)

    MaskDialog.on_auto_generate_mask(dialog)
    assert dialog.mask_layer.shape_type == ["polygon"]
    MaskDialog.on_associate_mask_with_modality(dialog, modality)
    (xy,) = modality.preprocessing.mask_polygon.xy

    # independently locate the tissue in the full-resolution pre-processed image
    full, _ = preprocess_preview(reader.pyramid[0], reader.is_rgb, reader.resolution, preprocessing, resize=False)
    ys, xs = np.nonzero(full > full.max() / 2)
    expand_px = EXPAND_UM / reader.resolution
    tolerance = 10
    assert abs(xy[:, 0].min() - max(0, xs.min() - expand_px)) < tolerance
    assert abs(xy[:, 0].max() - min(full.shape[1] - 1, xs.max() + expand_px)) < tolerance
    assert abs(xy[:, 1].min() - max(0, ys.min() - expand_px)) < tolerance
    assert abs(xy[:, 1].max() - min(full.shape[0] - 1, ys.max() + expand_px)) < tolerance


@pytest.mark.parametrize("invert_intensity", [True, False])
def test_auto_generate_mask_brightfield(invert_intensity: bool) -> None:
    """Dark tissue on a light background should be detected whether or not the intensity is inverted."""
    array = np.full((3000, 4000, 3), 240, dtype=np.uint8)
    array[500:1500, 500:2000] = (190, 110, 170)
    reader = ArrayImageReader("test", array, resolution=1.0)
    preprocessing = Preprocessing.brightfield(invert_intensity=invert_intensity)
    modality = Modality(name="mask", path="test.tif", pixel_size=1.0, preprocessing=preprocessing)
    dialog = _make_dialog(reader, modality)

    MaskDialog.on_auto_generate_mask(dialog)
    MaskDialog.on_associate_mask_with_modality(dialog, modality)
    (xy,) = modality.preprocessing.mask_polygon.xy
    tolerance = 10
    assert abs(xy[:, 0].min() - (500 - EXPAND_UM)) < tolerance
    assert abs(xy[:, 0].max() - (2000 + EXPAND_UM)) < tolerance
    assert abs(xy[:, 1].min() - (500 - EXPAND_UM)) < tolerance
    assert abs(xy[:, 1].max() - (1500 + EXPAND_UM)) < tolerance


def test_auto_generate_mask_blank_image_leaves_layer_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A blank image should warn and keep the current shapes."""
    toasts = []
    monkeypatch.setattr(hp, "toast", lambda *args, **kwargs: toasts.append(args))
    reader = ArrayImageReader("test", np.zeros((500, 500), dtype=np.uint8), resolution=1.0)
    preprocessing = Preprocessing.fluorescence(channel_names=reader.channel_names, channel_indices=[0])
    modality = Modality(name="mask", path="test.tif", pixel_size=1.0, preprocessing=preprocessing)
    dialog = _make_dialog(reader, modality)

    MaskDialog.on_auto_generate_mask(dialog)
    assert len(dialog.mask_layer.data) == 0
    assert len(toasts) == 1


def test_simplify_polygon() -> None:
    """Densely sampled outlines lose vertices while staying within the tolerance."""
    angles = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    circle = np.column_stack([500 + 400 * np.sin(angles), 500 + 400 * np.cos(angles)])
    simplified = simplify_polygon(circle, 5.0)
    assert 3 <= len(simplified) < 100
    radii = np.hypot(simplified[:, 0] - 500, simplified[:, 1] - 500)
    assert np.all(np.abs(radii - 400) <= 5.0 + 1e-6)
    # disabled or degenerate input is returned unchanged
    np.testing.assert_array_equal(simplify_polygon(circle, 0), circle)
    triangle = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 0.0]])
    np.testing.assert_array_equal(simplify_polygon(triangle, 100), triangle)


def test_simplify_shapes_keeps_rectangles() -> None:
    """Simplifying the mask layer reduces polygon vertices and leaves rectangles untouched."""
    reader = ArrayImageReader("test", np.zeros((500, 500), dtype=np.uint8), resolution=1.0)
    preprocessing = Preprocessing.fluorescence(channel_names=reader.channel_names, channel_indices=[0])
    modality = Modality(name="mask", path="test.tif", pixel_size=1.0, preprocessing=preprocessing)
    dialog = _make_dialog(reader, modality)
    angles = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    circle = np.column_stack([200 + 100 * np.sin(angles), 200 + 100 * np.cos(angles)])
    rectangle = np.array([[0.0, 0.0], [0.0, 50.0], [50.0, 50.0], [50.0, 0.0]])
    dialog.mask_layer.data = [(circle, "polygon"), (rectangle, "rectangle")]

    MaskDialog.on_simplify_shapes(dialog)
    assert dialog.mask_layer.shape_type == ["polygon", "rectangle"]
    assert len(dialog.mask_layer.data[0]) < len(circle)
    np.testing.assert_allclose(dialog.mask_layer.data[1], rectangle)


def test_auto_mask_settings_persist(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Automatic mask options are read from and stored in the app config."""
    from image2image.qt.dialog_elastix import ImageElastixWindow

    window = ImageElastixWindow(None)
    qtbot.addWidget(window)
    config = window.plugin.CONFIG
    saved: list[float] = []
    monkeypatch.setattr(type(config), "save", lambda self: saved.append(self.mask_simplify))
    for name in ("mask_expand", "mask_min_size", "mask_smooth", "mask_simplify"):
        monkeypatch.setattr(config, name, getattr(config, name))  # restore singleton on teardown
    config.mask_expand = 350.0

    window.plugin.on_open_mask_dialog()
    dialog = window.plugin._mask_dlg
    assert dialog.auto_expand.value() == 350.0
    dialog.auto_simplify.setValue(40.0)
    assert config.mask_simplify == 40.0
    assert saved[-1] == 40.0

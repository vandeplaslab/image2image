"""Tests for automatic mask generation in the Elastix mask dialog."""

from __future__ import annotations

import typing as ty
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import qtextra.helpers as hp
from image2image_io.readers.array_reader import ArrayImageReader
from image2image_reg.models import Modality, Preprocessing
from qtextraplot._napari.image.components.viewer_model import Viewer

from image2image.qt._wsi._mask import MaskDialog


def _make_dialog(reader: ArrayImageReader, modality: Modality) -> ty.Any:
    """Create a minimal stand-in for `MaskDialog` that uses real napari layers without a Qt canvas."""
    viewer = Viewer()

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
        _parent = SimpleNamespace(
            data_model=SimpleNamespace(get_wrapper=lambda: SimpleNamespace(get_reader_for_path=lambda _path: reader))
        )
        current_modality = modality
        auto_expand = SimpleNamespace(value=lambda: 200.0)
        auto_min_size = SimpleNamespace(value=lambda: 500.0)
        auto_smooth = SimpleNamespace(value=lambda: 50.0)

        def on_update_crop_from_canvas(self, _event: ty.Any = None) -> None:
            """Ignore canvas events."""

    return MaskDialogHarness()


def test_auto_generate_mask_matches_tissue_in_full_resolution_pixels() -> None:
    """Generated polygons should cover the tissue (plus expansion) once stored in full-resolution pixels."""
    array = np.zeros((2, 6000, 8000), dtype=np.uint16)
    array[0, 1000:4000, 2000:6000] = 1000
    reader = ArrayImageReader("test", array, resolution=0.5)
    modality = Modality(name="mask", path="test.tif", pixel_size=0.5, preprocessing=Preprocessing())
    dialog = _make_dialog(reader, modality)

    MaskDialog.on_auto_generate_mask(dialog)
    assert len(dialog.mask_layer.data) == 1
    assert dialog.mask_layer.shape_type == ["polygon"]

    MaskDialog.on_associate_mask_with_modality(dialog, modality)
    (xy,) = modality.preprocessing.mask_polygon.xy
    # tissue spans x 2000-6000, y 1000-4000 px; expansion of 200 um == 400 px at 0.5 um/px
    tolerance = 10
    assert abs(xy[:, 0].min() - 1600) < tolerance
    assert abs(xy[:, 0].max() - 6400) < tolerance
    assert abs(xy[:, 1].min() - 600) < tolerance
    assert abs(xy[:, 1].max() - 4400) < tolerance


def test_auto_generate_mask_blank_image_leaves_layer_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A blank image should warn and keep the current shapes."""
    toasts = []
    monkeypatch.setattr(hp, "toast", lambda *args, **kwargs: toasts.append(args))
    reader = ArrayImageReader("test", np.zeros((500, 500), dtype=np.uint8), resolution=1.0)
    modality = Modality(name="mask", path="test.tif", pixel_size=1.0, preprocessing=Preprocessing())
    dialog = _make_dialog(reader, modality)

    MaskDialog.on_auto_generate_mask(dialog)
    assert len(dialog.mask_layer.data) == 0
    assert len(toasts) == 1

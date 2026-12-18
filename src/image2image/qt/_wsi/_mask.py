"""Mask dialog."""

from __future__ import annotations

import typing as ty
from contextlib import contextmanager, suppress
from functools import partial
from math import ceil, floor

import numpy as np
import qtextra.helpers as hp
from image2image_reg.models import Modality, Preprocessing
from loguru import logger
from napari._qt.layer_controls.qt_shapes_controls import QtShapesControls as _QtShapesControls
from napari.layers import Image, Shapes
from napari.layers.shapes._shapes_constants import Box
from natsort import natsorted
from qtextra.utils.utilities import connect
from qtextra.widgets.qt_dialog import QtFramelessTool
from qtpy.QtCore import QEvent, Qt, Signal
from qtpy.QtWidgets import QLayout
from superqt.utils import qthrottled

from image2image.utils.utilities import (
    MICROMETER_UNITS,
    init_shapes_layer,
    open_docs,
    replace_shapes_layer_controls,
)

if ty.TYPE_CHECKING:
    from image2image_io.readers import BaseReader
    from qtextraplot._napari.image.wrapper import NapariImageView

    from image2image.qt.dialog_elastix import ImageElastixWindow


logger = logger.bind(src="MaskDialog")


def get_transform_mask(modality: Modality) -> bool:
    """Transform mask for modality."""
    pre = modality.preprocessing
    return pre.translate_x == 0 and pre.translate_y == 0 and pre.rotate_counter_clockwise == 0


def simplify_polygon(yx: np.ndarray, tolerance: float) -> np.ndarray:
    """Reduce the number of vertices of a polygon.

    Parameters
    ----------
    yx : np.ndarray
        (N, 2) array of polygon vertices.
    tolerance : float
        Maximum distance between the original and simplified outline, in the units of `yx`. Values <= 0 disable
        simplification.

    Returns
    -------
    np.ndarray
        Simplified (M, 2) array of vertices, or the original array if it could not be simplified into a valid polygon.
    """
    from shapely.geometry import Polygon

    yx = np.asarray(yx, dtype=np.float64)
    if tolerance <= 0 or len(yx) <= 3:
        return yx
    simplified = Polygon(yx).simplify(tolerance, preserve_topology=True)
    if not isinstance(simplified, Polygon) or simplified.is_empty:
        return yx
    coords = np.asarray(simplified.exterior.coords)[:-1]  # drop closing vertex
    return coords if len(coords) >= 3 else yx


def get_affine(reader: BaseReader, preprocessing: Preprocessing) -> tuple[np.ndarray, np.ndarray]:
    """Get affine matrix for preprocessing."""
    from image2image.utils.transform import combined_transform

    if preprocessing is None:
        return np.eye(3), np.eye(3)

    shape = reader.image_shape
    scale = reader.scale_for_pyramid(-1)
    affine = combined_transform(
        shape,
        scale,
        preprocessing.rotate_counter_clockwise,
        (preprocessing.translate_y, preprocessing.translate_x),
        flip_lr=preprocessing.flip == "h",
        flip_ud=preprocessing.flip == "v",
    )
    return affine, np.linalg.inv(affine)


class QtShapesControls(_QtShapesControls):
    """Slightly modified controls."""

    DISABLE_POLYGON = False

    def _on_editable_or_visible_change(self) -> None:
        """Receive layer model editable/visible change event & enable/disable buttons."""
        super()._on_editable_or_visible_change()
        with suppress(AttributeError):
            hp.disable_widgets(
                self.line_button,
                self.path_button,
                self.ellipse_button,
                self.polyline_button,
                self.polygon_lasso_button,
                self.transform_button,
                disabled=True,
            )
            if self.DISABLE_POLYGON:
                hp.disable_widgets(
                    self.polygon_button,
                    self.vertex_insert_button,
                    self.vertex_remove_button,
                    self.direct_button,
                    disabled=True,
                )


class ShapesDialog(QtFramelessTool):
    """Dialog to mask a group."""

    HIDE_WHEN_CLOSE = False

    _editing = False
    is_showing = False

    TITLE: str
    INFO_LABEL: str
    MASK_OR_CROP: str
    MASK_NAME: str = "Mask"
    MAX_SHAPES: int = -1

    evt_mask = Signal(object)
    evt_preview_transform_preprocessing = Signal(Modality, Preprocessing)

    def __init__(self, parent: ImageElastixWindow | None):
        super().__init__(parent)
        self._parent = parent
        self.setMinimumWidth(400)
        self.setMinimumHeight(300)
        self.on_update_modality_options()
        self.on_show_mask()

    def on_update_modality_options(self) -> None:
        """Update list of available modalities."""
        current = self.slide_choice.currentText()
        options = natsorted(self._parent.registration_model.get_image_modalities(with_attachment=False))
        hp.combobox_setter(self.slide_choice, items=options, set_item=current)
        current = self.copy_from_choice.currentText()
        hp.combobox_setter(self.copy_from_choice, items=options, set_item=current)

    @property
    def view(self) -> NapariImageView:
        """Registration model."""
        return self._parent.view

    @contextmanager
    def _editing_crop(self):
        self._editing = True
        yield
        self._editing = False

    @property
    def mask_layer(self) -> Shapes:
        """Return the shapes layer with vertices in canvas micrometers."""
        if self.MASK_NAME not in self.view.layers:
            layer = self.view.viewer.add_shapes(
                None,
                edge_width=5,
                name=self.MASK_NAME,
                face_color="green",
                edge_color="white",
                opacity=0.5,
                units=MICROMETER_UNITS,
            )
            visual = self.view.widget.canvas.layer_to_visual[layer]
            init_shapes_layer(layer, visual)
            connect(self.mask_layer.events.set_data, self.on_update_crop_from_canvas, state=True)
        layer = self.view.layers[self.MASK_NAME]
        if hasattr(self, "layer_controls"):
            controls = replace_shapes_layer_controls(self.layer_controls, layer)
            if controls is not self.layer_controls:
                controls.DISABLE_POLYGON = self.MASK_OR_CROP == "crop"
                controls.installEventFilter(self)
                self.layer_controls = controls
        self.view.select_one_layer(layer)
        return layer

    @property
    def current_modality(self) -> Modality | None:
        """Currently visible modality."""
        name = self.slide_choice.currentText()
        if name:
            modality = self._parent.registration_model.modalities[name]
            return modality
        return None

    def is_current_masked(self) -> bool:
        """Check if current modality is masked."""
        modality = self.current_modality
        if modality:
            return modality.preprocessing.is_masked() if self.MASK_OR_CROP == "mask" else modality.is_cropped()
        return False

    def _get_default_crop_area(self) -> tuple[int, int, int, int]:
        (_, y, x) = self.view.viewer.scene.camera.center
        top, bottom = y - 4096, y + 4096
        left, right = x - 4096, x + 4096
        return max(0, left), max(0, right), max(0, top), max(0, bottom)

    @qthrottled(timeout=500, leading=False)
    def on_update_crop_from_canvas(self, _evt: ty.Any = None) -> None:
        """Update crop values."""
        self._update_crop_from_canvas()

    def _update_crop_from_canvas(self) -> None:
        if self._editing:
            return
        n = len(self.mask_layer.data)
        if n == 0:
            return
        if self.auto_update.isChecked() and self.is_current_masked():
            self.on_associate_mask_with_modality()

    def _get_crop_area_for_index(
        self,
    ) -> ty.Generator[tuple[str | None, int, int, int, int, np.ndarray | None], None, None]:
        """Return crop area."""
        n = len(self.mask_layer.data)
        if n == 0:
            return None, 0, 0, 0, 0, None

        for index in range(n):
            if self.MAX_SHAPES != -1 and n > self.MAX_SHAPES:
                hp.notification(
                    hp.get_main_window(), "Cannot add more shapes", "Maximum number of shapes reached", icon="error"
                )
                break
            array = self.mask_layer.data[index]
            shape_type = self.mask_layer.shape_type[index]
            rect = self.mask_layer.interaction_box(index)
            rect = rect[Box.LINE_HANDLE]
            xmin, xmax = np.min(rect[:, 1]), np.max(rect[:, 1])
            xmin = max(0, xmin)
            ymin, ymax = np.min(rect[:, 0]), np.max(rect[:, 0])
            ymin = max(0, ymin)
            yield shape_type, floor(xmin), ceil(xmax), floor(ymin), ceil(ymax), array

    def on_show_mask(self) -> None:
        """Show mask."""
        self._parent._move_layer(self.view, self.mask_layer, select=True)
        with suppress(TypeError):
            self.mask_layer.visible = True

    def on_hide_mask(self) -> None:
        """Hide current mask."""
        self._parent.view.remove_layer(self.mask_layer)
        layers: list[Image] = self.view.get_layers_of_type(Image)
        if layers:
            self.view.select_one_layer(layers[0])

    def on_remove_mask(self) -> None:
        """Remove mask."""
        self.view.remove_layer(self.mask_layer)

    def show(self):
        """Show dialog."""
        self.is_showing = True
        self.on_update_modality_options()
        self.on_show_mask()
        self.on_select_modality()
        self.on_select_copy_modality()
        self._parent.on_hide_not_previewed_modalities()
        super().show()

    def hide(self):
        """Hide dialog."""
        self.is_showing = False
        self.on_hide_mask()
        super().hide()

    def _transform_from_preprocessing(self, modality: Modality) -> list | None:
        """Convert stored masks and crops to canvas micrometers."""
        wrapper = self._parent.data_model.get_wrapper()
        reader = wrapper.get_reader_for_path(modality.path)
        polygon = getattr(modality.preprocessing, f"{self.MASK_OR_CROP}_polygon")
        bbox = getattr(modality.preprocessing, f"{self.MASK_OR_CROP}_bbox")
        # masks are stored in pixels, crops in micrometers
        scale = reader.resolution if self.MASK_OR_CROP == "mask" else 1.0
        if polygon is None:
            if bbox is None:
                return []
            data = []
            for left, top, width, height in zip(bbox.x, bbox.y, bbox.width, bbox.height, strict=False):
                right = left + width
                bottom = top + height
                data.append(
                    (
                        np.asarray([(top, left), (top, right), (bottom, right), (bottom, left)]) * scale,
                        "rectangle",
                    )
                )
            return data
        data = []
        yx = polygon.xy
        if isinstance(yx, list):
            for xy in yx:
                data.append((np.asarray(xy[:, ::-1]) * scale, "polygon"))
        return data

    def _transform_to_preprocessing(
        self, modality: Modality, as_px: bool = True
    ) -> tuple[np.ndarray | None, tuple[int] | None]:
        """Convert canvas micrometers to the preprocessing coordinate system."""
        wrapper = self._parent.data_model.get_wrapper()
        reader = wrapper.get_reader_for_path(modality.path)
        # _, inv_affine = get_affine(reader, modality.preprocessing)
        inv_affine = np.eye(3)
        inv_resolution = reader.inv_resolution if as_px else 1.0
        yx_, bbox_ = [], []
        for shape_type, left, right, top, bottom, yx in self._get_crop_area_for_index():
            if shape_type == "polygon":
                # convert to pixel coordinates and round
                yx = np.dot(inv_affine[:2, :2], yx.T).T + inv_affine[:2, 2]
                yx = yx * inv_resolution
                yx_.append(np.round(yx).astype(np.int32)[:, ::-1])
            else:
                bbox = np.asarray([left, top, (right - left), (bottom - top)])
                bbox_.append(tuple(np.round(bbox * inv_resolution).astype(int)))
        return yx_ or None, bbox_ or None

    def on_select_modality(self, _=None) -> None:
        """Select mask for the currently selected group."""
        modality = self.current_modality
        if modality:
            data = self._transform_from_preprocessing(modality)
            self.mask_layer.data = data or []
            color = self._parent.modality_list.get_color(modality)
            self.slide_color_icon.set_color(color, force=True)
        self._parent.on_hide_not_previewed_modalities()

    def on_select_copy_modality(self, _=None) -> None:
        """Select modality to copy from."""
        modality = self.copy_from_choice.currentText()
        if modality:
            modality = self._parent.registration_model.modalities[modality]
            color = self._parent.modality_list.get_color(modality)
            self.copy_from_color_icon.set_color(color, force=True)

    def on_increment_modality(self, increment_by: int) -> None:
        """Increment modality."""
        count = self.slide_choice.count()
        if not count:
            return
        index = self.slide_choice.currentIndex()
        index = (index + increment_by) % count
        self.slide_choice.setCurrentIndex(index)
        logger.trace(f"Changed modality to {index}")

    def _check_if_has_mask(self, modality: Modality) -> bool:
        """Associate mask with modality at the specified location."""
        raise NotImplementedError("Must implement method")

    def on_associate_mask_with_modality(self, modality: Modality | None = None) -> None:
        """Associate mask with modality at the specified location."""
        raise NotImplementedError("Must implement method")

    def on_dissociate_mask_from_modality(self) -> None:
        """Dissociate mask from modality."""
        raise NotImplementedError("Must implement method")

    def on_copy(self) -> None:
        """Copy mask from another modality."""
        copy_to = self.slide_choice.currentText()
        copy_from = self.copy_from_choice.currentText()
        if copy_to == copy_from:
            hp.toast(self, "Cannot copy mask", "Cannot copy from and to the same modality", icon="warning")
            return
        if copy_from:
            copy_from_modality = self._parent.registration_model.modalities[copy_from]
            if not self._check_if_has_mask(copy_from_modality):
                return
            data = self._transform_from_preprocessing(copy_from_modality)
            if data:
                self.mask_layer.data = data or []
                copy_to_modality = self._parent.registration_model.modalities[copy_to]
                self.on_associate_mask_with_modality(copy_to_modality)
                self.evt_mask.emit(copy_to_modality)
                logger.trace(f"Copied mask from {copy_from} to {copy_to}")

    def on_associate_mask_with_all_modalities(self) -> None:
        """Associate current mask/crop with all modalities."""
        if not hp.confirm(
            self,
            f"Add {self.MASK_OR_CROP} to <b>all</b> modalities?",
            f"Add {self.MASK_OR_CROP} to all",
        ):
            return
        for name in self._parent.registration_model.get_image_modalities(with_attachment=False):
            modality = self._parent.registration_model.modalities[name]
            self.on_associate_mask_with_modality(modality)

    def on_copy_to_all(self) -> None:
        """Copy mask from one modality to all the others."""
        copy_from = self.copy_from_choice.currentText()
        if not copy_from:
            return
        copy_from_modality = self._parent.registration_model.modalities[copy_from]
        has_mask = self._check_if_has_mask(copy_from_modality)
        if not hp.confirm(
            self,
            f"Copy mask from {copy_from} to <b>all other</b> modalities?"
            if has_mask
            else "Would you like to <b>remove</b> mask from <b>all</b> modalities?",
            "Copy mask" if has_mask else "Remove mask",
        ):
            return

        for copy_to in self._parent.registration_model.get_image_modalities(with_attachment=False):
            if copy_to == copy_from:
                continue
            if has_mask:
                data = self._transform_from_preprocessing(copy_from_modality)
                if data:
                    self.mask_layer.data = data or []
                    copy_to_modality = self._parent.registration_model.modalities[copy_to]
                    self.on_associate_mask_with_modality(copy_to_modality)
                    self.evt_mask.emit(copy_to_modality)
            else:
                copy_to_modality = self._parent.registration_model.modalities[copy_to]
                self.on_dissociate_mask_from_modality(copy_to_modality)
                self.evt_mask.emit(copy_to_modality)
            logger.trace(f"Copied mask from {copy_from} to {copy_to}")

    def eventFilter(self, recv, event):
        """Event filter."""
        if event.type() == QEvent.Type.Enter:
            self.mask_layer  # noqa
        return super().eventFilter(recv, event)

    # noinspection PyAttributeOutsideInit
    def make_panel(self) -> QLayout:
        """Make panel."""
        self.layer_controls = QtShapesControls(self.mask_layer)
        self.layer_controls.DISABLE_POLYGON = self.MASK_OR_CROP == "crop"
        self.layer_controls.installEventFilter(self)

        self.slide_choice = hp.make_combobox(self, tooltip="Select modality", func=self.on_select_modality)
        self.slide_color_icon = hp.make_swatch(
            self, "#000000", tooltip="Color of the current modality (for reference only).", size=(14, 14)
        )
        self.slide_color_icon.setEnabled(False)

        self.copy_from_choice = hp.make_combobox(
            self, tooltip="Copy mask from another modality", func=self.on_select_copy_modality
        )
        self.copy_from_color_icon = hp.make_swatch(
            self, "#000000", tooltip="Color of the modality to copy from (for reference only).", size=(14, 14)
        )
        self.copy_from_color_icon.setEnabled(False)

        self.add_btn = hp.make_btn(self, f"Add {self.MASK_OR_CROP}", func=self.on_associate_mask_with_modality)
        self.add_to_all_btn = hp.make_btn(
            self, f"Add {self.MASK_OR_CROP} to all", func=self.on_associate_mask_with_all_modalities
        )
        self.remove_btn = hp.make_btn(self, f"Remove {self.MASK_OR_CROP}", func=self.on_dissociate_mask_from_modality)
        self.auto_update = hp.make_checkbox(self, "", tooltip="Auto-associate mask when making changes", value=True)

        layout = hp.make_form_layout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addRow(self._make_close_handle(self.TITLE)[1])
        layout.addRow(
            hp.make_label(self, self.INFO_LABEL, wrap=True, enable_url=True, alignment=Qt.AlignmentFlag.AlignCenter)
        )
        layout.addRow(hp.make_h_line())
        layout.addRow(self.layer_controls)
        layout.addRow(hp.make_h_line())
        layout.addRow(
            hp.make_label(self, "Modality"),
            hp.make_h_layout(
                self.slide_color_icon,
                self.slide_choice,
                hp.make_qta_btn(
                    self,
                    "chevron_left_circle",
                    func=partial(self.on_increment_modality, increment_by=-1),
                    tooltip="Go to previous modality.",
                    size_preset="normal",
                    standout=True,
                ),
                hp.make_qta_btn(
                    self,
                    "chevron_right_circle",
                    func=partial(self.on_increment_modality, increment_by=1),
                    tooltip="Go to next modality.",
                    size_preset="normal",
                    standout=True,
                ),
                stretch_id=(1,),
                spacing=2,
                alignment=Qt.AlignmentFlag.AlignVCenter,
            ),
        )
        layout.addRow(
            hp.make_label(self, "Copy from"),
            hp.make_h_layout(
                self.copy_from_color_icon,
                self.copy_from_choice,
                hp.make_qta_btn(
                    self,
                    "copy",
                    func=self.on_copy,
                    size_preset="normal",
                    standout=True,
                ),
                hp.make_qta_btn(
                    self,
                    "copy_all",
                    func=self.on_copy_to_all,
                    size_preset="normal",
                    standout=True,
                ),
                spacing=2,
                stretch_id=(1,),
                alignment=Qt.AlignmentFlag.AlignVCenter,
            ),
        )
        layout.addRow(hp.make_h_layout(self.add_btn, self.add_to_all_btn, self.remove_btn))
        layout.addRow(
            hp.make_label(self, "Auto-update"),
            hp.make_h_layout(
                self.auto_update,
                hp.make_url_btn(self, func=lambda: open_docs(dialog=f"{self.MASK_OR_CROP}-maker")),
                stretch_id=(0,),
                spacing=2,
                margin=2,
                alignment=Qt.AlignmentFlag.AlignVCenter,
            ),
        )
        return layout


class MaskDialog(ShapesDialog):
    """Mask dialog."""

    TITLE = "Mask"
    INFO_LABEL = (
        "This dialog allows for you to draw a mask for some (or all) of the images. Masks can be helpful"
        " in registration problems by focusing on a specific region of interest."
    )
    MASK_OR_CROP = "mask"

    def _check_if_has_mask(self, modality: Modality) -> bool:
        """Check if modality has mask."""
        if not modality.preprocessing.is_masked():
            hp.toast(self, "Cannot copy mask", "No mask associated with this modality", icon="warning")
            return False
        return True

    def on_associate_mask_with_modality(self, modality: Modality | None = None) -> None:
        """Associate mask with modality at the specified location."""
        modality = modality or self.current_modality
        if not modality:
            return
        yx, bbox = self._transform_to_preprocessing(modality, as_px=True)
        if yx is not None:
            modality.preprocessing.use_mask = True
            modality.preprocessing.mask_polygon = yx
            modality.preprocessing.mask_bbox = None
            kind = "polygon"
        elif bbox is not None:
            modality.preprocessing.use_mask = True
            modality.preprocessing.mask_bbox = bbox
            modality.preprocessing.mask_polygon = None
            kind = "bbox"
        else:
            modality.preprocessing.use_mask = False
            kind = "none"
        modality.preprocessing.transform_mask = False
        logger.trace(f"Added mask for modality {modality.name} to {kind}")
        self.evt_mask.emit(modality)

    def on_dissociate_mask_from_modality(self, modality: Modality | None = None) -> None:
        """Dissociate mask from modality."""
        modality = modality or self.current_modality
        if not modality:
            return
        modality.preprocessing.mask_polygon = None
        modality.preprocessing.mask_bbox = None
        self.mask_layer.data = []
        logger.trace(f"Removed mask for modality {modality.name}")
        self.evt_mask.emit(modality)

    def on_auto_generate_mask(self) -> None:
        """Automatically generate a coarse tissue mask for the current modality and show it as editable polygons.

        The mask is computed on the pre-processed thumbnail (channel selection, intensity adjustments, flip, rotation,
        translation, etc.), so it is in the same coordinate system as the pre-processed preview and drawn masks.
        """
        from image2image_reg.enums import ImageType
        from image2image_reg.utils.mask import generate_tissue_mask, mask_to_polygons

        modality = self.current_modality
        if not modality:
            return
        if len(self.mask_layer.data) and not hp.confirm(
            self, "Replace the current shapes with an automatically generated mask?", "Replace shapes"
        ):
            return
        reader = self._parent.data_model.get_wrapper().get_reader_for_path(modality.path)
        preprocessing = modality.preprocessing
        image, (resolution, _) = self._parent._read_and_preprocess(reader, -1, preprocessing)
        mask = generate_tissue_mask(
            image,
            # light-background images (e.g. brightfield) have dark tissue unless the intensity is inverted
            dark_tissue=(preprocessing.image_type == ImageType.LIGHT) != preprocessing.invert_intensity,
            expand_px=self.auto_expand.value() / resolution,
            min_size_px=self.auto_min_size.value() / resolution,
            smooth_px=self.auto_smooth.value() / resolution,
        )
        fraction = mask.mean()
        if fraction == 0 or fraction > 0.95:
            hp.toast(
                self,
                "Could not generate mask",
                "No tissue was detected." if fraction == 0 else "The mask covers (almost) the entire image.",
                icon="warning",
            )
            return
        tolerance = self.auto_simplify.value()
        self.mask_layer.data = [
            (simplify_polygon(yx * resolution, tolerance), "polygon") for yx in mask_to_polygons(mask)
        ]
        logger.trace(f"Generated mask for modality {modality.name} ({fraction:.1%} of image)")

    def on_simplify_shapes(self) -> None:
        """Simplify the polygons in the mask layer to reduce the number of vertices."""
        layer = self.mask_layer
        if not len(layer.data):
            return
        tolerance = self.auto_simplify.value()
        n_before = sum(len(yx) for yx in layer.data)
        data = [
            (simplify_polygon(yx, tolerance) if shape_type == "polygon" else yx, shape_type)
            for yx, shape_type in zip(layer.data, layer.shape_type, strict=True)
        ]
        layer.data = data
        n_after = sum(len(yx) for yx, _ in data)
        logger.trace(f"Simplified mask shapes from {n_before} to {n_after} vertices")

    def on_update_config(self, _: ty.Any = None) -> None:
        """Store the automatic mask options in the app config."""
        self._parent.CONFIG.update(
            mask_expand=self.auto_expand.value(),
            mask_min_size=self.auto_min_size.value(),
            mask_smooth=self.auto_smooth.value(),
            mask_simplify=self.auto_simplify.value(),
        )

    # noinspection PyAttributeOutsideInit
    def make_panel(self) -> QLayout:
        """Make panel."""
        layout = super().make_panel()
        config = self._parent.CONFIG
        self.auto_expand = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=10_000,
            step_size=50,
            value=config.mask_expand,
            n_decimals=0,
            suffix=" um",
            tooltip="Distance by which the mask extends beyond the detected tissue.",
            func=self.on_update_config,
        )
        self.auto_min_size = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=10_000,
            step_size=50,
            value=config.mask_min_size,
            n_decimals=0,
            suffix=" um",
            tooltip="Objects smaller than a square with this side length are removed.",
            func=self.on_update_config,
        )
        self.auto_smooth = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=1_000,
            step_size=10,
            value=config.mask_smooth,
            n_decimals=0,
            suffix=" um",
            tooltip="Amount of smoothing; larger values give coarser masks and merge nearby fragments.",
            func=self.on_update_config,
        )
        self.auto_simplify = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=1_000,
            step_size=5,
            value=config.mask_simplify,
            n_decimals=0,
            suffix=" um",
            special_value="Off",
            tooltip="Maximum distance between the simplified and original outline. Larger values give fewer vertices"
            " (smaller files) but less precise masks. Applied to automatically generated masks and when clicking"
            " 'Simplify shapes'.",
            func=self.on_update_config,
        )
        self.simplify_btn = hp.make_btn(
            self,
            "Simplify shapes",
            func=self.on_simplify_shapes,
            tooltip="Reduce the number of vertices of the current polygons using the 'Simplification' tolerance."
            " Rectangles are not changed.",
        )
        self.auto_btn = hp.make_btn(
            self,
            "Auto-generate mask",
            func=self.on_auto_generate_mask,
            tooltip="Generate a coarse tissue mask for the current modality from its pre-processed image (channel"
            " selection, intensity adjustments, rotation, translation, etc.). The shapes can be edited afterwards"
            " and are associated with the modality using 'Add mask' (or automatically if already masked).",
        )
        # insert below the title and info label (rows 0 and 1), above the shape controls
        row = 2
        layout.insertRow(row, hp.make_h_line_with_text("Automatic mask", self))
        layout.insertRow(row + 1, hp.make_label(self, "Expansion"), self.auto_expand)
        layout.insertRow(row + 2, hp.make_label(self, "Min. object size"), self.auto_min_size)
        layout.insertRow(row + 3, hp.make_label(self, "Smoothing"), self.auto_smooth)
        layout.insertRow(row + 4, hp.make_label(self, "Simplification"), self.auto_simplify)
        layout.insertRow(row + 5, hp.make_h_layout(self.auto_btn, self.simplify_btn))
        return layout


class CropDialog(ShapesDialog):
    """Mask dialog."""

    TITLE = "Crop"
    INFO_LABEL = (
        "This dialog allows for you draw a shape for some (or all) of the images. This can be helpful"
        " by cropping the image ahead of registration."
    )
    MASK_OR_CROP = "crop"
    MAX_SHAPES = 1

    def _check_if_has_mask(self, modality: Modality) -> bool:
        """Check if modality has mask."""
        if not modality.preprocessing.is_cropped():
            hp.toast(self, "Cannot copy mask", "No crop associated with this modality", icon="warning")
            return False
        return True

    def on_associate_mask_with_modality(self, modality: Modality | None = None) -> None:
        """Associate mask with modality at the specified location."""
        modality = modality or self.current_modality
        if not modality:
            return
        yx, bbox = self._transform_to_preprocessing(modality, as_px=False)
        if yx is not None and bbox is not None:
            hp.warn(self, "Cannot have both polygon and bbox for crop")
            return
        if yx is not None:
            modality.preprocessing.use_crop = True
            modality.preprocessing.crop_polygon = yx
            modality.preprocessing.crop_bbox = None
            kind = "polygon"
        elif bbox is not None:
            modality.preprocessing.use_crop = True
            modality.preprocessing.crop_bbox = bbox
            modality.preprocessing.crop_polygon = None
            kind = "bbox"
        else:
            modality.preprocessing.use_crop = False
            kind = "none"
        modality.preprocessing.transform_mask = False
        logger.trace(f"Added crop for modality {modality.name} to {kind}")
        if yx is not None or bbox is not None:
            self.evt_preview_transform_preprocessing.emit(modality, modality.preprocessing)
        self.evt_mask.emit(modality)

    def on_dissociate_mask_from_modality(self, modality: Modality | None = None) -> None:
        """Dissociate mask from modality."""
        modality = modality or self.current_modality
        if not modality:
            return
        modality.preprocessing.crop_polygon = None
        modality.preprocessing.crop_bbox = None
        self.mask_layer.data = []
        logger.trace(f"Removed crop for modality {modality.name}")
        self.evt_mask.emit(modality)

"""Landmark Warp app: edit landmark pairs and fit linear plus nonlinear (TPS or B-spline) transforms.

The app extends the Fiducials App. Landmarks can be detected automatically with the fiducial workflow of
image2image-reg and then reviewed, moved, added or removed. The transform is refitted after every edit and the
moving image is previewed in the fixed view, warped with the nonlinear part when one is selected.
"""

from __future__ import annotations

import typing as ty
from contextlib import suppress
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import qtextra.helpers as hp
from image2image_io.config import CONFIG as READER_CONFIG
from loguru import logger
from napari.layers import Image
from qtextra.utils.table_config import TableConfig
from qtpy.QtWidgets import QFormLayout, QWidget
from skimage.transform import AffineTransform
from superqt.utils import create_worker

from image2image import __version__
from image2image.config import WarpConfig, get_warp_config
from image2image.qt._register._fiducials import FiducialsDialog
from image2image.qt.dialog_register import ImageRegistrationPlugin, ImageRegistrationWindow
from image2image.utils.utilities import PIXEL_UNITS, get_colormap

if ty.TYPE_CHECKING:
    from image2image_reg.workflows.fiducial import FiducialTransform, LandmarkFit

    from image2image.utils.warp_preview import PreviewSource

TRANSFORM_SUFFIX = ".transform.json"
LANDMARKS_SUFFIX = ".landmarks.csv"
# Displayed model -> (linear model, nonlinear model). Nonlinear models correct an affine transform.
MODELS: dict[str, tuple[str, str | None]] = {
    "affine (linear)": ("affine", None),
    "similarity (linear)": ("similarity", None),
    "tps (non-linear)": ("affine", "tps"),
    "bspline (non-linear)": ("affine", "bspline"),
}
PREPROCESSING = ["intensity", "invert", "hematoxylin"]
RESOLUTIONS = ["1024", "2048", "4096"]
NO_PREVIEW = "Place or detect at least 3 landmark pairs to preview the registration."
# Error text from the image2image-reg fiducial workflow -> what users can change to fix it.
_ADJUST_FIT = (
    "The matches disagree with each other. Try a larger <b>RANSAC threshold</b>, lower <b>Min matches</b> or the"
    " <b>ransac</b> selection."
)
_DETECTION_HINTS = (
    (
        "usable keypoints",
        "Too few features were found in the fixed image. Try a higher <b>Resolution</b>, more <b>Max features</b>"
        " or a different <b>Fixed channel</b> or <b>Fixed preprocessing</b>.",
    ),
    (
        "candidate matches",
        "The images do not look alike to the detector. Pick channels that show the same structures and make them look"
        " similar with the <b>Fixed preprocessing</b> and <b>Moving preprocessing</b> (for example <b>invert</b> a fluorescence image to match a brightfield"
        " image, or <b>hematoxylin</b> for H&E), use the <b>mutual</b> matcher or a higher <b>Match ratio</b>, or"
        " lower <b>Min matches</b>.",
    ),
    ("supported the linear fit", _ADJUST_FIT),
    ("nondegenerate", _ADJUST_FIT),
    (
        "spatial coverage",
        "The matches cover only a small part of the image. Try a higher <b>Resolution</b> or more <b>Max features</b>.",
    ),
    ("Hematoxylin", "<b>hematoxylin</b> preprocessing only works for RGB (brightfield) images."),
)
_DETECTION_NOTE = (
    "Detection reads the images from disk and ignores the initial rotation or flip of the moving image, so it cannot"
    " match a mirrored image. You can always place or correct landmarks by hand."
)


def detection_hint(message: str) -> str:
    """Return advice on which detection settings to change for a detection error message."""
    hint = next(
        (hint for key, hint in _DETECTION_HINTS if key in message), "Adjust the <b>Detection settings</b> and retry."
    )
    return f"{hint}<br><br>{_DETECTION_NOTE}"


def linear_display_affine(transform: FiducialTransform) -> np.ndarray:
    """Return the 3 x 3 YX pixel matrix that maps moving pixels onto fixed pixels for the linear part."""
    linear = np.vstack((transform.affine, [0.0, 0.0, 1.0]))
    fixed_spacing = np.diag([*transform.reference.spacing, 1.0])
    moving_spacing = np.diag([*transform.moving.spacing, 1.0])
    matrix_xy = np.linalg.inv(fixed_spacing) @ np.linalg.inv(linear) @ moving_spacing
    swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return swap @ matrix_xy @ swap  # type: ignore[no-any-return]


def has_nonlinear(transform: FiducialTransform | None) -> bool:
    """Return True if the transform has a TPS or B-spline correction."""
    return transform is not None and (transform.tps is not None or transform.spline is not None)


def _compute_warp_preview(
    transform: FiducialTransform, data: ty.Any, source: PreviewSource | None
) -> tuple[np.ndarray, float, PreviewSource]:
    """Warp the preview, reading the moving image level only when no cached source is given."""
    from image2image.utils.warp_preview import load_preview_source, warp_preview

    if source is None:
        source = load_preview_source(data)
    image, scale = warp_preview(transform, source)
    return image, scale, source


class LandmarkTableDialog(FiducialsDialog):
    """Fiducials table with the residual of each landmark pair."""

    TABLE_CONFIG = (
        TableConfig()  # type: ignore[no-untyped-call]
        .add("", "check", "bool", 0, no_sort=True, hidden=True)
        .add("index", "index", "int", 50)
        .add("y-f(px)", "y_px_fixed", "float", 50)
        .add("x-f(px)", "x_px_fixed", "float", 50)
        .add("y-m(px)", "y_px_moving", "float", 50)
        .add("x-m(px)", "x_px_moving", "float", 50)
        .add("error-m(px)", "error_px_moving", "float", 60)
    )

    def _extra_values(self, row: int) -> list[str]:
        fit: LandmarkFit | None = getattr(self.parent(), "landmark_fit", None)
        if fit is None or row >= len(fit.errors):
            return [""]
        return [f"{fit.errors[row]:.3f}"]


class LandmarkWarpPlugin(ImageRegistrationPlugin):
    """Landmark registration with linear and nonlinear models, previewed live."""

    APP_NAME = "warp"

    landmark_fit: LandmarkFit | None = None
    _raster_preview: bool = False
    _preview_scale: float = 1.0
    _worker: ty.Any = None
    # raster preview: one warp runs at a time and only the newest request waits for it
    _preview_worker: ty.Any = None
    _preview_pending: tuple[FiducialTransform, Image] | None = None
    # moving layer data the cached preview source was read from, and the source itself
    _preview_source: tuple[ty.Any, PreviewSource] | None = None
    _preview_layer: Image | None = None
    _preview_closed: bool = False
    WARP_CONFIG: WarpConfig

    # noinspection PyAttributeOutsideInit
    def _setup_ui(self) -> None:
        """Create panel and add the warp controls below the transformation controls."""
        self.WARP_CONFIG = get_warp_config()
        super()._setup_ui()
        self.guess_btn.hide()  # outline-based fiducials are replaced by landmark detection
        side_widget = self.fiducials_btn.parentWidget()
        layout: QFormLayout = side_widget.layout()  # type: ignore[assignment]

        self.model_choice = hp.make_combobox(
            side_widget,
            list(MODELS),
            value=self.WARP_CONFIG.warp_model,
            tooltip="Transformation model, refitted after every landmark change.<br>"
            "<b>affine (linear)</b> - translation, rotation, scaling and shearing, needs 3+ pairs.<br>"
            "<b>similarity (linear)</b> - translation, rotation and uniform scaling only.<br>"
            "<b>tps (non-linear)</b> - affine plus thin-plate spline, passes (almost) exactly through every"
            " landmark, needs 3+ pairs.<br>"
            "<b>bspline (non-linear)</b> - affine plus a smooth B-spline grid, needs 24+ pairs spread over the image.",
            func=[self.on_run, self._save_settings],
        )
        self.detect_btn = hp.make_btn(
            side_widget,
            "Detect landmarks",
            tooltip="Detect and match landmarks in the fixed and moving images. They replace current landmarks and"
            " can then be edited. If detection fails, adjust the <b>Detection settings</b>.",
            func=self.on_detect_landmarks,
        )
        self.detection_settings = self._make_detection_settings(side_widget)
        self.preview_check = hp.make_checkbox(
            side_widget,
            "Show moving image in fixed view",
            tooltip="Overlay the registered moving image on the fixed image. It updates after every landmark change."
            "<br>Shortcuts: <b>V</b> toggles the preview, <b>E</b> and <b>Q</b> change its opacity.",
            value=READER_CONFIG.show_transformed,
            func=self.on_set_preview,
        )
        self.preview_info = hp.make_label(side_widget, NO_PREVIEW, wrap=True)
        self.warp_warning = hp.make_label(side_widget, "", wrap=True, object_name="reg_warning", hide=True)

        # insert after "Compute transformation", before the "Export project..." row that precedes the export panel
        row, _ = layout.getWidgetPosition(self.hidden_settings)
        row -= 2
        rows: list[tuple[ty.Any, ...]] = [
            (hp.make_h_line_with_text("Landmark warp"),),
            (hp.make_label(side_widget, "Model"), self.model_choice),
            (self.detect_btn,),
            (self.detection_settings,),
            (
                hp.make_h_layout(
                    hp.make_btn(side_widget, "Load landmarks...", func=self.on_load_landmarks),
                    hp.make_btn(side_widget, "Save warp...", func=self.on_save_warp),
                    spacing=2,
                ),
            ),
            (hp.make_label(side_widget, "Preview"), self.preview_check),
            (self.preview_info,),
            (self.warp_warning,),
        ]
        for offset, items in enumerate(rows, start=1):
            layout.insertRow(row + offset, *items)

        label = layout.labelForField(self.transform_error)
        if label is not None:
            label.setText("Landmark residual (moving px)")  # type: ignore[attr-defined]
        self.transform_error.setToolTip(
            "Distance between each moving landmark and its fixed landmark mapped through the transform. TPS fits"
            " landmarks almost exactly, so a small residual does not mean the registration is accurate elsewhere."
        )
        self.as_uint8.setToolTip("Not used by the warp export, which keeps the original data type.")
        hp.disable_widgets(self.as_uint8, disabled=True)
        self._moving_widget.dataset_choice.currentTextChanged.connect(self._update_channel_choices)

    def _make_detection_settings(self, parent: QWidget) -> ty.Any:
        """Create the collapsible panel with the landmark detection parameters, initialized from the config."""
        config = self.WARP_CONFIG
        save = self._save_settings
        self.detector_choice = hp.make_combobox(
            parent,
            ["sift", "orb"],
            value=config.detector,
            tooltip="Feature detector. <b>sift</b> is slower but more robust, <b>orb</b> is faster.",
            func=save,
        )
        self.matcher_choice = hp.make_combobox(
            parent,
            ["ratio", "mutual"],
            value=config.matcher,
            tooltip="How features are paired between the images.<br>"
            "<b>ratio</b> - keep a match only if it is clearly better than the second-best match (see Match ratio).<br>"
            "<b>mutual</b> - keep a match only if both features are each other's best match. Often finds more matches"
            " between images that look different.",
            func=[self._on_matcher_changed, save],
        )
        self.ratio_spin = hp.make_double_spin_box(
            parent,
            minimum=0.5,
            maximum=0.99,
            step_size=0.05,
            value=config.match_ratio,
            n_decimals=2,
            tooltip="Ratio test threshold. Higher values keep more (but less reliable) matches.",
            func=save,
        )
        self.selection_choice = hp.make_combobox(
            parent,
            ["neighborhood", "ransac"],
            value=config.selection,
            tooltip="How refined matches are filtered.<br>"
            "<b>neighborhood</b> - keep matches that agree with their neighbors, which tolerates local deformation.<br>"
            "<b>ransac</b> - keep matches that agree with one global linear transform.",
            func=save,
        )
        channel_tooltip = (
            "Channel of the {} image used for detection. RGB images use all three colors. The choice is remembered"
            " and reused for images that have a channel with the same name."
        )
        self.fixed_channel_choice = hp.make_combobox(
            parent, tooltip=channel_tooltip.format("fixed"), func=lambda text: self._on_channel_changed("fixed", text)
        )
        self.moving_channel_choice = hp.make_combobox(
            parent, tooltip=channel_tooltip.format("moving"), func=lambda text: self._on_channel_changed("moving", text)
        )
        preprocessing_tooltip = (
            "How the {} image is converted to grayscale for detection.<br>"
            "<b>intensity</b> - as is (RGB images are averaged).<br>"
            "<b>invert</b> - dark features become bright, e.g. to match brightfield with fluorescence.<br>"
            "<b>hematoxylin</b> - nuclear stain of RGB H&E images."
        )
        self.fixed_preprocessing = hp.make_combobox(
            parent,
            PREPROCESSING,
            value=config.preprocessing_fixed,
            tooltip=preprocessing_tooltip.format("fixed"),
            func=save,
        )
        self.moving_preprocessing = hp.make_combobox(
            parent,
            PREPROCESSING,
            value=config.preprocessing_moving,
            tooltip=preprocessing_tooltip.format("moving"),
            func=save,
        )
        self.max_side_choice = hp.make_combobox(
            parent,
            RESOLUTIONS,
            value=str(config.max_side),
            tooltip="Longest side (pixels) of the downsampled images used for detection. Refinement uses 4x more."
            " Higher values find finer features but are slower.",
            func=save,
        )
        self.max_features_spin = hp.make_int_spin_box(
            parent,
            minimum=100,
            maximum=50000,
            step_size=500,
            value=config.max_features,
            tooltip="Maximum number of features detected in each image.",
            func=save,
        )
        self.ransac_threshold_spin = hp.make_double_spin_box(
            parent,
            minimum=1.0,
            maximum=50.0,
            step_size=1.0,
            value=config.ransac_threshold,
            n_decimals=1,
            suffix=" px",
            tooltip="Largest distance (in detection pixels) for a match to agree with the linear transform. Increase"
            " it if the tissue is deformed.",
            func=save,
        )
        self.min_inliers_spin = hp.make_int_spin_box(
            parent,
            minimum=3,
            maximum=100,
            value=config.min_inliers,
            tooltip="Minimum number of matches that must agree with the linear transform.",
            func=save,
        )
        self.max_landmarks = hp.make_int_spin_box(
            parent,
            minimum=3,
            maximum=500,
            value=config.max_landmarks,
            tooltip="Maximum number of detected landmark pairs, spread over the image.",
            func=save,
        )
        self._on_matcher_changed(self.matcher_choice.currentText())
        self._update_channel_choices()
        settings = hp.make_advanced_collapsible(parent, "Detection settings", allow_checkbox=False, allow_icon=False)
        settings.addRow(hp.make_label(parent, "Detector"), self.detector_choice)
        settings.addRow(hp.make_label(parent, "Matcher"), self.matcher_choice)
        settings.addRow(hp.make_label(parent, "Match ratio"), self.ratio_spin)
        settings.addRow(hp.make_label(parent, "Selection"), self.selection_choice)
        settings.addRow(hp.make_label(parent, "Fixed channel"), self.fixed_channel_choice)
        settings.addRow(hp.make_label(parent, "Fixed preprocessing"), self.fixed_preprocessing)
        settings.addRow(hp.make_label(parent, "Moving channel"), self.moving_channel_choice)
        settings.addRow(hp.make_label(parent, "Moving preprocessing"), self.moving_preprocessing)
        settings.addRow(hp.make_label(parent, "Resolution"), self.max_side_choice)
        settings.addRow(hp.make_label(parent, "Max features"), self.max_features_spin)
        settings.addRow(hp.make_label(parent, "RANSAC threshold"), self.ransac_threshold_spin)
        settings.addRow(hp.make_label(parent, "Min matches"), self.min_inliers_spin)
        settings.addRow(hp.make_label(parent, "Max landmarks"), self.max_landmarks)
        return settings

    def _on_matcher_changed(self, value: str) -> None:
        hp.disable_widgets(self.ratio_spin, disabled=value != "ratio")

    def _save_settings(self, _value: ty.Any = None) -> None:
        """Save the model and detection settings to the warp config."""
        self.WARP_CONFIG.update(
            warp_model=self.model_choice.currentText(),
            detector=self.detector_choice.currentText(),
            matcher=self.matcher_choice.currentText(),
            match_ratio=self.ratio_spin.value(),
            selection=self.selection_choice.currentText(),
            preprocessing_fixed=self.fixed_preprocessing.currentText(),
            preprocessing_moving=self.moving_preprocessing.currentText(),
            max_side=int(self.max_side_choice.currentText()),
            max_features=self.max_features_spin.value(),
            ransac_threshold=self.ransac_threshold_spin.value(),
            min_inliers=self.min_inliers_spin.value(),
            max_landmarks=self.max_landmarks.value(),
        )

    def _on_channel_changed(self, which: str, name: str) -> None:
        """Remember the channel the user picked, so it is reselected for images that have it."""
        if name:
            self.WARP_CONFIG.update(**{f"channel_{which}": name})

    def _update_channel_choices(self, _value: ty.Any = None) -> None:
        """List the channels of the current fixed and moving images, reselecting the remembered ones."""
        for combo, reader, remembered in (
            (self.fixed_channel_choice, self.get_current_fixed_reader(), self.WARP_CONFIG.channel_fixed),
            (self.moving_channel_choice, self.get_current_moving_reader(), self.WARP_CONFIG.channel_moving),
        ):
            names = list(reader.channel_names) if reader is not None else []
            if reader is not None and reader.is_rgb:
                names = ["RGB"]
            current = remembered if remembered in names else (names[0] if names else None)
            hp.combobox_setter(combo, items=names, set_item=current)
            hp.disable_widgets(combo, disabled=len(names) < 2)

    @staticmethod
    def _channel_index(reader: ty.Any, name: str) -> int | None:
        """Return the index of the named channel, or None for RGB images, which use all colors."""
        if reader.is_rgb:
            return None
        names = list(reader.channel_names)
        return names.index(name) if name in names else None

    def _detection_kwargs(self) -> dict[str, ty.Any]:
        """Return the detection parameters selected in the panel, for ``detect_landmarks``."""
        return {
            "detector": self.detector_choice.currentText(),
            "matcher": self.matcher_choice.currentText(),
            "selection": self.selection_choice.currentText(),
            "model": self.linear_model,
            "max_side": int(self.max_side_choice.currentText()),
            "max_features": self.max_features_spin.value(),
            "ratio": self.ratio_spin.value(),
            "ransac_threshold": self.ransac_threshold_spin.value(),
            "min_inliers": self.min_inliers_spin.value(),
            "max_landmarks": self.max_landmarks.value(),
        }

    def _on_load_fixed(self, model: ty.Any, channel_list: list[str] | None = None) -> None:
        super()._on_load_fixed(model, channel_list)
        self._update_channel_choices()

    def _on_load_moving(self, model: ty.Any, channel_list: list[str] | None = None) -> None:
        super()._on_load_moving(model, channel_list)
        self._update_channel_choices()

    def on_close_fixed(self, model: ty.Any) -> None:
        """Close fixed image and update the channel choices."""
        super().on_close_fixed(model)
        self._update_channel_choices()

    def on_close_moving(self, model: ty.Any) -> None:
        """Close moving image and update the channel choices."""
        super().on_close_moving(model)
        self._update_channel_choices()

    @property
    def fiducials_dlg(self) -> LandmarkTableDialog:
        """Return the landmark table, which includes per-pair residuals."""
        if self._fiducials_dlg is None:
            self._fiducials_dlg = LandmarkTableDialog(self)
            self._fiducials_dlg.evt_update.connect(self.on_run)
        return self._fiducials_dlg

    @property
    def linear_model(self) -> str:
        """Selected linear model, or the one the nonlinear model corrects."""
        return MODELS[self.model_choice.currentText()][0]

    @property
    def nonlinear_model(self) -> str | None:
        """Selected nonlinear model or None."""
        return MODELS[self.model_choice.currentText()][1]

    def _set_warning(self, text: str | None) -> None:
        self.warp_warning.setText(text or "")
        self.warp_warning.setVisible(bool(text))

    def _fit_landmarks(self) -> LandmarkFit | None:
        """Fit the selected models to the current landmark pairs. Return None if images are missing."""
        from image2image_reg.workflows.fiducial import fit_landmarks

        fixed_reader = self.get_current_fixed_reader()
        moving_reader = self.get_current_moving_reader()
        if fixed_reader is None or moving_reader is None:
            return None
        fixed_xy = self.fixed_points_layer.data[:, ::-1]
        moving_xy = self.transform_model.apply_moving_initial_transform(self.moving_points_layer.data)[:, ::-1]
        return fit_landmarks(
            fixed_xy,
            moving_xy,
            reference_size=tuple(fixed_reader.image_shape[::-1]),
            reference_spacing=(fixed_reader.resolution, fixed_reader.resolution),
            moving_size=tuple(moving_reader.image_shape[::-1]),
            moving_spacing=(moving_reader.resolution, moving_reader.resolution),
            model=self.linear_model,  # type: ignore[arg-type]
            nonlinear_model=self.nonlinear_model,  # type: ignore[arg-type]
        )

    def _on_run(self) -> None:
        """Refit the transform from the current landmarks and refresh the preview."""
        self._refit()
        self._update_preview_info()

    def _refit(self) -> None:
        if not self.fixed_points_layer or not self.moving_points_layer:
            return
        n_fixed = len(self.fixed_points_layer.data)
        n_moving = len(self.moving_points_layer.data)
        self.on_activate_initial()
        self.landmark_fit = None
        if n_fixed != n_moving or n_fixed < 3:
            self.transform_error.setText("<need more points>")
            hp.update_widget_style(self.transform_error, "reg_error")
            self._set_warning(None)
            if n_fixed < 3 or n_moving < 3:
                self.transform_info.setText("Need at least three landmark pairs to compute the transformation.")
                self.transform_model.clear(clear_model=False, clear_initial=False)
            else:
                # keep the previous transform so prediction and view sync work while a pair is incomplete
                self.transform_info.setText("The number of fixed and moving points must be equal.")
            return

        model = self.transform_model
        model.transformation_type = self.linear_model
        model.time_created = datetime.now()
        model.fixed_points = self.fixed_points_layer.data
        model.moving_points = self.moving_points_layer.data
        try:
            fit = self._fit_landmarks()
        except ValueError as error:
            self.transform_error.setText("<fit failed>")
            hp.update_widget_style(self.transform_error, "reg_error")
            self.transform_info.setText(str(error))
            self._set_warning(None)
            model.transform = None
            self.on_clear_transformation()
            return
        if fit is None:
            # images are not loaded, fall back to the linear fit in pixel space
            model.transform = model.compute()
            self._set_warning("Load both images to fit the selected models.")
        else:
            self.landmark_fit = fit
            model.transform = AffineTransform(matrix=linear_display_affine(fit.transform))
            errors = fit.errors
            worst = int(np.argmax(errors))
            self.transform_error.setText(f"mean {errors.mean():.2f}, max {errors.max():.2f} (#{worst + 1})")
            hp.update_widget_style(self.transform_error, "reg_success")
            self._set_warning(fit.warning)
        info = model.about("\n", error=False, n=False, split_by_dim=True)
        if fit is not None:
            transform = fit.transform
            if transform.tps is not None:
                info += f"\nnonlinear: tps ({len(transform.tps.reference)} controls)"
            elif transform.spline is not None:
                info += "\nnonlinear: bspline"
        self.transform_info.setText(info)
        self.on_apply()

    def on_clear_transformation(self) -> None:
        """Clear transformation, landmark fit and preview."""
        super().on_clear_transformation()
        self.landmark_fit = None
        self._raster_preview = False
        self._update_preview_info()

    def on_set_preview(self, state: bool | int) -> None:
        """Show or hide the registered moving image in the fixed view."""
        state = bool(state)  # the checkbox signal sends a Qt check state
        READER_CONFIG.show_transformed = state
        if self.transformed_moving_image_layer is not None:
            self.transformed_moving_image_layer.visible = state

    def on_toggle_transformed_visibility(self) -> None:
        """Toggle the preview (shortcut V), keeping the preview checkbox in sync."""
        self.preview_check.setChecked(not self.preview_check.isChecked())

    def _update_preview_info(self) -> None:
        """Describe what the preview shows and sync the preview checkbox with the layer visibility."""
        with hp.qt_signals_blocked(self.preview_check):
            self.preview_check.setChecked(READER_CONFIG.show_transformed)
        if self.transform is None:
            text = NO_PREVIEW
        elif len(self.fixed_points_layer.data) != len(self.moving_points_layer.data):
            text = "The preview shows the last complete fit until every landmark has a pair."
        elif self._raster_preview:
            text = (
                f"Warped with the {self.nonlinear_model} model at reduced resolution (1 preview pixel ="
                f" {self._preview_scale:.1f} fixed pixels). Exported images use full resolution."
            )
        else:
            text = f"Overlaid with the {self.linear_model} transform at full resolution."
        self.preview_info.setText(text)

    def _get_moving_image_layer(self, name: str | None) -> Image | None:
        if not self.moving_image_layer:
            return None
        names = [layer.name for layer in self.moving_image_layer]
        if name and name != "None" and name in names:
            return self.moving_image_layer[names.index(name)]
        return self.moving_image_layer[0]

    def _remove_transformed_layer(self) -> None:
        if self.transformed_moving_image_layer is not None:
            with suppress(ValueError):
                self.view_fixed.layers.remove(self.transformed_moving_image_layer)

    def _on_apply(self, update_data: bool = False, name: str | None = None) -> None:
        """Show the moving image in the fixed view, warped when a nonlinear model is fitted."""
        transform = self.landmark_fit.transform if self.landmark_fit is not None else None
        if not has_nonlinear(transform):
            self._preview_pending = None
            if self._raster_preview:
                self._remove_transformed_layer()
                self._raster_preview = False
            super()._on_apply(update_data, name)
            self._update_preview_info()
            return

        layer = self._get_moving_image_layer(name)
        if layer is not None:
            self._request_preview(transform, layer)  # type: ignore[arg-type]

    def _request_preview(self, transform: FiducialTransform, layer: Image) -> None:
        """Warp the preview in a worker so dragging landmarks keeps the window responsive."""
        if self._preview_worker is not None:
            self._preview_pending = (transform, layer)
            return
        data = layer.data
        source = self._preview_source[1] if self._preview_source and self._preview_source[0] is data else None
        self._preview_worker = create_worker(
            _compute_warp_preview,
            transform,
            data,
            source,
            _start_thread=True,
            _connect={
                "returned": partial(self._on_preview_ready, layer=layer, data=data),
                "errored": self._on_preview_error,
                "finished": self._on_preview_finished,
            },
        )

    def _on_preview_ready(self, result: tuple[np.ndarray, float, PreviewSource], layer: Image, data: ty.Any) -> None:
        if self._preview_closed:
            return  # the window was closed while warping
        image, scale, source = result
        self._preview_source = (data, source)
        if not has_nonlinear(self.landmark_fit.transform if self.landmark_fit is not None else None):
            return  # switched to a linear model or cleared while warping
        existing = self.transformed_moving_image_layer
        if self._raster_preview and existing is not None and self._preview_layer is layer:
            # update in place instead of re-adding the layer on every landmark edit
            existing.data = image
            existing.scale = (scale, scale)
        else:
            self._remove_transformed_layer()
            kws: dict[str, ty.Any] = {"rgb": layer.rgb}
            if not layer.rgb:
                kws["colormap"] = get_colormap(0, self.view_fixed.layers, layer.colormap)
                kws["contrast_limits"] = layer.contrast_limits
            self.view_fixed.viewer.add_image(
                image,
                name="Transformed",
                blending="translucent",
                opacity=self.CONFIG.opacity_moving / 100,
                scale=(scale, scale),
                units=PIXEL_UNITS,
                **kws,
            )
            self.transformed_moving_image_layer.visible = READER_CONFIG.show_transformed  # type: ignore[union-attr]
            self._move_layer(self.view_fixed, self.transformed_moving_image_layer, -1, False)
            self._select_point_layer("fixed")
        self._preview_layer = layer
        self._raster_preview = True
        self._preview_scale = scale
        self._update_preview_info()

    @staticmethod
    def _on_preview_error(error: Exception) -> None:
        logger.warning(f"Failed to compute warp preview: {error}")

    def _on_preview_finished(self) -> None:
        self._preview_worker = None
        if self._preview_pending is not None and not self._preview_closed:
            pending, self._preview_pending = self._preview_pending, None
            self._request_preview(*pending)

    def close(self, force: bool = False) -> bool:
        """Close the window and ignore a preview that is still being computed."""
        closed = super().close(force)
        if closed:
            self._preview_closed = True
            self._preview_pending = None
        return closed

    def _set_landmarks(self, fixed_xy: np.ndarray, moving_xy: np.ndarray) -> None:
        """Replace landmarks with XY pixel pairs; moving points are in raw moving image pixels."""
        moving_yx = self.transform_model.apply_moving_initial_transform(moving_xy[:, ::-1], inverse=False)
        self._update_layer_points(self.fixed_points_layer, fixed_xy[:, ::-1], block=True)
        self._update_layer_points(self.moving_points_layer, np.asarray(moving_yx), block=True)
        self.on_update_text(block=False)
        self.on_run()

    def _require_images(self) -> tuple[ty.Any, ty.Any] | None:
        fixed_reader = self.get_current_fixed_reader()
        moving_reader = self.get_current_moving_reader()
        if fixed_reader is None or moving_reader is None:
            hp.warn_pretty(self, "Please load the fixed and moving images first.", "No images")
            return None
        return fixed_reader, moving_reader

    def _reject_scenes(self, *readers: ty.Any) -> bool:
        """Warn and return True if any reader is one scene of a multi-scene file.

        Detection and export reopen images by path, which would read the whole file instead of the selected scene.
        """
        names = [
            Path(reader.path).name for reader in readers if "scene_index" in (getattr(reader, "reader_kws", None) or {})
        ]
        if names:
            hp.warn_pretty(
                self,
                "Landmark detection and warped export do not support individual scenes of multi-scene files yet:"
                f" <b>{', '.join(names)}</b>.<br>Convert the scene to OME-TIFF first, for example in the Convert App.",
                "Scenes not supported",
            )
        return bool(names)

    def _confirm_replace(self) -> bool:
        if len(self.fixed_points_layer.data) == 0 and len(self.moving_points_layer.data) == 0:
            return True
        return hp.confirm(self, "This will replace the current landmarks. Do you wish to continue?")

    def on_detect_landmarks(self) -> None:
        """Detect landmarks in the background and load them for editing."""
        from image2image_reg.workflows.fiducial import FiducialImage, detect_landmarks

        readers = self._require_images()
        if readers is None or self._worker is not None or self._reject_scenes(*readers) or not self._confirm_replace():
            return
        fixed_reader, moving_reader = readers
        worker = create_worker(
            detect_landmarks,
            FiducialImage(
                fixed_reader.path,
                channel=self._channel_index(fixed_reader, self.fixed_channel_choice.currentText()),
                preprocessing=self.fixed_preprocessing.currentText(),  # type: ignore[arg-type]
                spacing=(fixed_reader.resolution, fixed_reader.resolution),
            ),
            FiducialImage(
                moving_reader.path,
                channel=self._channel_index(moving_reader, self.moving_channel_choice.currentText()),
                preprocessing=self.moving_preprocessing.currentText(),  # type: ignore[arg-type]
                spacing=(moving_reader.resolution, moving_reader.resolution),
            ),
            **self._detection_kwargs(),
            _start_thread=False,
            _ignore_errors=True,
        )
        worker.returned.connect(self._on_landmarks_detected)
        worker.errored.connect(self._on_detection_failed)
        self._start_worker(worker, self.detect_btn)

    def _on_detection_failed(self, error: Exception) -> None:
        """Explain the failure and open the detection settings that can fix it."""
        self.detection_settings.expand()
        hp.warn_pretty(
            self, f"Landmark detection failed: <b>{error}</b><br><br>{detection_hint(str(error))}", "Detection failed"
        )

    def _on_landmarks_detected(self, result: tuple[np.ndarray, np.ndarray]) -> None:
        fixed_xy, moving_xy = result
        self._set_landmarks(fixed_xy, moving_xy)
        hp.toast(self, "Landmarks detected", f"Detected {len(fixed_xy)} landmark pairs.", icon="success")

    def _start_worker(self, worker: ty.Any, button: QWidget) -> None:
        def _finished() -> None:
            self._worker = None
            hp.disable_widgets(button, disabled=False)

        hp.disable_widgets(button, disabled=True)
        worker.finished.connect(_finished)
        self._worker = worker
        worker.start()

    def on_load_landmarks(self) -> None:
        """Load landmark pairs from a landmarks CSV (from this app or the fiducial workflow)."""
        from image2image_reg.workflows.fiducial import load_landmarks

        if self._require_images() is None:
            return
        path = hp.get_filename(
            self, "Load landmarks", base_dir=self.CONFIG.output_dir, file_filter="Landmarks (*.landmarks.csv *.csv)"
        )
        if not path or not self._confirm_replace():
            return
        try:
            fixed_xy, moving_xy = load_landmarks(path)
        except (OSError, ValueError) as error:
            hp.warn_pretty(self, f"Failed to load landmarks from {path}.<br>{error}")
            return
        self.CONFIG.update(output_dir=str(Path(path).parent))
        self._set_landmarks(fixed_xy, moving_xy)

    def _get_landmark_fit(self) -> LandmarkFit | None:
        if self.landmark_fit is None:
            hp.warn_pretty(self, "Place at least three landmark pairs to compute the transformation first.")
        return self.landmark_fit

    def on_save_warp(self) -> None:
        """Save the transform (JSON) and the landmark pairs (CSV) next to each other."""
        from image2image_reg.workflows.fiducial import save_landmarks

        fit = self._get_landmark_fit()
        moving_reader = self.get_current_moving_reader()
        if fit is None or moving_reader is None:
            return
        base_filename = Path(moving_reader.path).name.split(".")[0] + TRANSFORM_SUFFIX
        path_ = hp.get_save_filename(
            self,
            "Save warp",
            base_dir=self.CONFIG.output_dir,
            file_filter=f"Fiducial transform (*{TRANSFORM_SUFFIX})",
            base_filename=base_filename,
        )
        if not path_:
            return
        name = Path(path_).name
        stem = name[: -len(TRANSFORM_SUFFIX)] if name.endswith(TRANSFORM_SUFFIX) else name.split(".")[0]
        path = Path(path_).with_name(stem + TRANSFORM_SUFFIX)
        landmarks = path.with_name(stem + LANDMARKS_SUFFIX)
        fixed_xy = self.fixed_points_layer.data[:, ::-1]
        moving_xy = self.transform_model.apply_moving_initial_transform(self.moving_points_layer.data)[:, ::-1]
        save_landmarks(landmarks, fixed_xy, moving_xy, fit.errors)
        fit.transform.save(path)
        self.CONFIG.update(output_dir=str(path.parent))
        hp.long_toast(
            self,
            "Saved warp",
            f"Saved transform to<br><b>{hp.hyper(path)}</b><br>and landmarks to<br><b>{hp.hyper(landmarks)}</b>",
            icon="success",
        )

    def on_save_to_project(self, _evt: ty.Any = None) -> None:
        """Export the linear part as an image2image project, after a warning when a nonlinear part exists."""
        transform = self.landmark_fit.transform if self.landmark_fit is not None else None
        if has_nonlinear(transform) and not hp.confirm(
            self,
            "Image2image projects (.i2r.json) only store the <b>linear</b> part of the transformation. The nonlinear"
            " correction will be lost.<br><br>Use <b>Save warp...</b> to keep the full transformation."
            "<br><br>Do you wish to continue?",
        ):
            return
        super().on_save_to_project(_evt)

    def on_transform_moving(self) -> None:
        """Export the moving image warped into the fixed image grid as a tiled OME-TIFF."""
        fit = self._get_landmark_fit()
        moving_reader = self.get_current_moving_reader()
        if fit is None or moving_reader is None or self._worker is not None or self._reject_scenes(moving_reader):
            return
        base_filename = f"{Path(moving_reader.path).name.split('.')[0]}-warped.ome.tiff"
        filename = hp.get_save_filename(
            self,
            "Save image filename...",
            Path(moving_reader.path).parent,
            base_filename=base_filename,
            file_filter="OME-TIFF (*.ome.tiff);;",
        )
        if not filename:
            return
        # the file dialog already asked whether to replace an existing file
        worker = create_worker(
            fit.transform.export,
            moving_reader.path,
            filename,
            tile_size=self.CONFIG.tile_size,
            overwrite=True,
            _start_thread=False,
            _ignore_errors=True,
        )
        worker.returned.connect(
            lambda path: hp.toast(self, "Image saved", f"Saved warped image to {hp.hyper(path)}.", icon="success")
        )
        worker.errored.connect(lambda error: hp.warn_pretty(self, f"Failed to export the warped image.<br>{error}"))
        hp.toast(self, "Exporting image", "Exporting the warped image in the background...", icon="info")
        self._start_worker(worker, self.hidden_settings)


class LandmarkWarpWindow(ImageRegistrationWindow):
    """Landmark Warp app window."""

    APP_NAME = "warp"

    def __init__(
        self,
        parent: QWidget | None,
        run_check_version: bool = True,
        project_dir: str | Path | None = None,
        **kwargs: ty.Any,
    ) -> None:
        """Initialize the window and optionally load an image2image project."""
        super().__init__(parent, run_check_version=run_check_version, project_dir=project_dir, **kwargs)
        self.setWindowTitle(f"image2image: Landmark Warp App (v{__version__})")

    def _setup_ui(self) -> None:
        """Create panel and set central widget."""
        self.plugin = LandmarkWarpPlugin(self)
        self.setCentralWidget(self.plugin)
        self.evt_dropped.connect(self.plugin.dropEvent)
        self._make_menu()
        self._make_icon()
        self._make_statusbar()

    def _make_menu(self) -> None:
        """Make menu items, adding landmark and warp actions to the File menu."""
        super()._make_menu()
        menu_file = self.menubar.actions()[0].menu()
        first = menu_file.actions()[0]
        menu_file.insertAction(
            first, hp.make_menu_item(self, "Load landmarks (.csv)...", func=self.plugin.on_load_landmarks)
        )
        menu_file.insertAction(
            first, hp.make_menu_item(self, "Save warp (.transform.json, .csv)...", func=self.plugin.on_save_warp)
        )
        menu_file.insertSeparator(first)


if __name__ == "__main__":  # pragma: no cover
    from image2image.main import run

    run(dev=True, tool="warp", level=0)

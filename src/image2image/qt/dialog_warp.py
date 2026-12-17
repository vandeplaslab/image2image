"""Landmark Warp app: edit landmark pairs and fit linear plus nonlinear (TPS or B-spline) transforms.

The app extends the Fiducials App. Landmarks can be detected automatically with the fiducial workflow of
image2image-reg and then reviewed, moved, added or removed. The transform is refitted after every edit and the
moving image is previewed in the fixed view, warped with the nonlinear part when one is selected.
"""

from __future__ import annotations

import typing as ty
from contextlib import suppress
from datetime import datetime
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
from image2image.qt._register._fiducials import FiducialsDialog
from image2image.qt.dialog_register import ImageRegistrationPlugin, ImageRegistrationWindow
from image2image.utils.utilities import PIXEL_UNITS, get_colormap

if ty.TYPE_CHECKING:
    from image2image_reg.workflows.fiducial import FiducialTransform, LandmarkFit

NONE = "none"
TRANSFORM_SUFFIX = ".transform.json"
LANDMARKS_SUFFIX = ".landmarks.csv"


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
    _worker: ty.Any = None

    # noinspection PyAttributeOutsideInit
    def _setup_ui(self) -> None:
        """Create panel and add the warp controls below the fiducials table button."""
        super()._setup_ui()
        side_widget = self.fiducials_btn.parentWidget()
        layout: QFormLayout = side_widget.layout()  # type: ignore[assignment]

        self.linear_choice = hp.make_combobox(
            side_widget,
            ["affine", "similarity"],
            tooltip="Linear model. Similarity allows rotation, translation and uniform scaling only.",
            func=self.on_run,
        )
        self.nonlinear_choice = hp.make_combobox(
            side_widget,
            [NONE, "tps", "bspline"],
            tooltip="Nonlinear correction applied on top of the linear model.<br>"
            "<b>tps</b> - thin-plate spline, passes (almost) exactly through every landmark, needs 3+ pairs.<br>"
            "<b>bspline</b> - smooth B-spline grid, needs 24+ pairs spread over the image.",
            func=self.on_run,
        )
        self.detector_choice = hp.make_combobox(
            side_widget, ["sift", "orb"], tooltip="Feature detector used for automatic landmark detection."
        )
        self.max_landmarks = hp.make_int_spin_box(
            side_widget,
            minimum=3,
            maximum=500,
            value=100,
            tooltip="Maximum number of detected landmark pairs, spread over the image.",
        )
        self.detect_btn = hp.make_btn(
            side_widget,
            "Detect landmarks",
            tooltip="Detect and match landmarks in the fixed and moving images. They replace current landmarks and"
            " can then be edited.",
            func=self.on_detect_landmarks,
        )
        self.warp_warning = hp.make_label(side_widget, "", wrap=True, object_name="reg_warning", hide=True)

        row, _ = layout.getWidgetPosition(self.fiducials_btn)
        layout.insertRow(row + 1, hp.make_h_line_with_text("Landmark warp"))
        layout.insertRow(row + 2, hp.make_label(side_widget, "Linear model"), self.linear_choice)
        layout.insertRow(row + 3, hp.make_label(side_widget, "Nonlinear model"), self.nonlinear_choice)
        layout.insertRow(
            row + 4,
            hp.make_label(side_widget, "Detection"),
            hp.make_h_layout(self.detector_choice, self.max_landmarks, spacing=2),
        )
        layout.insertRow(row + 5, self.detect_btn)
        layout.insertRow(
            row + 6,
            hp.make_h_layout(
                hp.make_btn(side_widget, "Load landmarks...", func=self.on_load_landmarks),
                hp.make_btn(side_widget, "Save warp...", func=self.on_save_warp),
                spacing=2,
            ),
        )
        layout.insertRow(row + 7, self.warp_warning)

        label = layout.labelForField(self.transform_error)
        if label is not None:
            label.setText("Landmark residual (moving px)")  # type: ignore[attr-defined]
        self.transform_error.setToolTip(
            "Distance between each moving landmark and its fixed landmark mapped through the transform. TPS fits"
            " landmarks almost exactly, so a small residual does not mean the registration is accurate elsewhere."
        )
        self.as_uint8.setToolTip("Not used by the warp export, which keeps the original data type.")
        hp.disable_widgets(self.as_uint8, disabled=True)

    @property
    def fiducials_dlg(self) -> LandmarkTableDialog:
        """Return the landmark table, which includes per-pair residuals."""
        if self._fiducials_dlg is None:
            self._fiducials_dlg = LandmarkTableDialog(self)
            self._fiducials_dlg.evt_update.connect(self.on_run)
        return self._fiducials_dlg

    @property
    def nonlinear_model(self) -> str | None:
        """Selected nonlinear model or None."""
        value = self.nonlinear_choice.currentText()
        return None if value == NONE else value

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
            model=self.linear_choice.currentText(),  # type: ignore[arg-type]
            nonlinear_model=self.nonlinear_model,  # type: ignore[arg-type]
        )

    def _on_run(self) -> None:
        """Refit the transform from the current landmarks and refresh the preview."""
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
        model.transformation_type = self.linear_choice.currentText()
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
            if self._raster_preview:
                self._remove_transformed_layer()
                self._raster_preview = False
            super()._on_apply(update_data, name)
            return

        from image2image.utils.warp_preview import warp_preview

        layer = self._get_moving_image_layer(name)
        if layer is None:
            return
        try:
            image, scale = warp_preview(transform, layer.data)  # type: ignore[arg-type]
        except (ValueError, RuntimeError, MemoryError) as error:
            logger.warning(f"Failed to compute warp preview: {error}")
            return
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
        self._raster_preview = True
        self.transformed_moving_image_layer.visible = READER_CONFIG.show_transformed  # type: ignore[union-attr]
        self._move_layer(self.view_fixed, self.transformed_moving_image_layer, -1, False)
        self._select_point_layer("fixed")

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
            FiducialImage(fixed_reader.path, spacing=(fixed_reader.resolution, fixed_reader.resolution)),
            FiducialImage(moving_reader.path, spacing=(moving_reader.resolution, moving_reader.resolution)),
            detector=self.detector_choice.currentText(),
            model=self.linear_choice.currentText(),
            max_landmarks=self.max_landmarks.value(),
            _start_thread=False,
            _ignore_errors=True,
        )
        worker.returned.connect(self._on_landmarks_detected)
        worker.errored.connect(lambda error: hp.warn_pretty(self, f"Landmark detection failed.<br>{error}"))
        self._start_worker(worker, self.detect_btn)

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

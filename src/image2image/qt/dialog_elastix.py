"""Whole slide registration."""

from __future__ import annotations

import typing as ty
from pathlib import Path

import qtextra.helpers as hp
from koyo.secret import hash_parameters
from koyo.typing import PathLike
from loguru import logger
from qtextra.config import THEMES
from qtextra.queue.popup import QUEUE
from qtextra.queue.task import Task
from qtextra.utils.utilities import connect
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QSizePolicy, QSplitter, QWidget

import image2image.constants as C
from image2image import __version__
from image2image.config import get_elastix_config
from image2image.enums import (
    ALLOWED_ELASTIX_FORMATS,
    ALLOWED_PROJECT_ELASTIX_FORMATS,
    ELASTIX_PROJECT_SUFFIX,
    ELASTIX_PROJECT_SUFFIXES,
    PYRAMID_TO_LEVEL,
)
from image2image.qt._dialog_wsi import ImageWsiPluginWidget, ImageWsiWindow
from image2image.qt._dialogs._select import LoadWidget
from image2image.qt._wsi._list import QtModalityList
from image2image.qt._wsi._paths import RegistrationMap
from image2image.utils.recent import add_recent
from image2image.utils.utilities import get_i2reg_path, pad_str
from image2image.utils.valis import guess_preprocessing

if ty.TYPE_CHECKING:
    import numpy as np
    from image2image_io.readers import BaseReader
    from image2image_reg.models import Modality, Preprocessing
    from image2image_reg.workflows.elastix import ElastixReg

    from image2image.qt._wsi._quality import QualityDialog


def make_registration_task(
    project: ElastixReg,
    write_not_registered: bool = False,
    write_transformed: bool = False,
    write_attached: bool = False,
    write_merged: bool = False,
    write_native: bool = False,
    remove_merged: bool = False,
    as_uint8: bool = False,
    rename: bool = True,
    clip: str = "remove",
    cli_command_func: ty.Callable | None = get_i2reg_path,
    initialize_with_mask: bool = False,
    minimum_pyramid_size: int = 0,
    auto_initialize: bool = False,
    auto_mask: bool = False,
    linear_pixel_size: float = 0.0,
    nonlinear_pixel_size: float = 0.0,
) -> Task:
    """Make registration task.

    `initialize_with_mask`, `minimum_pyramid_size`, `auto_initialize`, `auto_mask`, `linear_pixel_size` and
    `nonlinear_pixel_size` are passed to `i2reg elastix register` only when set (0 means not set for the sizes), so the
    default command also runs with older versions of i2reg.
    """
    if cli_command_func is None:
        cli_command_func = get_i2reg_path

    task_id = hash_parameters(
        project_dir=project.project_dir,
        write_transformed=write_transformed,
        write_not_registered=write_not_registered,
        write_attached=write_attached,
        write_merged=write_merged,
        write_native=write_native,
        remove_merged=remove_merged,
        as_uint8=as_uint8,
        rename=rename,
        clip=clip,
        initialize_with_mask=initialize_with_mask,
        minimum_pyramid_size=minimum_pyramid_size,
        auto_initialize=auto_initialize,
        auto_mask=auto_mask,
        linear_pixel_size=linear_pixel_size,
        nonlinear_pixel_size=nonlinear_pixel_size,
    )

    commands = []

    # pre-processing command
    preprocess_command = [
        cli_command_func(),
        "--no_color",
        "--debug",
        "elastix",
        "preprocess",
        "--project_dir",
        pad_str(project.project_dir),
    ]
    commands.append(preprocess_command)

    # registration command
    register_command = [
        cli_command_func(),
        "--no_color",
        "--debug",
        "elastix",
        "register",
        "--project_dir",
        pad_str(project.project_dir),
        "--no_write",
        "--zoom",
    ]
    if initialize_with_mask:
        register_command.append("--initialize_with_mask")
    if minimum_pyramid_size > 0:
        register_command.extend(["--minimum_pyramid_size", str(minimum_pyramid_size)])
    if auto_initialize:
        register_command.append("--auto_initialize")
    if auto_mask:
        register_command.append("--auto_mask")
    if linear_pixel_size > 0:
        register_command.extend(["--linear_pixel_size", str(linear_pixel_size)])
    if nonlinear_pixel_size > 0:
        register_command.extend(["--nonlinear_pixel_size", str(nonlinear_pixel_size)])
    commands.append(register_command)

    # write command
    if any([write_attached, write_transformed, write_not_registered, write_merged]):
        write_command = [
            cli_command_func(),
            "--no_color",
            "--debug",
            "elastix",
            "write",
            "--project_dir",
            pad_str(project.project_dir),
            "--write_not_registered" if write_not_registered else "--no_write_not_registered",
            "--write_registered" if write_transformed else "--no_write_registered",
            "--write_attached" if write_attached else "--no_write_attached",
            "--write_merged" if write_merged else "--no_write_merged",
            "--native_resolution" if write_native else "--no_native_resolution",
            "--remove_merged" if remove_merged else "--no_remove_merged",
            "--as_uint8" if as_uint8 else "--no_as_uint8",
            "--rename" if rename else "--no_rename",
            "--clip",
            pad_str(clip),
            # exports made with other settings (e.g. clip) must be replaced
            "--overwrite",
        ]
        commands.append(write_command)

    return Task(
        task_id=task_id,
        task_name=f"{project.project_dir!s}",
        task_name_repr=hp.hyper(project.project_dir, value=project.project_dir.name),
        task_name_tooltip=str(project.project_dir),
        commands=commands,
        metadata={"project_dir": project.project_dir},
    )


def make_quality_task(project_dir: PathLike, cli_command_func: ty.Callable | None = get_i2reg_path) -> Task:
    """Make a task that measures the quality of the registrations of a project again (`i2reg elastix quality`)."""
    if cli_command_func is None:
        cli_command_func = get_i2reg_path
    project_dir = Path(project_dir)
    command = [
        cli_command_func(),
        "--no_color",
        "--debug",
        "elastix",
        "quality",
        "--project_dir",
        pad_str(project_dir),
    ]
    return Task(
        task_id=hash_parameters(project_dir=project_dir, quality=True),
        task_name=f"{project_dir!s}",
        task_name_repr=hp.hyper(project_dir, value=f"{project_dir.name} (quality)"),
        task_name_tooltip=str(project_dir),
        commands=[command],
        metadata={"project_dir": project_dir, "quality": True},
    )


class ImageElastixPlugin(ImageWsiPluginWidget):
    """Image viewer plugin widget."""

    APP_NAME = "elastix"

    _registration_model: ElastixReg | None = None
    _quality_dlg: QualityDialog | None = None

    WINDOW_TITLE = f"image2elastix: WSI Registration app (v{__version__})"
    PROJECT_SUFFIX = ELASTIX_PROJECT_SUFFIX
    RUN_DISABLED: bool = False
    OTHER_PROJECT: str = "Valis"
    IS_VALIS = False

    def __init__(
        self,
        parent: QWidget | None,
        project_dir: PathLike | None = None,
        **_kwargs: ty.Any,
    ):
        self.CONFIG = get_elastix_config()
        QUEUE.n_parallel = self.CONFIG.n_parallel
        super().__init__(parent, project_dir=project_dir)
        self.WINDOW_CONSOLE_ARGS = (("view", "viewer"), "data_model", ("data_model", "wrapper"), "registration_model")

    @property
    def registration_model(self) -> ElastixReg | None:
        """Registration model."""
        if self._registration_model is None:
            from image2image_reg.workflows.elastix import ElastixReg

            name = self.name_label.text() or "project"
            self._registration_model = ElastixReg(name=name, output_dir=self.CONFIG.output_dir, init=False)
        return self._registration_model

    @staticmethod
    def make_registration_task(
        project: ElastixReg,
        write_not_registered: bool = False,
        write_attached: bool = False,
        write_transformed: bool = False,
        write_merged: bool = False,
        write_native: bool = False,
        remove_merged: bool = False,
        as_uint8: bool = False,
        rename: bool = False,
        clip: str = "remove",
        cli_command_func: ty.Callable | None = None,
        initialize_with_mask: bool = False,
        minimum_pyramid_size: int = 0,
        auto_initialize: bool = False,
        auto_mask: bool = False,
        linear_pixel_size: float = 0.0,
        nonlinear_pixel_size: float = 0.0,
        **_kwargs: ty.Any,
    ) -> Task:
        """Make registration task."""
        return make_registration_task(
            project,
            write_not_registered=write_not_registered,
            write_attached=write_attached,
            write_transformed=write_transformed,
            write_merged=write_merged,
            write_native=write_native,
            remove_merged=remove_merged,
            as_uint8=as_uint8,
            rename=rename,
            clip=clip,
            cli_command_func=cli_command_func,
            initialize_with_mask=initialize_with_mask,
            minimum_pyramid_size=minimum_pyramid_size,
            auto_initialize=auto_initialize,
            auto_mask=auto_mask,
            linear_pixel_size=linear_pixel_size,
            nonlinear_pixel_size=nonlinear_pixel_size,
        )

    def get_registration_options(self) -> dict[str, ty.Any]:
        """Return the elastix registration options selected in the UI."""
        return {
            "initialize_with_mask": self.initialize_with_mask_check.isChecked(),
            "minimum_pyramid_size": self.minimum_pyramid_spin.value(),
            "auto_initialize": self.auto_initialize_check.isChecked(),
            "auto_mask": self.auto_mask_check.isChecked(),
            "linear_pixel_size": self.linear_pixel_size_spin.value(),
            "nonlinear_pixel_size": self.nonlinear_pixel_size_spin.value(),
        }

    def on_update_registration_config(self, _: ty.Any = None) -> None:
        """Store the registration options in the config."""
        self.CONFIG.initialize_with_mask = self.initialize_with_mask_check.isChecked()
        self.CONFIG.minimum_pyramid_size = self.minimum_pyramid_spin.value()
        self.CONFIG.auto_initialize = self.auto_initialize_check.isChecked()
        self.CONFIG.auto_mask = self.auto_mask_check.isChecked()
        self.CONFIG.linear_pixel_size = self.linear_pixel_size_spin.value()
        self.CONFIG.nonlinear_pixel_size = self.nonlinear_pixel_size_spin.value()

    def _make_registration_option_widgets(self, side_widget: QWidget) -> QWidget:
        """Make the collapsible section with opt-in elastix registration options."""
        self.initialize_with_mask_check = hp.make_checkbox(
            self,
            "",
            tooltip=C.INITIALIZE_WITH_MASK_TOOLTIP,
            value=self.CONFIG.initialize_with_mask,
            func=self.on_update_registration_config,
        )
        self.minimum_pyramid_spin = hp.make_int_spin_box(
            self,
            minimum=0,
            maximum=1024,
            step_size=8,
            value=self.CONFIG.minimum_pyramid_size,
            suffix=" px",
            special_value="Default",
            tooltip=C.MINIMUM_PYRAMID_SIZE_TOOLTIP,
            func=self.on_update_registration_config,
        )
        self.auto_initialize_check = hp.make_checkbox(
            self,
            "",
            tooltip=C.AUTO_INITIALIZE_TOOLTIP,
            value=self.CONFIG.auto_initialize,
            func=self.on_update_registration_config,
        )
        self.auto_mask_check = hp.make_checkbox(
            self,
            "",
            tooltip=C.AUTO_MASK_TOOLTIP,
            value=self.CONFIG.auto_mask,
            func=self.on_update_registration_config,
        )
        self.linear_pixel_size_spin = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=100,
            step_size=0.5,
            value=self.CONFIG.linear_pixel_size,
            suffix=" um",
            special_value="Off",
            tooltip=C.LINEAR_PIXEL_SIZE_TOOLTIP,
            func=self.on_update_registration_config,
        )
        self.nonlinear_pixel_size_spin = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=100,
            step_size=0.5,
            value=self.CONFIG.nonlinear_pixel_size,
            suffix=" um",
            special_value="Off",
            tooltip=C.NONLINEAR_PIXEL_SIZE_TOOLTIP,
            func=self.on_update_registration_config,
        )
        settings = hp.make_advanced_collapsible(side_widget, "Registration options", allow_checkbox=False)
        settings.addRow(hp.make_label(self, "Initialize with mask"), self.initialize_with_mask_check)
        settings.addRow(hp.make_label(self, "Minimum pyramid size"), self.minimum_pyramid_spin)
        settings.addRow(hp.make_label(self, "Automatic start"), self.auto_initialize_check)
        settings.addRow(hp.make_label(self, "Automatic tissue mask"), self.auto_mask_check)
        settings.addRow(hp.make_label(self, "Linear pixel size"), self.linear_pixel_size_spin)
        settings.addRow(hp.make_label(self, "Non-linear pixel size"), self.nonlinear_pixel_size_spin)
        return settings

    def setup_events(self, state: bool = True) -> None:
        """Setup events."""
        connect(self._image_widget.dset_dlg.evt_loaded, self.on_load_image, state=state)
        connect(self._image_widget.dset_dlg.evt_closing, self.on_remove_image, state=state)
        connect(self._image_widget.dset_dlg.evt_import_project, self._on_load_from_project, state=state)
        connect(self._image_widget.dset_dlg.evt_files, self._on_pre_loading_images, state=state)
        connect(self._image_widget.dset_dlg.evt_rejected_files, self.on_maybe_add_attachment, state=state)
        connect(self._image_widget.dset_dlg.evt_resolution, self.on_update_resolution_from_table, state=state)

        connect(self.view.viewer.events.status, self._status_changed, state=state)
        # connect(self.view.widget.canvas.events.key_press, self._on_canvas_key_press, state=state)

        connect(self.modality_list.evt_show, self.on_show_modality, state=state)
        connect(self.modality_list.evt_rename, self.on_rename_modality, state=state)
        connect(self.modality_list.evt_resolution, self.on_update_resolution_from_list, state=state)
        connect(self.modality_list.evt_color, self.on_update_colormap, state=state)
        connect(self.modality_list.evt_delete, self.on_remove_modality, state=state)
        connect(self.modality_list.evt_hide_others, self.on_hide_modalities, state=state)
        connect(self.modality_list.evt_preview_preprocessing, self.on_preview, state=state)
        connect(self.modality_list.evt_preview_transform_preprocessing, self.on_preview, state=state)
        connect(self.modality_list.evt_preprocessing_close, self.on_preview_close, state=state)
        connect(self.registration_map.evt_message, self.show_status_message)
        connect(self.registration_map.evt_valid, self.on_validate_registrations)

        connect(QUEUE.evt_errored, self.on_registration_finished, state=state)
        connect(QUEUE.evt_finished, self.on_registration_finished, state=state)
        connect(QUEUE.evt_cancelled, self._refresh_quality_dialog, state=state)
        connect(QUEUE.evt_started, self._on_queue_started, state=state)
        connect(QUEUE.evt_empty, self.spinner.hide, state=state)

    def _on_queue_started(self, _task: ty.Any = None) -> None:
        """Show the spinner when a queued task starts.

        A bound method (rather than a lambda) lets Qt drop the connection to the global queue when the window is
        destroyed, so later tasks never touch a deleted spinner.
        """
        self.spinner.show()

    def on_registration_finished(self, task: Task, error: ty.Any = None) -> None:
        """Report the quality of the registrations, then open the viewer when requested.

        Called for finished and failed tasks; `error` is only given for failed ones.
        """
        if (task.metadata or {}).get("quality"):
            self._on_quality_measured(task, failed=error is not None)
            return
        self.show_registration_quality(task)
        self._refresh_quality_dialog(task)
        super().on_registration_finished(task, error)

    def on_open_quality_dialog(self) -> None:
        """Open the dialog with the measured quality of the registrations of the current project."""
        from image2image_reg.workflows.elastix import ElastixReg

        project_dir = self.registration_model.project_dir
        if not (project_dir / ElastixReg.REGISTERED_CONFIG_NAME).exists():
            hp.toast(
                self,
                "Not registered",
                "Register the project first, or load a project that was registered.",
                icon="warning",
                position="top_left",
            )
            return
        if self._quality_dlg is not None and self._quality_dlg.project_dir != project_dir:
            self._quality_dlg.close()
        if self._quality_dlg is None:
            from image2image.qt._wsi._quality import QualityDialog

            self._quality_dlg = QualityDialog(self, project_dir)
            self._quality_dlg.evt_measure.connect(self.on_measure_quality)
            self._quality_dlg.evt_close.connect(self.on_remove_quality_dialog)
            self._quality_dlg.set_measuring(QUEUE.is_queued(make_quality_task(project_dir).task_id))
        self._quality_dlg.show_in_center_of_widget(self)

    def on_remove_quality_dialog(self) -> None:
        """Forget the quality dialog once it is closed."""
        self._quality_dlg = None

    def on_measure_quality(self) -> None:
        """Queue measuring the quality of the registrations of the project shown in the quality dialog."""
        if self._quality_dlg is None:
            return
        task = make_quality_task(self._quality_dlg.project_dir)
        if QUEUE.is_queued(task.task_id):
            hp.toast(
                self, "Already queued", "The quality is already being measured.", icon="warning", position="top_left"
            )
            return
        if QUEUE.is_finished(task.task_id):
            self.queue_popup.queue_list.on_remove_task(task.task_id)
        QUEUE.add_task(task, add_delayed=False)
        self._quality_dlg.set_measuring(True)

    def _on_quality_measured(self, task: Task, failed: bool) -> None:
        """Show the quality that was measured again, or that it could not be measured."""
        self._refresh_quality_dialog(task)
        if failed:
            hp.toast(
                self,
                "Registration quality",
                "Could not measure the quality of all registrations, e.g. when their pre-processing changed since they"
                " were registered. See the queue for details.",
                icon="error",
                position="top_left",
            )
        else:
            self.show_registration_quality(task)

    def _refresh_quality_dialog(self, task: Task) -> None:
        """Show the latest quality in the quality dialog when it shows the project of the task."""
        project_dir = (task.metadata or {}).get("project_dir")
        if self._quality_dlg is None or project_dir is None or Path(project_dir) != self._quality_dlg.project_dir:
            return
        self._quality_dlg.refresh()
        self._quality_dlg.set_measuring(False)

    def show_registration_quality(self, task: Task) -> None:
        """Show the measured quality of each registration of the task's project (pass, warn or fail)."""
        from image2image_reg.elastix.quality import format_quality
        from image2image_reg.workflows.elastix import ElastixReg

        project_dir = (task.metadata or {}).get("project_dir")
        if not project_dir:
            return
        results = [result for result in ElastixReg.read_quality(project_dir) if result[2]]
        if not results:
            return
        lines = []
        for source, target, quality in results:
            logger.info(f"Quality of the registration of {source} to {target}: {format_quality(quality)}")
            lines.append(f"<b>{source} » {target}</b>: {format_quality(quality)}")
        lines.append("Click <b>Quality...</b> for the details.")
        statuses = {quality["status"] for _, _, quality in results}
        icon = "error" if "fail" in statuses else "warning" if "warn" in statuses else "success"
        hp.toast(self, "Registration quality", "<br>".join(lines), icon=icon, position="top_left", duration=15_000)

    def on_update_modality_name(self, old_name: str, modality: Modality) -> None:
        """Update modality."""
        self.registration_model.rename_modality(old_name, modality.name)
        layer = self.view.get_layer(old_name)
        if layer:
            layer.name = modality.name
        self.registration_map.populate_images()
        logger.trace(f"Updated modality name: {old_name} -> {modality.name}")

    def _read_and_preprocess(
        self, reader: BaseReader, pyramid: int, preprocessing: Preprocessing
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Read and preprocess an image, returning the image and its scale."""
        from image2image_reg.utils.preprocessing import preprocess_preview

        image, scale = self._read_image(reader, pyramid, thumbnail=pyramid == -1)
        image, resolution = preprocess_preview(image, reader.is_rgb, scale[0], preprocessing, resize=False)
        return image, (resolution, resolution)

    def on_populate_list(self) -> None:
        """Populate list."""
        # Add image(s) to the registration model
        wrapper = self.data_model.get_wrapper()
        if wrapper:
            for reader in wrapper.reader_iter():
                if not self.registration_model.has_modality(path=reader.path):
                    preprocessing = guess_preprocessing(reader)
                    preprocessing.channel_names = reader.channel_names
                    preprocessing.channel_indices = list(range(len(reader.channel_names)))
                    # images from different directories can share the same name, so make it unique
                    name, index = reader.clean_name, 1
                    while name in self.registration_model.modalities:
                        name = f"{reader.clean_name}-{index}"
                        index += 1
                    try:
                        self.registration_model.add_modality(
                            name=name,
                            path=reader.path,
                            pixel_size=reader.resolution,
                            channel_names=reader.channel_names,
                            preprocessing=preprocessing,
                            reader_kws=reader.reader_kws,
                            on_error="ignore",
                        )
                    except ValueError as exc:
                        logger.warning(f"Could not add '{reader.path}' to the project: {exc}")
                        hp.toast(
                            self, "Error", f"Could not add <b>{name}</b>: {exc}", icon="error", position="top_left"
                        )
        # Populate table
        self.modality_list.populate()
        self.registration_map.populate()

    def on_depopulate_list(self, keys: list[str]) -> None:
        """De-populate list."""
        wrapper = self.data_model.get_wrapper()
        if wrapper:
            for key in keys:
                reader = wrapper.get_reader_for_key(key)
                if reader and self.registration_model.has_modality(path=reader.path):
                    modality = self.registration_model.remove_modality(path=reader.path)
                    if modality:
                        self._cancel_image_job(modality)
                        self.view.remove_layer(modality.name)
                        self.view.remove_layer(f"{modality.name} (preview)")
        # Populate table
        self.modality_list.populate()
        self.registration_map.depopulate()

    def on_open_mask_dialog(self) -> None:
        """Open mask dialog."""
        if self._mask_dlg is None:
            from image2image.qt._wsi._mask import MaskDialog

            self._mask_dlg = MaskDialog(self)
            self._mask_dlg.evt_mask.connect(self.modality_list.toggle_mask)
            self._mask_dlg.evt_close.connect(self.on_remove_mask_dialog)
        self._mask_dlg.show_in_center_of_widget(self.mask_btn)

    def on_remove_mask_dialog(self) -> None:
        """Remove mask dialog."""
        if self._mask_dlg:
            self.view.remove_layer(self._mask_dlg.MASK_NAME)
            self._mask_dlg = None
            self.on_hide_not_previewed_modalities()
            logger.trace("Removed mask dialog.")

    def on_open_crop_dialog(self) -> None:
        """Open crop dialog."""
        if self._crop_dlg is None:
            from image2image.qt._wsi._mask import CropDialog

            self._crop_dlg = CropDialog(self)
            self._crop_dlg.evt_mask.connect(self.modality_list.toggle_crop)
            self._crop_dlg.evt_close.connect(self.on_remove_crop_dialog)
        self._crop_dlg.show_in_center_of_widget(self)

    def on_remove_crop_dialog(self) -> None:
        """Remove mask dialog."""
        if self._crop_dlg:
            self.view.remove_layer(self._crop_dlg.MASK_NAME)
            self._crop_dlg = None
            self.on_hide_not_previewed_modalities()
            logger.trace("Removed crop dialog.")

    def on_open_merge_dialog(self) -> None:
        """Open merge dialog."""
        # modalities = self.registration_model.get_image_modalities(with_attachment=False)
        # if not modalities or len(modalities) < 2:
        #     hp.toast(self, "Error", "Need more images to merge..", icon="error", position="top_left")
        #     return
        #
        # hp.select_from_list(self, "Select images to merge")

    def on_save_to_project(self) -> bool:
        """Save project to i2reg."""
        name = self.name_label.text()
        if not name:
            hp.toast(self, "Error", "Please provide a name for the project.", icon="error", position="top_left")
            return False
        output_dir = self.output_dir
        if output_dir is None:
            hp.toast(self, "Error", "Please provide an output directory.", icon="error", position="top_left")
            return False
        if not self._validate():
            return False
        path = self.save_model()
        if path:
            self.on_validate_path()
            hp.toast(self, "Saved", f"Saved project to {hp.hyper(path)}.", icon="success", position="top_left")
            logger.info(f"Saved project to {path}")
            return True
        return False

    def on_save_with_errors_to_project(self) -> None:
        """Save project to i2reg."""
        name = self.name_label.text()
        if not name:
            hp.toast(self, "Error", "Please provide a name for the project.", icon="error", position="top_left")
            return
        output_dir = self.output_dir
        if output_dir is None:
            hp.toast(self, "Error", "Please provide an output directory.", icon="error", position="top_left")
            return
        path = self.save_model()
        if path:
            hp.toast(self, "Saved", f"Saved project to {hp.hyper(path)}.", icon="success", position="top_left")
            logger.info(f"Saved project to {path}")

    def on_save_as_other_project(self) -> None:
        """Save project to Valis."""
        name = self.name_label.text()
        if not name:
            hp.toast(self, "Error", "Please provide a name for the project.", icon="error", position="top_left")
            return
        output_dir = self.output_dir
        if output_dir is None:
            hp.toast(self, "Error", "Please provide an output directory.", icon="error", position="top_left")
            return
        if not self._validate():
            return
        self.registration_model.merge_images = self.write_merged_check.isChecked()
        self.registration_model.name = name
        self.registration_model.output_dir = output_dir
        if self.registration_model.project_dir.with_suffix(".valis").exists() and not hp.confirm(
            self, f"Project <b>{self.registration_model.name}</b> already exists.<br><b>Overwrite?</b>"
        ):
            return
        try:
            obj = self.registration_model.to_valis(output_dir)
            if obj:
                hp.toast(
                    self, "Saved", f"Saved project to {hp.hyper(obj.project_dir)}.", icon="success", position="top_left"
                )
                logger.trace(f"Saved i2reg project to {obj.project_dir}")
        except (ValueError, FileNotFoundError):
            hp.toast(self, "Error", "Could not save project to I2Reg format.", icon="error", position="top_left")

    def on_load_from_project(self, _evt=None) -> None:
        """Load a previous project."""
        path_ = hp.get_filename(
            self, "Load I2Reg project", base_dir=self.CONFIG.output_dir, file_filter=ALLOWED_PROJECT_ELASTIX_FORMATS
        )
        self._on_load_from_project(path_)

    def _on_load_from_project(self, path_: PathLike) -> None:
        if path_:
            from image2image_reg.workflows.elastix import ElastixReg

            path_ = Path(path_)
            try:
                project_path = path_.parent if path_.is_file() else path_
                try:
                    project = ElastixReg.from_path(project_path, quick=True)
                except ValueError:
                    if not (project_path / ElastixReg.CONFIG_NAME).exists():
                        raise
                    ElastixReg.update_paths(project_path, project_path.parent)
                    project = ElastixReg.from_path(project_path, quick=True)
                if project:
                    # close open images while the old model is still active, so they are not removed from (or
                    # mixed into) the newly loaded project
                    if not self._close_images_before_loading_project():
                        return
                    self._registration_model = project
                    add_recent(project.project_dir, "elastix", "project")
                    self.output_dir = project.output_dir
                    self.name_label.setText(project.name)
                    modalities = project.get_image_modalities(with_attachment=False)
                    paths = [project.get_modality(modality).path for modality in modalities]
                    if paths:
                        self._image_widget.on_set_path(paths)
            except (OSError, KeyError, ValueError) as exc:
                self._notify_project_load_failed(path_, exc)

    def save_model(self) -> Path | None:
        """Save model in the current state."""
        name = self.name_label.text()
        if not name:
            hp.toast(self, "Error", "Please provide a name for the project.", icon="error", position="top_left")
            return None
        output_dir = self.output_dir
        if output_dir is None:
            hp.toast(self, "Error", "Please provide an output directory.", icon="error", position="top_left")
            return None
        self.registration_model.merge_images = self.write_merged_check.isChecked()
        self.registration_model.name = name
        self.registration_model.output_dir = output_dir
        if self.registration_model.project_dir.exists() and not hp.confirm(
            self, f"Project <b>{self.registration_model.name}</b> already exists.<br><b>Overwrite?</b>"
        ):
            return None
        path = self.registration_model.save()
        add_recent(self.registration_model.project_dir, "elastix", "project")
        logger.trace(f"Saved project to {self.registration_model.project_dir}")
        return path

    def on_close(self, force: bool = False) -> None:
        """Close project."""
        if self.registration_model and (
            force or hp.confirm(self, "Are you sure you want to close the project?", "Close project?")
        ):
            self._cancel_all_image_jobs()
            self.name_label.setText("")
            self._image_widget.on_close_dataset(force=True)
            self._registration_model = None
            # self.registration_model.reset_registration_paths()
            self.view.clear()
            self.modality_list.populate()
            self.registration_map.populate()
            # self.output_dir_label.setText("")
            # self.output_dir_label.setToolTip("")
            # self.output_dir = None
            logger.trace("Closed project.")

    def _setup_ui(self) -> None:
        """Create panel."""
        self._setup_statusbar_widgets()
        self.view = self._make_image_view(
            self, add_toolbars=True, allow_extraction=False, disable_controls=False, disable_new_layers=True
        )
        self.view.toolbar.tools_cross_btn.hide()
        self.view.toolbar.tools_colorbar_btn.hide()
        self.view.toolbar.tools_clip_btn.hide()
        self.view.toolbar.tools_save_btn.hide()
        self.view.toolbar.tools_scalebar_btn.hide()
        self.view.widget.canvas.events.key_press.connect(self._on_canvas_key_press)
        self._image_widget = LoadWidget(
            self,
            self.view,
            self.CONFIG,
            allow_channels=False,
            allow_save=False,
            available_formats=ALLOWED_ELASTIX_FORMATS,
            project_extension=[".i2wsireg.json", ".i2wsireg.toml", ".config.json", *ELASTIX_PROJECT_SUFFIXES, ".i2reg"],
            allow_geojson=True,
            allow_import_project=True,
            confirm_czi=True,
        )

        side_widget = QWidget()
        side_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        self.modality_list = QtModalityList(self)

        self.registration_map = RegistrationMap(self)
        self.mask_btn = hp.make_btn(
            self,
            "Mask...",
            tooltip="Open dialog where you can specify mask for images to focus the registration on specific part of"
            " the tissue...",
            func=self.on_open_mask_dialog,
        )
        self.crop_btn = hp.make_btn(
            self,
            "Crop...",
            tooltip="Open dialog where you can specify mask for images to crop the image to before the registration"
            " takes place...",
            func=self.on_open_crop_dialog,
        )
        # hp.disable_widgets(self.crop_btn, disabled=True)
        self.merge_btn = hp.make_btn(
            self, "Merge...", tooltip="Specify images to merge...", func=self.on_open_merge_dialog
        )
        self.merge_btn.hide()
        self.quality_btn = hp.make_btn(
            self,
            "Quality...",
            tooltip="Show how well each registration of the project overlays the images (tissue overlap, image"
            " similarity and sanity of the transform), and measure it again...",
            func=self.on_open_quality_dialog,
        )
        self._make_visibility_options()

        side_layout = hp.make_form_layout(parent=side_widget, margin=3)
        side_layout.addRow(self._image_widget)
        # Modalities
        side_layout.addRow(
            hp.make_h_layout(
                self.apply_btn,
                self.show_all_btn,
                self.hide_all_btn,
                self.recolor_btn,
                self.sort_btn,
                self.filter_modalities_by,
                margin=2,
                spacing=2,
                stretch_id=(5,),
            )
        )
        side_layout.addRow(self.modality_list)
        side_layout.addRow(hp.make_h_layout(self.use_preview_check, self.hide_others_check, margin=2, spacing=2))
        side_layout.addRow(hp.make_h_layout(self.mask_btn, self.crop_btn, self.merge_btn, self.quality_btn, spacing=2))
        # Registration paths
        self.registration_settings = hp.make_advanced_collapsible(
            side_widget,
            "Registration paths",
            allow_checkbox=False,
            allow_icon=False,
            warning_icon=("warning", {"color": THEMES.get_theme_color("warning")}),
        )
        self.registration_settings.addRow(self.registration_map)
        side_layout.addRow(self.registration_settings)
        # Registration options
        side_layout.addRow(self._make_registration_option_widgets(side_widget))
        # Advanced options
        self.hidden_settings = self._make_hidden_widgets(side_widget)
        side_layout.addRow(self.hidden_settings)
        # Project
        self.project_settings = self._make_output_widgets(side_widget)
        side_layout.addRow(self.project_settings)
        # Execution
        self._make_run_widgets(side_widget)
        self.project_settings.layout().addRow(
            hp.make_h_layout(self.save_btn, self.viewer_btn, self.close_btn, self.run_btn, stretch_id=(3,), spacing=2)
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.view.widget)
        splitter.addWidget(side_widget)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([800, 420])
        hp.make_h_layout(splitter, parent=self, margin=0)

    def on_validate_registrations(self, is_valid: bool, errors: list[str]) -> None:
        """Update registration paths."""
        self.registration_settings.warning_label.setToolTip("<br>".join(errors))
        self.registration_settings.set_warning_visible(not is_valid)

    def _setup_statusbar_widgets(self) -> None:
        """Initialize statusbar widgets."""
        self.pyramid_level = hp.make_combobox(
            self,
            list(PYRAMID_TO_LEVEL.keys()),
            tooltip="Index of the polygon to show in the fixed image.\nNegative values are used go from smallest to"
            " highest level.\nValue of 0 means that the highest resolution is shown which will be slow to pre-process.",
            object_name="statusbar_combobox",
        )
        self.pyramid_level.currentIndexChanged.connect(self.on_update_pyramid_level)
        self.pyramid_level.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)

        self.spinner, _ = hp.make_loading_gif(self, which="infinity", size=(20, 20), retain_size=False, hide=True)

    def _make_statusbar(self, statusbar) -> None:
        """Insert permanent widgets into status bar."""
        statusbar.insertPermanentWidget(0, self.pyramid_level)
        statusbar.insertPermanentWidget(1, hp.make_v_line())
        statusbar.insertPermanentWidget(2, self.spinner)

    def on_show_tutorial(self) -> None:
        """Quick tutorial."""
        from image2image.qt._dialogs._tutorial import show_elastix_tutorial

        if show_elastix_tutorial(self):
            self.CONFIG.update(first_time=False)


class ImageElastixWindow(ImageWsiWindow):
    """Image viewer dialog window container."""

    APP_NAME = "elastix"

    WINDOW_TITLE = f"image2elastix: WSI Registration app (v{__version__})"
    PROJECT_SUFFIX = ELASTIX_PROJECT_SUFFIX
    RUN_DISABLED: bool = False
    OTHER_PROJECT: str = "Valis"
    IS_VALIS = False

    def __init__(
        self,
        parent: QWidget | None,
        run_check_version: bool = True,
        project_dir: PathLike | None = None,
        **_kwargs: ty.Any,
    ):
        self.CONFIG = get_elastix_config()
        QUEUE.n_parallel = self.CONFIG.n_parallel
        super().__init__(parent, run_check_version=run_check_version, project_dir=project_dir)
        self.WINDOW_CONSOLE_ARGS = (("view", "viewer"), "data_model", ("data_model", "wrapper"), "registration_model")

    def _setup_ui(self) -> None:
        """Create panel and set central widget."""
        self.plugin = ImageElastixPlugin(self)
        self.setCentralWidget(self.plugin)

        # connect drops
        self.evt_dropped.connect(self.plugin.evt_dropped)

        self._make_menu()
        self._make_icon()
        self._make_statusbar()

    def _make_statusbar(self) -> None:
        """Make statusbar."""
        super()._make_statusbar()
        self.queue_btn = hp.make_qta_btn(self, "queue", tooltip="Open queue popup.", size_preset="small")
        self.queue_btn.clicked.connect(self.plugin.queue_popup.show)
        self.plugin._make_statusbar(self.statusbar)
        self.statusbar.insertPermanentWidget(3, self.queue_btn)

    def on_show_tutorial(self) -> None:
        """Quick tutorial."""
        from image2image.qt._dialogs._tutorial import show_elastix_tutorial

        if show_elastix_tutorial(self):
            self.CONFIG.update(first_time=False)


if __name__ == "__main__":  # pragma: no cover
    from image2image.main import run

    run(dev=True, tool="elastix", level=0)

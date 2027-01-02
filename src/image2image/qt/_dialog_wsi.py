"""Whole-slide registration mixin."""

from __future__ import annotations

import html
import os
import threading
import typing as ty
from collections import OrderedDict
from functools import partial
from pathlib import Path

import numpy as np
import qtextra.helpers as hp
import qtpy.QtWidgets as Qw
from image2image_io.config import CONFIG as READER_CONFIG
from koyo.timer import MeasureTimer
from koyo.typing import PathLike
from loguru import logger
from qtextra.config import THEMES
from qtextra.queue.popup import QUEUE, QueuePopup
from qtextra.queue.task import Task
from qtpy.QtCore import QRegularExpression, Qt, QThreadPool, Signal
from qtpy.QtGui import QKeyEvent, QRegularExpressionValidator
from superqt import ensure_main_thread
from superqt.utils import GeneratorWorker, create_worker, qdebounced

import image2image.constants as C
import image2image.qt.helpers as ih
from image2image.config import STATE, ValisConfig
from image2image.enums import ELASTIX_PROJECT_SUFFIXES, LEVEL_TO_PYRAMID, PYRAMID_TO_LEVEL
from image2image.models.data import DataModel
from image2image.qt._dialog_base import BasePluginMixin
from image2image.qt._dialog_mixins import SingleViewerMixin, SingleViewerPluginMixin
from image2image.qt._notify import QueueNotifier
from image2image.utils.utilities import MICROMETER_UNITS
from image2image.utils.valis import hash_preprocessing

if ty.TYPE_CHECKING:
    from collections.abc import Generator

    from image2image_io.readers import BaseReader
    from image2image_reg.models import Modality, Preprocessing
    from image2image_reg.workflows import ElastixReg, ValisReg
    from qtextra.widgets.qt_collapsible import QtCheckCollapsible
    from qtextraplot._napari.image import NapariImageView

    from image2image.config import ElastixConfig
    from image2image.qt._wsi._list import QtModalityItem, QtModalityList
    from image2image.qt._wsi._mask import CropDialog, MaskDialog


class ImageProcessingError(Exception):
    """Error raised while reading or preprocessing an image in the background."""


# Images read for the preview are kept in memory up to this size, so that changing the preprocessing options doesn't
# read them from disk again. The least recently used images are dropped first.
IMAGE_CACHE_MAX_BYTES = 1024**3


class ImageWsiPluginWidget(Qw.QWidget, BasePluginMixin, SingleViewerPluginMixin):
    """Whole-slide registration plugin widget."""

    _registration_model: ElastixReg | ValisReg | None = None

    WINDOW_TITLE: str
    PROJECT_SUFFIX: str
    RUN_DISABLED: bool
    OTHER_PROJECT: str
    IS_VALIS: bool
    CONFIG: ValisConfig | ElastixConfig

    # Widgets
    view: NapariImageView
    name_label: Qw.QLabel
    write_registered_check: Qw.QCheckBox
    write_not_registered_check: Qw.QCheckBox
    write_merged_check: Qw.QCheckBox
    as_uint8: Qw.QCheckBox
    clip_combo: Qw.QComboBox
    use_preview_check: Qw.QCheckBox
    hide_others_check: Qw.QCheckBox
    modality_list: QtModalityList
    pyramid_level: Qw.QComboBox
    hidden_settings: QtCheckCollapsible
    project_settings: Qw.QGroupBox

    _mask_dlg: MaskDialog | None = None
    _crop_dlg: CropDialog | None = None
    # visibility of each modality before 'Hide others' kicked in, so it can be restored afterwards
    _visibility_before_hide: dict[str, bool] | None = None

    evt_dropped = Signal("QEvent")

    def __init__(
        self,
        parent: Qw.QWidget | None,
        project_dir: PathLike | None = None,
        **_kwargs: ty.Any,
    ):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._setup_config()
        # images are read and preprocessed one at a time, off the GUI thread
        self._image_pool = QThreadPool(self)
        self._image_pool.setMaxThreadCount(1)
        # the most recent job of each modality (by identity, so that renaming doesn't matter) and every running job
        self._image_jobs: dict[int, GeneratorWorker] = {}
        self._running_image_jobs: set[GeneratorWorker] = set()
        # images read from disk (see `_read_image`), used from the worker thread too
        self._image_cache: OrderedDict[tuple, tuple[np.ndarray, tuple[float, float]]] = OrderedDict()
        self._image_cache_lock = threading.Lock()
        self.temporary_layers = {}
        self._setup_ui()
        self.queue_popup = QueuePopup(self)
        # persist the number of parallel tasks so it survives restarts
        self.queue_popup.n_tasks.valueChanged.connect(lambda value: self.CONFIG.update(n_parallel=value))
        if project_dir:
            self._on_load_from_project(project_dir)
        self.setup_i2reg_path()
        self.on_set_write_warning()

        # add extra actions
        QUEUE.add_action("Open in viewer", self.on_open_task_in_viewer, "viewer")
        app_name = "valis" if self.IS_VALIS else "elastix"
        QUEUE.add_action(f"Open in {app_name}", self.on_reopen_task, app_name)

    @staticmethod
    def _setup_config() -> None:
        READER_CONFIG.only_last_pyramid = True
        READER_CONFIG.init_pyramid = False
        READER_CONFIG.split_czi = True

    @staticmethod
    def make_registration_task(**kwargs: ty.Any) -> Task:
        """Make registration task."""
        raise NotImplementedError("Must implement method")

    def get_registration_options(self) -> dict[str, ty.Any]:
        """Return extra keyword arguments for `make_registration_task` selected in the UI."""
        return {}

    @property
    def registration_model(self) -> ElastixReg | ValisReg:
        """Registration model."""
        raise NotImplementedError("Must implement method")

    def _on_load_from_project(self, path_: PathLike) -> None:
        raise NotImplementedError("Must implement method")

    def save_model(self) -> Path | None:
        """Save model in the current state."""
        raise NotImplementedError("Must implement method")

    def on_close(self, force: bool = False) -> None:
        """Close project."""
        raise NotImplementedError("Must implement method")

    def _close_images_before_loading_project(self) -> bool:
        """Close all open images (after confirmation) so that a project can be loaded in their place."""
        if self.data_model.n_paths and not hp.confirm(
            self,
            "Loading a project will close the currently open images.<br><b>Do you want to continue?</b>",
            "Close images?",
        ):
            return False
        self._cancel_all_image_jobs()
        self._image_widget.on_close_dataset(force=True)
        return True

    def _notify_project_load_failed(self, path: PathLike, exc: Exception) -> None:
        """Log and notify the user that a project could not be loaded, including the reason."""
        logger.exception(f"Could not load project from {path}")
        hp.long_toast(
            self,
            "Could not load project",
            f"Could not load project from {hp.hyper(path)}.<br><b>Reason</b>: {html.escape(str(exc))}",
            icon="error",
            position="top_left",
        )

    def _read_and_preprocess(
        self, reader: BaseReader, pyramid: int, preprocessing: Preprocessing
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Read and preprocess an image, returning the image and its scale.

        This is called from a worker thread, so it must not touch any widgets.
        """
        raise NotImplementedError("Must implement method")

    def _read_image(
        self, reader: BaseReader, pyramid: int, thumbnail: bool = False
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Read a pyramid level (or the thumbnail) into memory, reusing the image if it was read before.

        The returned image is shared with later calls, so it is read-only. This is safe to call from a worker thread.
        """
        # the scale depends on the pixel size, which can be changed by the user
        key = (reader.key, pyramid, thumbnail, reader.resolution)
        with self._image_cache_lock:
            if key in self._image_cache:
                self._image_cache.move_to_end(key)
                return self._image_cache[key]
        if thumbnail:
            image, scale = reader.get_thumbnail()
        else:
            image, scale = reader.pyramid[pyramid], reader.scale_for_pyramid(pyramid)
        image = np.array(image)
        image.flags.writeable = False
        if image.nbytes <= IMAGE_CACHE_MAX_BYTES:
            with self._image_cache_lock:
                self._image_cache[key] = (image, scale)
                while sum(cached.nbytes for cached, _ in self._image_cache.values()) > IMAGE_CACHE_MAX_BYTES:
                    self._image_cache.popitem(last=False)
        return image, scale

    def _get_pyramid(self) -> int:
        """Pyramid level at which images are shown."""
        return PYRAMID_TO_LEVEL[self.pyramid_level.currentText()]

    def on_show_modality(self, modality: Modality, state: bool = True, overwrite: bool = False) -> None:
        """Show or hide the image of a modality, preprocessing it if 'Use preview' is checked."""
        self._cancel_image_job(modality)
        # ensure that the controls are shown
        if widget := self.modality_list.get_widget_for_modality(modality):
            widget.visible_btn.set_state(state, trigger=False)

        # hiding never requires (re-)processing of the image
        layer = self.view.get_layer(modality.name)
        if not state:
            if layer:
                layer.visible = False
            return

        # no need to re-process if the layer is already there
        pyramid = self._get_pyramid()
        preprocessing_hash = self._get_preprocessing_hash(modality, pyramid=pyramid)
        if layer and layer.metadata.get("preview_hash") == preprocessing_hash and not overwrite:
            layer.visible = True
            logger.trace(f"Already processed image {modality.name} with {pyramid} pyramid level ({preprocessing_hash})")
            return

        preprocessing = modality.preprocessing if self.use_preview_check.isChecked() else None
        self._show_image(modality, preprocessing, preprocessing_hash, pyramid, overwrite=overwrite)

    def on_preview(self, modality: Modality, preprocessing: Preprocessing | None = None) -> None:
        """Show the image of a modality with the specified (not yet applied) preprocessing."""
        if preprocessing is None:
            preprocessing = modality.preprocessing
        pyramid = self._get_pyramid()
        preprocessing_hash = self._get_preprocessing_hash(
            modality, preprocessing, preview=preprocessing is not None, pyramid=pyramid
        )
        self._show_image(modality, preprocessing, preprocessing_hash, pyramid)

    def _cancel_image_job(self, modality: Modality) -> None:
        """Cancel the pending job of a modality, if there is one.

        A job that has not started yet exits without doing anything, while the result of a running job is discarded.
        """
        worker = self._image_jobs.pop(id(modality), None)
        if worker is not None:
            worker.quit()

    def _cancel_all_image_jobs(self) -> None:
        """Cancel the pending jobs of all modalities and drop the images read for them, e.g. before the project or
        the window is closed.
        """
        for worker in self._image_jobs.values():
            worker.quit()
        self._image_jobs.clear()
        with self._image_cache_lock:
            self._image_cache.clear()

    def _is_current_image_job(self, worker: GeneratorWorker, modality: Modality) -> bool:
        """Check that a job was not superseded or cancelled and that its modality is still part of the project."""
        return (
            self._image_jobs.get(id(modality)) is worker
            and self.registration_model.modalities.get(modality.name) is modality
        )

    def _show_image(
        self,
        modality: Modality,
        preprocessing: Preprocessing | None,
        preprocessing_hash: str,
        pyramid: int,
        overwrite: bool = False,
    ) -> None:
        """Read (and preprocess) the image of a modality in a worker thread and show it once it's ready.

        Parameters
        ----------
        modality : Modality
            Modality to show.
        preprocessing : Preprocessing | None
            Preprocessing to apply. If None, the first channel is shown as-is.
        preprocessing_hash : str
            Hash stored in the layer's metadata, so that the image is not processed again unless something changed.
        pyramid : int
            Pyramid level to read.
        overwrite : bool
            Replace the existing layer instead of updating it.
        """
        self._cancel_image_job(modality)
        # Dataset loading has already populated the wrapper. Reuse it without rescanning project paths.
        wrapper = self.data_model.wrapper
        if not wrapper:
            return
        reader = wrapper.get_reader_for_path(modality.path)
        reader.resolution = modality.pixel_size
        name = modality.name
        read_and_preprocess = self._read_and_preprocess
        # the preprocessing dialog keeps editing its instance, so the worker gets a copy that matches the hash
        if preprocessing is not None:
            preprocessing = preprocessing.model_copy(deep=True)

        def _work() -> Generator[None, None, tuple[np.ndarray, tuple[float, float]]]:
            # yield before doing anything, so that a job that was cancelled before it started exits right away
            yield
            try:
                with MeasureTimer() as timer:
                    if preprocessing is None:
                        image = np.asarray(reader.get_channel(0, pyramid, split_rgb=False))
                        scale = reader.scale_for_pyramid(pyramid)
                    else:
                        image, scale = read_and_preprocess(reader, pyramid, preprocessing)
            except RuntimeError as exc:
                # superqt silently drops RuntimeErrors (e.g. from SimpleITK) without emitting errored/finished
                raise ImageProcessingError(str(exc)) from exc
            logger.trace(f"Processed image {name} in {timer()} at {pyramid} pyramid level ({image.shape})")
            return image, scale

        worker = create_worker(_work, _start_thread=False, _ignore_errors=True)
        worker.returned.connect(
            partial(
                self._on_image_ready, worker, modality, reader, preprocessing is not None, preprocessing_hash, overwrite
            )
        )
        worker.errored.connect(partial(self._on_image_failed, worker, modality))
        worker.finished.connect(partial(self._on_image_job_finished, worker, modality))
        self._image_jobs[id(modality)] = worker
        self._running_image_jobs.add(worker)
        self._image_pool.start(worker)

    def _on_image_ready(
        self,
        worker: GeneratorWorker,
        modality: Modality,
        reader: BaseReader,
        preprocessed: bool,
        preprocessing_hash: str,
        overwrite: bool,
        result: tuple[np.ndarray, tuple[float, float]],
    ) -> None:
        """Add processed image to the viewer, unless the job was superseded or the modality was removed."""
        if not self._is_current_image_job(worker, modality):
            return
        image, scale = result
        name = modality.name
        # only unprocessed RGB images keep their color channels
        rgb = not preprocessed and image.ndim == 3 and image.shape[-1] in (3, 4)
        layer = self.view.get_layer(name)
        if layer and (overwrite or layer.rgb != rgb):
            self.view.remove_layer(name)
        widget = self.modality_list.get_widget_for_modality(modality)
        kws = {"rgb": True} if rgb else {"colormap": "gray" if widget is None else widget.colormap}
        self.view.add_image(
            image,
            name=name,
            scale=scale,
            units=MICROMETER_UNITS,
            blending="additive",
            metadata={"key": reader.key, "preview_hash": preprocessing_hash},
            **kws,
        )

    def _on_image_failed(self, worker: GeneratorWorker, modality: Modality, exc: Exception) -> None:
        """Report error raised while reading or preprocessing an image."""
        if not self._is_current_image_job(worker, modality):
            return
        logger.opt(exception=exc).error(f"Failed to process image '{modality.name}'.")
        hp.toast(self, "Failed to process image", f"Failed to process image '{modality.name}': {exc}", icon="error")

    def _on_image_job_finished(self, worker: GeneratorWorker, modality: Modality) -> None:
        """Forget about a job that finished, was aborted or failed."""
        self._running_image_jobs.discard(worker)
        if self._image_jobs.get(id(modality)) is worker:
            del self._image_jobs[id(modality)]

    def on_populate_list(self) -> None:
        """Populate list."""
        raise NotImplementedError("Must implement method")

    def on_depopulate_list(self, keys: list[str]) -> None:
        """Populate list."""
        raise NotImplementedError("Must implement method")

    def _validate(self) -> bool:
        """Validate project."""
        is_valid, errors = self.registration_model.validate(require_paths=True)
        if not is_valid:
            from image2image.qt._dialogs._errors import ErrorsDialog

            dlg = ErrorsDialog(self, errors)
            dlg.show()
        return is_valid

    def _queue_registration_model(
        self, add_delayed: bool, save: bool = True, cli: bool = False, cli_command_func: ty.Callable | None = None
    ) -> bool | Task:
        """Queue registration model."""
        if not self.registration_model:
            return False
        if not self._validate():
            return False
        if save and not self.save_model():
            return False
        ih.warn_if_uint8(self)
        task = self.make_registration_task(
            project=self.registration_model,
            write_transformed=self.write_registered_check.isChecked(),
            write_attached=self.write_attached_check.isChecked(),
            write_not_registered=self.write_not_registered_check.isChecked(),
            write_merged=self.write_merged_check.isChecked(),
            write_native=self.write_native_check.isChecked(),
            as_uint8=self.as_uint8.isChecked(),
            rename=self.rename_check.isChecked(),
            clip=self.clip_combo.currentText(),
            with_i2reg=not self.RUN_DISABLED,
            cli_command_func=cli_command_func,
            **self.get_registration_options(),
        )
        if task:
            if cli:
                return task
            if QUEUE.is_queued(task.task_id):
                hp.toast(
                    self, "Already queued", "This task is already in the queue.", icon="warning", position="top_left"
                )
                return False
            if QUEUE.is_finished(task.task_id):
                self.queue_popup.queue_list.on_remove_task(task.task_id)
                logger.info(f"Removed finished task {task.task_id}.")
            QUEUE.add_task(task, add_delayed=add_delayed)
        return True

    def on_run(self) -> None:
        """Execute registration."""
        self._queue_registration_model(add_delayed=False)

    def on_run_no_save(self) -> None:
        """Execute registration."""
        self._queue_registration_model(add_delayed=False, save=False)

    def on_queue(self) -> None:
        """Queue registration."""
        self._queue_registration_model(add_delayed=True)

    def on_queue_no_save(self) -> None:
        """Queue registration."""
        self._queue_registration_model(add_delayed=True, save=False)

    def on_copy_to_clipboard(self, which: str = "all") -> None:
        """Copy command to clipboard."""
        task = self._queue_registration_model(add_delayed=False, save=False, cli=True)
        if not isinstance(task, Task):
            return
        # Valis has no pre-processing command, so commands are selected by name rather than by position
        name = {"preprocess": "preprocess", "registration": "register", "transformation": "write"}.get(which)
        commands = [" ".join(command) for command in task.command_iter() if name is None or name in command]
        if commands:
            commands_str = "; ".join(commands)
            commands_str = commands_str.replace("--no_color --debug", "--debug")
            hp.copy_text_to_clipboard(commands_str)
            logger.trace(f"Copied command to clipboard: {commands_str}")

    def on_validate_path(self, _: ty.Any = None) -> None:
        """Validate project path."""
        name = self.name_label.text()
        object_name = ""
        try:
            if not name:
                object_name = "error"
            if name and self.output_dir:
                path = self.output_dir / name
                model = self._registration_model
                if model and path.resolve() == model.project_dir.with_suffix(""):
                    path = model.project_dir
                elif self.IS_VALIS or path.suffix not in ELASTIX_PROJECT_SUFFIXES:
                    path = path.with_suffix(self.PROJECT_SUFFIX)
                if path.exists():
                    object_name = "warning"
        except Exception:  # noqa
            object_name = "error"
        hp.set_object_name(self.name_label, object_name=object_name)

    def on_remove_modality(self, modality: Modality) -> None:
        """Remove modality from the project."""
        keys = self.data_model.get_key_for_path(modality.path)
        for key in keys:
            self._image_widget.dset_dlg.on_remove_dataset(key)
        self.modality_list.populate()

    def on_update_resolution_from_table(self, key: str) -> None:
        """Update resolution."""
        reader = self.data_model.get_reader_for_key(key)
        if not reader:
            return
        modality = self.registration_model.get_modality(name_or_path=reader.path)
        if not modality:
            return
        modality.pixel_size = reader.resolution
        item: QtModalityItem = self.modality_list.get_widget_for_modality(modality)
        if item:
            item.resolution_label.setText(f"{reader.resolution:.5f}")
        self.on_update_resolution_of_modality(modality)

    def on_update_resolution_from_list(self, modality: Modality) -> None:
        """Update resolution."""
        keys = self.data_model.get_key_for_path(modality.path)
        for key in keys:
            self._image_widget.dset_dlg.on_set_resolution(key, modality.pixel_size)
        self.on_update_resolution_of_modality(modality)

    def on_update_resolution_of_modality(self, modality: Modality) -> None:
        """Redraw the modality after its pixel size has changed."""
        widget = self.modality_list.get_widget_for_modality(modality)
        self.on_show_modality(modality, state=widget.visible_btn.currentState() if widget else True)
        logger.trace(f"Updated resolution of modality: {modality.name} ({modality.pixel_size})")

    def on_update_colormap(self, modality: Modality, color: np.ndarray):
        """Update colormap."""
        layer = self.view.get_layer(modality.name)
        if layer:
            layer.colormap = color

    def _get_preprocessing_hash(
        self,
        modality: Modality,
        preprocessing: Preprocessing | None = None,
        preview: bool | None = None,
        pyramid: int | None = None,
    ) -> str:
        preview = preview if preview is not None else self.use_preview_check.isChecked()
        pyramid = pyramid or PYRAMID_TO_LEVEL[self.pyramid_level.currentText()]
        if preprocessing is None:
            preprocessing = modality.preprocessing

        return (
            hash_preprocessing(preprocessing, pyramid=pyramid, pixel_size=modality.pixel_size)
            if preview
            else f"pyramid={pyramid}; pixel_size={modality.pixel_size}"
        )

    def _on_pre_loading_images(self, filelist: list[str | dict[str, ty.Any]]) -> None:
        """Before files are loaded, we can check whether all files come from the same directory."""
        # if path is already defined, let's not do anything
        if self.output_dir_label.text():
            return
        common_output_dir = []
        for path_or_dict in filelist:
            path = path_or_dict if isinstance(path_or_dict, str) else path_or_dict["path"]
            path = Path(path)
            if path.is_file():
                path = path.parent
            if path.name == "Images":
                path = path.parent
            if path.suffix in (*ELASTIX_PROJECT_SUFFIXES, ".valis"):
                path = path.parent
            common_output_dir.append(path)
        # update the output directory if the directory is currently not set AND all the files are coming from the
        # same base directory
        if not self.output_dir and len(set(common_output_dir)) == 1:
            self.output_dir = common_output_dir[0]
            self.output_dir_label.setText(hp.hyper(self.output_dir))
            self.output_dir_label.setToolTip(str(self.output_dir))
            logger.trace(f"Automatically set output directory to {self.output_dir}")

    def on_maybe_add_attachment(self, filelist: list[str]) -> None:
        """Add attachment modalities to the project."""
        if not filelist:
            return
        # select where to attach the modalities
        if not self.registration_model.modalities:
            hp.toast(self, "Error", "Please load fixed image first.", icon="error", position="top_left")
            return

        options = {key: key for key in self.registration_model.get_image_modalities(with_attachment=False)}
        if len(options) == 0:
            hp.toast(self, "Error", "No modalities to attach to.", icon="error", position="top_left")
            return
        choice = options.popitem()[0] if len(options) == 1 else hp.choose(self, options, "Select modality to attach to")

        if not choice:
            return

        for widget in self.modality_list.widget_iter():
            if widget and widget.modality.name == choice:
                widget.auto_add_attachments(filelist)
                break

    @ensure_main_thread
    def on_load_image(self, model: DataModel, _channel_list: list[str]) -> None:
        """Load fixed image."""
        if model and model.n_paths:
            hp.toast(
                self, "Loaded data", f"Loaded model with {model.n_paths} paths.", icon="success", position="top_left"
            )
            self.on_populate_list()
        else:
            logger.warning(f"Failed to load data - model={model}")

    def on_update_pyramid_level(self) -> None:
        """Update pyramid level."""
        self._on_update_pyramid_level()

    def _on_update_pyramid_level(self) -> None:
        """Update pyramid level."""
        level = PYRAMID_TO_LEVEL[self.pyramid_level.currentText()]
        if level == 0 and not hp.confirm(
            self,
            "Please confirm if you wish to preview the full-resolution image.<br><b>Pre-processing might take"
            " a bit of time.</b>",
            "Please confirm",
        ):
            self.pyramid_level.setCurrentText(LEVEL_TO_PYRAMID[-1])
            return
        self.on_show_modalities()
        logger.trace(f"Updated pyramid level to {level}")

    def on_recolor(self) -> None:
        """Recolor."""
        menu = hp.make_menu(self)
        hp.make_menu_item(
            self,
            "Update colors - use standard palette",
            menu=menu,
            func=lambda _: self.modality_list.on_change_colors("normal"),
        )
        hp.make_menu_item(
            self,
            "Update colors - use bright palette",
            menu=menu,
            func=lambda _: self.modality_list.on_change_colors("bright"),
        )
        hp.make_menu_item(
            self,
            "Update colors - use protanomaly-friendly palette",
            menu=menu,
            func=lambda _: self.modality_list.on_change_colors("protanomaly"),
        )
        hp.make_menu_item(
            self,
            "Update colors - use deuteranomaly-friendly palette",
            menu=menu,
            func=lambda _: self.modality_list.on_change_colors("deuteranomaly"),
        )
        hp.make_menu_item(
            self,
            "Update colors - use tritanomaly-friendly palette",
            menu=menu,
            func=lambda _: self.modality_list.on_change_colors("tritanomaly"),
        )
        menu.addSeparator()
        hp.make_menu_item(
            self,
            "Update colors - use random colors",
            menu=menu,
            func=lambda _: self.modality_list.on_change_colors("random"),
        )
        hp.show_below_widget(menu, self.recolor_btn)

    def on_sort(self) -> None:
        """Sort modalities."""
        menu = hp.make_menu(self)
        hp.make_menu_item(
            self,
            "Sort by name (ascending)",
            menu=menu,
            func=lambda _: self.modality_list.on_sort_modalities("name", reverse=True),
        )
        hp.make_menu_item(
            self,
            "Sort by name (descending)",
            menu=menu,
            func=lambda _: self.modality_list.on_sort_modalities("name", reverse=False),
        )
        hp.make_menu_item(
            self,
            "Sort by path (ascending)",
            menu=menu,
            func=lambda _: self.modality_list.on_sort_modalities("path", reverse=True),
        )
        hp.make_menu_item(
            self,
            "Sort by path (descending)",
            menu=menu,
            func=lambda _: self.modality_list.on_sort_modalities("path", reverse=False),
        )
        hp.show_below_widget(menu, self.sort_btn)

    def on_apply(self) -> None:
        """Apply."""
        menu = hp.make_menu(self)
        if self.registration_model.n_registrations == 0:
            hp.make_menu_item(self, "Rename...", menu=menu, func=self._on_rename)
        hp.make_menu_item(self, "Select channels...", menu=menu, func=self._on_select_channels)
        hp.make_menu_item(
            self, "Estimate translation to reference...", menu=menu, func=self._on_estimate_translation_all
        )
        menu.addSeparator()
        hp.make_menu_from_options(
            self,
            menu,
            [
                "Intensity: Histogram equalization (only)",
                "Intensity: Contrast enhancement (only)",
                "Intensity: Histogram equalization & Contrast enhancement",
                "Intensity: Clip to percentile 99% (only)",
                "Intensity: Clip to percentile 95% (only)",
                None,
                "Spatial: Downsample x1",
                "Spatial: Downsample x2",
                "Spatial: Downsample x3",
                None,
                "Default: Brightfield",
                "Default: Fluorescence",
                "Default: DAPI",
                "Default: PAS",
                "Default: H&E",
                "Default: postAF(Brightfield)",
                "Default: postAF(EGFP)",
                None,
                "Channel(id): 0",
                "Channel(name): DAPI",
                "Channel(name): EGFP",
            ],
            func=self._on_apply_action,
        )
        hp.show_below_widget(menu, self.apply_btn)

    def _on_select_channels(self) -> None:
        """Select channels."""
        channel_names: list[str] = []
        for name in self.registration_model.get_image_modalities(with_attachment=False):
            modality = self.registration_model.modalities[name]
            channel_names.extend(modality.channel_names)
        selected = hp.choose_from_list(self, list(set(channel_names)))

        if not selected:
            return
        for name in self.registration_model.get_image_modalities(with_attachment=False):
            modality = self.registration_model.modalities[name]
            modality.preprocessing.select_channels(channel_names=selected)
        self.modality_list.update_preprocessing_info()
        self.on_show_modalities()

    def _on_estimate_translation_all(self) -> None:
        """Estimate translation of every unlocked image modality to a reference modality chosen by the user."""
        from image2image.qt._wsi._auto_translate import AutoTranslateDialog, make_reference_picker

        widgets: dict[str, QtModalityItem] = {}
        for modality, widget in self.modality_list.model_widget_iter():
            if widget._preprocessing_dlg is not None:
                hp.warn_pretty(
                    self,
                    "Please apply or close all open pre-processing dialogs before estimating translations.",
                    "Pre-processing dialog open",
                )
                return
            widgets[modality.name] = widget

        modalities = {
            name: self.registration_model.modalities[name]
            for name in self.registration_model.get_image_modalities(with_attachment=False)
            if self.registration_model.modalities[name].preprocessing is not None and name in widgets
        }
        if len(modalities) < 2:
            hp.warn_pretty(self, "Load at least two images before estimating translations.", "Not enough images")
            return

        preselected = None
        if self.IS_VALIS:
            try:
                preselected = self.registration_model.reference
            except ValueError:  # reference points to a modality that no longer exists
                preselected = None
        dialog = make_reference_picker(self, list(modalities), preselected)
        accepted = dialog.exec_() == Qw.QDialog.DialogCode.Accepted
        option = dialog.option
        dialog.deleteLater()
        if not accepted or option not in modalities:
            return
        reference = modalities[option]

        targets, skipped = [], []
        for name, modality in modalities.items():
            if name == reference.name:
                continue
            if widgets[name].lock_btn.isLocked():
                skipped.append(name)
            else:
                targets.append(modality)
        if not targets:
            hp.warn_pretty(self, "All other images are locked.", "Nothing to align")
            return

        progress = AutoTranslateDialog(self, reference, targets, skipped)
        progress.evt_translation.connect(self._on_translation_estimated)
        progress.start()
        # the dialog refuses to close while its worker runs, and is deleted by `exec_` once closed
        # (WA_DeleteOnClose), so it must not be accessed after this
        progress.exec_()

    def _on_translation_estimated(self, name: str, translate_x: float, translate_y: float) -> None:
        """Apply an estimated translation to a modality and refresh its layer."""
        modality = self.registration_model.modalities.get(name)
        if modality is None or modality.preprocessing is None:
            return
        modality.preprocessing.translate_x = round(translate_x)
        modality.preprocessing.translate_y = round(translate_y)
        widget = self.modality_list.get_widget_for_modality(modality)
        if widget is not None:
            widget.on_update_preprocessing()
        self.on_show_modalities()
        logger.trace(f"Auto-translation of {name} set to x={translate_x:.1f}, y={translate_y:.1f}.")

    def _on_rename(self) -> None:
        """Rename channels."""
        from qtextra.dialogs.qt_text_replace import QtTextReplace

        names = list(self.registration_model.get_image_modalities(with_attachment=False))
        dlg = QtTextReplace(self, names)
        if dlg.exec_() == Qw.QDialog.DialogCode.Accepted:
            new_names = dlg.newTexts()
            for old_name, new_name in zip(names, new_names, strict=False):
                if old_name == new_name:
                    continue
                modality = self.registration_model.modalities[old_name]
                widget = self.modality_list.get_widget_for_modality(modality)
                self.on_rename_modality(widget, new_name)
                widget._set_from_model()

    def _on_apply_action(self, option: str) -> None:
        """Apply action."""
        from image2image.qt._wsi._preprocessing import handle_default

        # if not self.registration_model.get_image_modalities(with_attachment=False) or not hp.confirm(
        #     self,
        #     "Please confirm if you wish to apply the selected pre-processing to all modalities.",
        #     "Please confirm",
        # ):
        #     return

        histogram, contrast, factor, default, channel_id, channel_name, percentile = (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        if option.startswith("Intensity:"):
            histogram = "Histogram equalization (only)" in option or "&" in option
            contrast = "Contrast enhancement (only)" in option or "&" in option
            percentile = "Off"
            clip = "Clip to percentile" in option
            if clip:
                percentile = int(option.split("percentile")[-1].split("%")[0])
                histogram = False
                contrast = False
                default = f"Clip to percentile {percentile}%"
        if option.startswith("Spatial"):
            factor = int(option.split("x")[-1])
        if option.startswith("Default"):
            default = option.split(": ")[-1]
        if option.startswith("Channel(id)"):
            channel_id = int(option.split(": ")[-1])
        if option.startswith("Channel(name)"):
            channel_name = option.split(": ")[-1]

        if all(v is None for v in [histogram, contrast, factor, default, channel_id, channel_name]):
            logger.warning("Failed to parse pre-processing option.")
            return

        for name in self.registration_model.get_image_modalities(with_attachment=False):
            modality = self.registration_model.modalities[name]
            if not modality.preprocessing:
                continue
            if default is not None:
                modality.preprocessing.update_from_another(
                    handle_default(default, modality.preprocessing, valis=self.IS_VALIS)
                )
            if histogram is not None:
                modality.preprocessing.equalize_histogram = histogram
                modality.preprocessing.clip_percentile = None
            if contrast is not None:
                modality.preprocessing.contrast_enhance = contrast
                modality.preprocessing.clip_percentile = None
            if percentile is not None:
                modality.preprocessing.clip_percentile = percentile
            if factor is not None:
                modality.preprocessing.downsample = factor
            if channel_id is not None:
                modality.preprocessing.select_channel(channel_id=channel_id)
            if channel_name is not None:
                modality.preprocessing.select_channel(channel_name=channel_name)

            logger.trace(
                f"Updated pre-processing of {name} with default={default}; histogram={histogram}; contrast={contrast};"
                f" factor={factor}; channel_id={channel_id}; channel_name={channel_name}"
            )
        self.modality_list.update_preprocessing_info()
        self.on_show_modalities()

    @qdebounced(timeout=250)
    def on_show_modalities(self, _: ty.Any = None) -> None:
        """Show modality images."""
        self._on_show_modalities()

    def _on_show_modalities(self) -> None:
        """Show modality images."""
        self.CONFIG.update(use_preview=self.use_preview_check.isChecked())
        # self.on_hide_not_previewed_modalities()
        for modality, widget in self.modality_list.model_widget_iter():
            self.on_show_modality(modality, state=widget.visible_btn.currentState())  # , overwrite=True)

    def on_hide_not_previewed_modalities(self) -> None:
        """Show only the modalities being previewed when 'Hide others' is on, otherwise restore user's selection."""
        previewed: set[str] = set()
        if self.hide_others_check.isChecked():
            widget: QtModalityItem
            for modality, widget in self.modality_list.model_widget_iter():
                if (
                    widget._preprocessing_dlg is not None
                    or (self._crop_dlg is not None and self._crop_dlg.current_modality == modality)
                    or (self._mask_dlg is not None and self._mask_dlg.current_modality == modality)
                ):
                    previewed.add(modality.name)

        # nothing is being previewed (or 'Hide others' is off) - restore whatever the user had selected
        if not previewed:
            self._restore_modality_visibility()
            return

        if self._visibility_before_hide is None:
            self._visibility_before_hide = {
                modality.name: widget.visible_btn.currentState()
                for modality, widget in self.modality_list.model_widget_iter()
            }
        for modality, widget in self.modality_list.model_widget_iter():
            widget.visible_btn.set_state(modality.name in previewed, trigger=True)

    def _restore_modality_visibility(self) -> None:
        """Restore visibility of modalities from before 'Hide others' was applied."""
        visibility, self._visibility_before_hide = self._visibility_before_hide, None
        if not visibility:
            return
        for modality, widget in self.modality_list.model_widget_iter():
            if modality.name in visibility:
                widget.visible_btn.set_state(visibility[modality.name], trigger=True)

    def on_hide_modalities(
        self, visible_modalities: Modality | list[Modality] | list[str], hide: bool | None = None
    ) -> None:
        """Hide other modalities."""
        self.on_hide_not_previewed_modalities()

    def on_reopen_task(self, task: Task) -> None:
        """Reopen task."""
        if not task.metadata:
            return
        project_dir = Path(task.metadata.get("project_dir", ""))
        if not project_dir.exists():
            logger.warning(f"Project directory {project_dir} does not exist.")
            return
        if not self.registration_model or self.registration_model.project_dir != project_dir:
            if not hp.confirm(
                self,
                f"Do you want to reopen the project from {hp.hyper(project_dir)}?"
                f"<br><br>Note: This will close the current project.",
                "Reopen project",
            ):
                return
        self._on_load_from_project(project_dir)

    def on_open_task_in_viewer(self, task: Task) -> None:
        """Open task in a viewer."""
        metadata = task.metadata
        if "project_dir" not in metadata:
            return
        path = Path(metadata["project_dir"]) / "Images"
        if path.exists():
            self.on_open_viewer("--file_dir", str(path))

    def on_open_in_viewer(self) -> None:
        """Open registration in viewer."""
        if self.registration_model:
            path = self.registration_model.project_dir / "Images"
            if path.exists():
                self.on_open_viewer("--file_dir", str(path))
                hp.toast(
                    self,
                    "Opening viewer...",
                    f"Opening viewer for {hp.hyper(path, path.name)}.",
                    icon="info",
                    position="top_left",
                )
                logger.trace("Opening viewer.")
            else:
                logger.warning("No image registration model available.")

    def on_open_in_viewer_and_close_project(self) -> None:
        """Open registration in viewer and then close it."""
        self.on_open_in_viewer()
        self.on_close(force=True)

    def on_preview_close(self, modality: Modality) -> None:
        """Preview was closed."""
        preview = self.use_preview_check.isChecked()
        for modality_, widget in self.modality_list.model_widget_iter():
            if modality.name == modality_.name:
                self.on_show_modality(modality_, state=widget.visible_btn.currentState(), overwrite=not preview)
        # restore other modalities if they were hidden while previewing
        self.on_hide_not_previewed_modalities()

    def on_rename_modality(self, widget, new_name: str) -> None:
        """Rename modality."""
        modality = widget.modality
        if not new_name:
            hp.set_object_name(widget.name_label, object_name="error")
            return
        if modality.name == new_name:
            return
        if new_name in self.registration_model.modalities:
            hp.toast(self, "Error", f"Name <b>{new_name}</b> already exists.", icon="error", position="top_left")
            widget.name_label.setText(modality.name)
            return
        old_name = modality.name
        modality.name = new_name
        self.on_update_modality_name(old_name, modality)

    def on_update_modality_name(self, old_name: str, modality: Modality) -> None:
        """Update modality name."""
        self.registration_model.modalities[modality.name] = self.registration_model.modalities.pop(old_name)
        self.on_show_modality(modality)
        self.on_populate_list()
        logger.trace(f"Updated modality name from {old_name} to {modality.name}")

    def on_registration_finished(self, task: Task, _: ty.Any = None) -> None:
        """Open registration in viewer."""
        if self.CONFIG.open_when_finished:
            path = Path(task.task_name) / "Images"
            if path.exists() and len(list(path.glob("*.ome.tiff"))) > 0:
                self.on_open_viewer("--file_dir", str(path))
                logger.trace("Registration finished - opening viewer.")
            else:
                hp.toast(self, "Error", f"Failed to open viewer for {path!s}.", icon="error", position="top_left")

    def on_remove_image(self, model: DataModel, channel_names: list[str], keys: list[str]) -> None:
        """Remove image."""
        self.on_depopulate_list(keys)

    def on_save_to_project(self) -> bool:
        """Save project."""
        raise NotImplementedError("Must implement method")

    def on_save_with_errors_to_project(self) -> bool:
        """Save project."""
        raise NotImplementedError("Must implement method")

    def on_save_as_other_project(self) -> None:
        """Save as other project."""
        raise NotImplementedError("Must implement method")

    def on_save_and_close_project(self) -> None:
        """Save and close project."""
        saved = self.on_save_to_project()
        if saved:
            self.on_close(force=True)

    def _make_output_widgets(self, side_widget: Qw.QWidget) -> Qw.QGroupBox:
        # regex = r"^[a-zA-Z0-9_\-.,=]"
        regex = r"^[a-zA-Z0-9_\-.,;=]{1,50}$"

        self.name_label = hp.make_line_edit(
            side_widget,
            "",
            tooltip="Project name.",
            placeholder=f"e.g. project{self.PROJECT_SUFFIX}",
            func=self.on_validate_path,
            func_changed=self.on_validate_path,
            validator=QRegularExpressionValidator(QRegularExpression(regex)),
        )
        self.output_dir_label = hp.make_label(side_widget, "", tooltip="", enable_url=True)
        self.output_dir_btn = hp.make_qta_btn(
            side_widget,
            "folder",
            tooltip="Change the output directory.",
            func=self.on_set_output_dir,
            size_preset="normal",
            standout=True,
        )

        project_settings = hp.make_group_box(self, f"{self.APP_NAME.capitalize()} project")
        project_layout = hp.make_form_layout(parent=project_settings, margin=(6, 6, 6, 6))
        project_layout.addRow(hp.make_label(side_widget, "Name"), self.name_label)
        project_layout.addRow(
            hp.make_h_layout(
                hp.make_label(side_widget, "Output directory", alignment=Qt.AlignmentFlag.AlignLeft),
                self.output_dir_btn,
                stretch_id=(0,),
                spacing=1,
                margin=1,
            ),
        )
        project_layout.addRow(self.output_dir_label)
        return project_settings

    def _make_visibility_options(self) -> None:
        self.apply_btn = hp.make_qta_btn(
            self,
            "magic",
            tooltip="Apply preprocessing to all modalities.",
            func=self.on_apply,
            size_preset="normal",
            standout=True,
        )

        self.show_all_btn = hp.make_qta_btn(
            self,
            "visible_on",
            tooltip="Show all modalities",
            func=self.modality_list.on_show_all,
            size_preset="normal",
            standout=True,
        )
        self.hide_all_btn = hp.make_qta_btn(
            self,
            "visible_off",
            tooltip="Hide all modalities",
            func=self.modality_list.on_hide_all,
            size_preset="normal",
            standout=True,
        )
        self.recolor_btn = hp.make_qta_btn(
            self,
            "color_palette",
            tooltip="Change colors...",
            func=self.on_recolor,
            size_preset="normal",
            standout=True,
        )
        self.sort_btn = hp.make_qta_btn(
            self,
            "sort",
            tooltip="Sort list by...",
            func=self.on_sort,
            size_preset="normal",
            standout=True,
        )
        self.filter_modalities_by = hp.make_line_edit(
            self,
            placeholder="Type in modality name...",
            func_changed=self.modality_list.on_filter_by_dataset_name,
        )

        self.use_preview_check = hp.make_checkbox(
            self,
            "Use preview image",
            tooltip="Use preview image for viewing instead of the first channel only.",
            value=self.CONFIG.use_preview,
            func=self.on_show_modalities,
        )
        self.hide_others_check = hp.make_checkbox(
            self,
            "Hide others",
            tooltip="When previewing, hide other images to reduce clutter.",
            checked=self.CONFIG.hide_others,
            func=self.on_hide_not_previewed_modalities,
        )

    def _make_hidden_widgets(self, side_widget: Qw.QWidget) -> QtCheckCollapsible:
        self.write_check = hp.make_checkbox(
            self,
            "",
            tooltip="Quickly toggle between writing or not writing of images.",
            value=False,
            func=self.on_toggle_write,
        )
        self.write_registered_check = hp.make_checkbox(
            self,
            "",
            tooltip="Write registered images.",
            value=self.CONFIG.write_registered,
            func=self.on_update_config,
        )
        self.write_not_registered_check = hp.make_checkbox(
            self,
            "",
            tooltip="Write original, not-registered images (those without any transformations such as target).",
            value=self.CONFIG.write_not_registered,
            func=self.on_update_config,
        )
        self.write_attached_check = hp.make_checkbox(
            self,
            "",
            tooltip="Write attached modalities (images, shapes or points).",
            value=self.CONFIG.write_attached,
            func=self.on_update_config,
        )
        self.write_native_check = hp.make_checkbox(
            self,
            "",
            tooltip="Write images at native resolution.",
            value=self.CONFIG.write_native,
            func=self.on_update_config,
        )
        self.write_merged_check = hp.make_checkbox(
            self,
            "",
            tooltip="Merge non- and transformed images into a single image.",
            value=self.CONFIG.write_merged,
            func=self.on_update_config,
        )
        hp.disable_widgets(self.write_merged_check, disabled=True)

        self.rename_check = hp.make_checkbox(
            self,
            "",
            tooltip="Rename images during writing. By default names will be written as:"
            " <source_name>_to_<target_name>.ome.tiff, however, they can also be named as <original_name>.ome.tiff",
            value=self.CONFIG.rename,
            func=self.on_update_config,
        )
        self.clip_combo = hp.make_combobox(
            self,
            ["ignore", "clip", "remove", "part-remove"],
            value=self.CONFIG.clip,
            tooltip="What to do about points/shapes outside of the image when using non-linear transformation.<br>"
            "<b>ignore</b> will do nothing to points outside of the image.<br>"
            "<b>clip</b> will clip points to the image size.<br>"
            "<b>remove</b> will remove points outside of the image.<br>"
            "<b>part-remove</b> will remove points outside of the image, but keep the part that is inside.",
            func=self.on_update_config,
        )

        self.as_uint8 = hp.make_checkbox(
            self,
            "",
            tooltip=C.UINT8_TOOLTIP,
            value=self.CONFIG.as_uint8,
            func=self.on_update_config,
        )

        hidden_settings = hp.make_advanced_collapsible(
            side_widget,
            "Export options",
            allow_checkbox=False,
            allow_icon=False,
            warning_icon=("warning", {"color": THEMES.get_theme_color("error")}),
        )
        hidden_settings.addRow(hp.make_label(self, "Write/don't write"), self.write_check)
        hidden_settings.addRow(hp.make_label(self, "Write registered images"), self.write_registered_check)
        hidden_settings.addRow(hp.make_label(self, "Write unregistered images"), self.write_not_registered_check)
        hidden_settings.addRow(hp.make_label(self, "Write in native resolution"), self.write_native_check)
        hidden_settings.addRow(hp.make_label(self, "Write attached modalities"), self.write_attached_check)
        hidden_settings.addRow(hp.make_label(self, "Write merged images"), self.write_merged_check)
        hidden_settings.addRow(hp.make_label(self, "Rename images"), self.rename_check)
        hidden_settings.addRow(hp.make_label(self, "Clip"), self.clip_combo)
        hidden_settings.addRow(
            hp.make_label(self, "Reduce data size"),
            hp.make_h_layout(
                self.as_uint8,
                hp.make_warning_label(
                    self,
                    C.UINT8_WARNING,
                    size_preset="normal",
                    icon_name=("warning", {"color": THEMES.get_theme_color("warning")}),
                ),
                spacing=2,
                stretch_id=(0,),
            ),
        )
        return hidden_settings

    def on_update_config(self, _: ty.Any = None) -> None:
        """Update values in config."""
        self.CONFIG.write_not_registered = self.write_not_registered_check.isChecked()
        self.CONFIG.write_registered = self.write_registered_check.isChecked()
        self.CONFIG.write_attached = self.write_attached_check.isChecked()
        self.CONFIG.write_native = self.write_native_check.isChecked()
        self.CONFIG.write_merged = self.write_merged_check.isChecked()
        self.CONFIG.rename = self.rename_check.isChecked()
        self.CONFIG.as_uint8 = self.as_uint8.isChecked()
        self.CONFIG.clip = self.clip_combo.currentText()
        self.on_set_write_warning()

    def on_toggle_write(self) -> None:
        """Toggle between write/no-write of images."""
        write = self.write_check.isChecked()
        self.write_registered_check.setChecked(write)
        self.write_not_registered_check.setChecked(write)
        self.write_attached_check.setChecked(write)
        self.write_merged_check.setChecked(write)
        self.on_set_write_warning()

    def on_set_write_warning(self) -> None:
        """Enable warning."""
        tooltip = []
        if not any(
            [
                self.CONFIG.write_not_registered,
                self.CONFIG.write_registered,
                self.CONFIG.write_attached,
                self.CONFIG.write_merged,
            ]
        ):
            tooltip.append("- Current settings will not export any images as all <b>write</b> options are disabled.")
        if not self.CONFIG.write_attached and self.registration_model and self.registration_model.has_attachments():
            tooltip.append("- There are attachments in the project but they won't be exported.")
        if self.CONFIG.as_uint8:
            tooltip.append(
                "- Images will be converted to uint8 to reduce file size. This can lead to data loss and should be used"
                " with caution."
            )
        self.hidden_settings.warning_label.setToolTip("<br>".join(tooltip))
        self.hidden_settings.set_warning_visible(len(tooltip) > 0)

    def on_clear_project(self) -> None:
        """Clear project."""
        if hp.confirm(self, "Are you sure you wish to clear all project data?<br><b>This action cannot be undone.</b>"):
            self.registration_model.clear(clear_all=True)

    def on_save_menu(self) -> None:
        """Save menu."""
        menu = hp.make_menu(self.save_btn)
        hp.make_menu_item(self, "Save", menu=menu, func=self.on_save_to_project, icon="save")
        hp.make_menu_item(
            self,
            "Save (ignore errors, not recommended)",
            menu=menu,
            func=self.on_save_with_errors_to_project,
            icon="save",
        )
        hp.make_menu_item(self, "Save and close", menu=menu, func=self.on_save_and_close_project, icon="save")
        hp.show_above_widget(menu, self.save_btn)

    def on_view_menu(self) -> None:
        """Save menu."""
        menu = hp.make_menu(self.viewer_btn)
        hp.make_menu_item(self, "Open in viewer", menu=menu, func=self.on_open_in_viewer, icon="viewer")
        hp.make_menu_item(
            self, "Open in viewer and close", menu=menu, func=self.on_open_in_viewer_and_close_project, icon="viewer"
        )
        menu.addSeparator()
        hp.make_menu_item(
            self,
            "Open when finished",
            menu=menu,
            checkable=True,
            checked=self.CONFIG.open_when_finished,
            func=lambda _: self.CONFIG.update(open_when_finished=not self.CONFIG.open_when_finished),
        )
        hp.show_above_widget(menu, self.viewer_btn)

    def on_close_menu(self) -> None:
        """Save menu."""
        menu = hp.make_menu(self.close_btn)
        hp.make_menu_item(self, "Close", menu=menu, func=self.on_close, icon="delete")
        hp.make_menu_item(
            self, "Close (without confirmation)", menu=menu, func=lambda: self.on_close(True), icon="delete"
        )
        hp.show_above_widget(menu, self.close_btn)

    def on_run_menu(self) -> None:
        """Menu."""
        menu = hp.make_menu(self.run_btn)
        hp.make_menu_item(
            self,
            "Run registration",
            menu=menu,
            func=self.on_run,
            icon="run",
            tooltip="Perform registration. Images will open in the viewer when finished.",
            disabled=self.RUN_DISABLED,
        )
        hp.make_menu_item(
            self,
            "Run registration (without saving, not recommended)",
            menu=menu,
            func=self.on_run_no_save,
            icon="run",
            tooltip="Perform registration. Images will open in the viewer when finished. Project will not be"
            " saved before adding to the queue.",
            disabled=self.RUN_DISABLED,
        )
        hp.make_menu_item(
            self,
            "Queue registration",
            menu=menu,
            func=self.on_queue,
            icon="queue",
            tooltip="Registration task will be added to the queue and you can start it manually.",
            disabled=self.RUN_DISABLED,
        )
        hp.make_menu_item(
            self,
            "Queue registration (without saving, not recommended)",
            menu=menu,
            func=self.on_queue_no_save,
            icon="queue",
            tooltip="Registration task will be added to the queue and you can start it manually. Project will not be"
            " saved before adding to the queue.",
            disabled=self.RUN_DISABLED,
        )

        menu.addSeparator()
        hp.make_menu_item(
            self,
            "Copy preprocessing, registration + transformation command to clipboard",
            menu=menu,
            func=lambda: self.on_copy_to_clipboard("all"),
            icon="cli",
            tooltip="Copy the preprocessing, registration, and transformation commands to the clipboard.",
        )
        hp.make_menu_item(
            self,
            "Copy preprocessing command to clipboard",
            menu=menu,
            func=lambda: self.on_copy_to_clipboard("preprocess"),
            icon="cli",
            tooltip="Copy the preprocessing command to the clipboard.",
        )
        hp.make_menu_item(
            self,
            "Copy registration command to clipboard",
            menu=menu,
            func=lambda: self.on_copy_to_clipboard("registration"),
            icon="cli",
            tooltip="Copy the registration command to clipboard so it can be executed externally.",
        )
        hp.make_menu_item(
            self,
            "Copy transformation command to clipboard",
            menu=menu,
            func=lambda: self.on_copy_to_clipboard("transformation"),
            icon="cli",
            tooltip="Copy the registration command to clipboard so it can be executed externally.",
        )
        menu.addSeparator()
        hp.make_menu_item(
            self,
            f"Save as {self.OTHER_PROJECT} project",
            menu=menu,
            func=self.on_save_as_other_project,
            icon="save",
            tooltip=f"Tries to save the project as {self.OTHER_PROJECT} project, without any guarantees.",
        )
        menu.addSeparator()
        hp.make_menu_item(
            self,
            "Clear project (remove all data)",
            menu=menu,
            func=self.on_clear_project,
            icon="delete",
            tooltip="Clears all data from the project, excluding the configuration file.",
        )
        hp.show_above_mouse(menu)

    def _make_run_widgets(self, side_widget: Qw.QWidget) -> None:
        self.save_btn = hp.make_qta_btn(
            self,
            "save",
            size_preset="normal",
            tooltip=f"Save {self.APP_NAME.capitalize()} project to disk.",
            func=self.on_save_to_project,
            func_menu=self.on_save_menu,
            standout=True,
        )
        self.viewer_btn = hp.make_qta_btn(
            side_widget,
            "viewer",
            func=self.on_open_in_viewer,
            func_menu=self.on_view_menu,
            tooltip="Open the project in the viewer. This only makes sense if registration is complete.",
            standout=True,
            size_preset="normal",
        )
        self.close_btn = hp.make_qta_btn(
            side_widget,
            "delete",
            tooltip="Close project (without saving)",
            func=self.on_close,
            func_menu=self.on_close_menu,
            standout=True,
            size_preset="normal",
        )
        self.run_btn = hp.make_btn(
            side_widget,
            "Execute...",
            tooltip="Immediately execute registration",
            properties={"with_menu": True},
            func=self.on_run_menu,
        )

    def _make_config_menu(self) -> Qw.QMenu:
        menu = super()._make_config_menu()
        menu.addSeparator()
        hp.make_menu_item(self, "Set i2reg path", menu=menu, icon="env", func=self.on_set_i2reg_path)
        return menu

    def on_set_i2reg_path(self) -> None:
        """Set i2reg path."""
        env_path = Path(self.CONFIG.env_i2reg) if self.CONFIG.env_i2reg else Path.cwd()
        base_dir = env_path.parent if env_path.is_file() else env_path
        env_path = hp.get_filename(self, "Select i2reg executable", base_dir)
        if env_path and Path(env_path).exists():
            self.RUN_DISABLED = False
            os.environ["IMAGE2IMAGE_I2REG_PATH"] = str(env_path)
            self.CONFIG.update(env_i2reg=str(env_path))

    def _status_changed(self, event) -> None:
        """Forward status change to parent window if it supports it."""
        parent = self.parent()
        if parent and hasattr(parent, "_status_changed"):
            parent._status_changed(event)

    def show_status_message(self, message: str) -> None:
        """Show status message on parent window status bar."""
        parent = self.parent()
        if parent and hasattr(parent, "statusbar") and parent.statusbar:
            parent.statusbar.showMessage(message)

    def setup_i2reg_path(self) -> None:
        """Use the i2reg executable from the environment or, when not set, from the config."""
        if not os.environ.get("IMAGE2IMAGE_I2REG_PATH", None) and self.CONFIG.env_i2reg:
            env_path = Path(self.CONFIG.env_i2reg)
            if env_path.exists():
                os.environ["IMAGE2IMAGE_I2REG_PATH"] = str(env_path)
                logger.trace(f"Set i2reg path to {env_path}.")
        # re-evaluate here: the class attribute was computed at import, before the path above was set
        if STATE.allow_valis_run:
            self.RUN_DISABLED = False

    def keyPressEvent(self, evt: QKeyEvent) -> None:
        """Key press event."""
        if not self._handle_qt_key_press_event(evt):
            return super().keyPressEvent(evt)
        return None

    def on_handle_key_press(self, key: int) -> bool:
        """Handle key-press event."""
        return self._handle_key_press(key)

    def _handle_key_press(self, key: int) -> bool:
        if key == Qt.Key.Key_G:
            self.on_toggle_grid()
            return True
        if key == Qt.Key.Key_H:
            self.hide_others_check.setChecked(not self.hide_others_check.isChecked())
            return True
        if key == Qt.Key.Key_P:
            self.use_preview_check.setChecked(not self.use_preview_check.isChecked())
            return True
        return False

    def can_window_be_closed(self) -> bool:
        """Check whether the window can be closed."""
        return not QUEUE.is_running()


class ImageWsiWindow(SingleViewerMixin):
    """Whole-slide registration window wrapper."""

    WINDOW_TITLE: str
    PROJECT_SUFFIX: str
    RUN_DISABLED: bool
    OTHER_PROJECT: str
    IS_VALIS: bool
    CONFIG: ValisConfig | ElastixConfig

    plugin: ImageWsiPluginWidget

    def __init__(
        self,
        parent: Qw.QWidget | None,
        run_check_version: bool = True,
        project_dir: PathLike | None = None,
        **kwargs: ty.Any,
    ):
        super().__init__(
            parent,
            getattr(self, "WINDOW_TITLE", "Whole-slide registration"),
            run_check_version=run_check_version,
        )
        self._setup_config()
        self.queue_popup = self.plugin.queue_popup
        self.queue_btn.clicked.connect(self.queue_popup.show)  # noqa
        self._queue_notifier = QueueNotifier(self)
        # the plugin is created in `_setup_ui` (called by the base class) without the project, so load it here
        if project_dir:
            self.plugin._on_load_from_project(project_dir)

    @staticmethod
    def _setup_config() -> None:
        READER_CONFIG.only_last_pyramid = True
        READER_CONFIG.init_pyramid = False
        READER_CONFIG.split_czi = True

    def closeEvent(self, evt: ty.Any) -> None:
        """Close window, cancelling any queued image jobs so that closing doesn't have to wait for them."""
        super().closeEvent(evt)
        if evt.isAccepted() and hasattr(self, "plugin"):
            self.plugin._cancel_all_image_jobs()

    @property
    def view(self):
        if hasattr(self, "plugin"):
            return self.plugin.view
        return getattr(self, "_view_fallback", None)

    @view.setter
    def view(self, val):
        if hasattr(self, "plugin"):
            self.plugin.view = val
        else:
            self._view_fallback = val

    @property
    def CONFIG(self):
        if hasattr(self, "plugin"):
            return self.plugin.CONFIG
        return getattr(self, "_config_fallback", None)

    @CONFIG.setter
    def CONFIG(self, val):
        if hasattr(self, "plugin"):
            self.plugin.CONFIG = val
        else:
            self._config_fallback = val

    def setup_events(self, state: bool = True) -> None:
        if hasattr(self, "plugin"):
            self.plugin.setup_events(state)

    def __getattr__(self, name: str) -> ty.Any:
        if name != "plugin" and hasattr(self, "plugin"):
            return getattr(self.plugin, name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

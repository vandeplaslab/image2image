"""Dialog window base class."""

from __future__ import annotations

import typing as ty
from functools import partial
from time import monotonic

import qtextra.helpers as hp
from image2image_io.config import CONFIG as READER_CONFIG
from koyo.timer import MeasureTimer
from loguru import logger
from napari.layers import Image, Layer, Points, Shapes
from qtextra.config import THEMES
from qtextra.dialogs.qt_logger import QtLoggerDialog
from qtextra.mixins import IndicatorMixin
from qtextra.widgets.qt_button_icon import QtThemeButton
from qtextraplot._napari.mixins import ImageViewMixin
from qtpy.QtCore import QEvent, QProcess, Qt, QTimer, Signal  # type: ignore[attr-defined]
from qtpy.QtGui import QKeyEvent, QKeySequence
from qtpy.QtWidgets import QMainWindow, QMenu, QMenuBar, QProgressBar, QStatusBar, QWidget

from image2image.config import STATE, SingleAppConfig, get_app_config
from image2image.models.data import DataModel
from image2image.qt._mixins import NewVersionMixin, ThemeMixin
from image2image.utils._appdirs import USER_LOG_DIR
from image2image.utils.utilities import (
    MICROMETER_UNITS,
    PIXEL_UNITS,
    get_cached_contrast_limits,
    get_colormap,
    get_next_color,
    log_exception_or_error,
)

if ty.TYPE_CHECKING:
    from image2image_io.readers import BaseReader
    from koyo.typing import PathLike
    from qtextraplot._napari.image.wrapper import NapariImageView

    from image2image.utils.recent import RecentItem

KEY_EVENT_DEDUPLICATE_TIMEOUT = 0.05


class BasePluginMixin(ImageViewMixin):
    """Base mixin for all plugins containing viewer helper logic."""

    APP_NAME: str = ""
    CONFIG: SingleAppConfig

    _console = None
    view: NapariImageView | None = None
    data_model: DataModel
    logger_dlg: QtLoggerDialog
    temporary_layers: dict[str, Layer]
    _last_canvas_shortcut: tuple[int, float] | None = None

    def _get_native_key_event(self, evt: object) -> QKeyEvent | None:
        """Return the Qt key event from either Qt or napari event objects."""
        native_event = evt.native if hasattr(evt, "native") else evt
        if hasattr(native_event, "key"):
            return ty.cast(QKeyEvent, native_event)
        return None

    def _is_duplicate_canvas_shortcut(self, key: int) -> bool:
        """Return True if a Qt key event immediately follows a handled canvas shortcut."""
        if self._last_canvas_shortcut is None:
            return False
        last_key, last_time = self._last_canvas_shortcut
        if key != last_key:
            self._last_canvas_shortcut = None
            return False
        is_duplicate = monotonic() - last_time <= KEY_EVENT_DEDUPLICATE_TIMEOUT
        if not is_duplicate:
            self._last_canvas_shortcut = None
        return is_duplicate

    def _on_canvas_key_press(self, evt: object) -> None:
        """Handle napari canvas key events without forwarding them through QWidget handling."""
        key_event = self._get_native_key_event(evt)
        if key_event is None:
            return
        try:
            key = key_event.key()
            if self._handle_key_press(key):
                key_event.accept()
                self._last_canvas_shortcut = (key, monotonic())
        except RuntimeError:
            return

    def _handle_qt_key_press_event(self, evt: object) -> bool:
        """Handle a Qt key event and return True when it should not propagate further."""
        key_event = self._get_native_key_event(evt)
        if key_event is None:
            return False
        try:
            key = key_event.key()
            if self._is_duplicate_canvas_shortcut(key):
                key_event.accept()
                return True
            if self._handle_key_press(key):
                key_event.accept()
                return True
        except RuntimeError:
            return True
        return False

    def _handle_key_press(self, key: int) -> bool:
        """Handle a key press and return True if the shortcut was consumed."""
        return False

    def _toggle_channel(
        self, model: DataModel, view_wrapper: NapariImageView, name: str, state: bool, view_kind: str
    ) -> None:
        if name not in view_wrapper.layers:
            logger.warning(f"Layer '{name}' not found in the view.")
            self.image_layer, self.shape_layer, self.points_layer = self._plot_reader_layers(
                model, view_wrapper, [name], view_kind, True
            )
            return
        view_wrapper.layers[name].visible = state

    def _toggle_all_channels(
        self,
        model: DataModel,
        view_wrapper: NapariImageView,
        state: bool,
        view_kind: str,
        channel_names: list[str] | None = None,
    ) -> None:
        wrapper = model.wrapper
        if not wrapper:
            for layer in view_wrapper.layers:
                if isinstance(layer, Image | Shapes):
                    if channel_names and layer.name not in channel_names:
                        continue
                    layer.visible = state
        else:
            for name in wrapper.channel_names():
                if channel_names and name not in channel_names:
                    continue
                if state and name not in view_wrapper.layers:
                    logger.warning(f"Layer '{name}' not found in the view.")
                    self.image_layer, self.shape_layer, self.points_layer = self._plot_reader_layers(
                        model, view_wrapper, [name], view_kind, True
                    )
                    continue
                if name in view_wrapper.layers:
                    view_wrapper.layers[name].visible = state

    @staticmethod
    def _plot_reader_layers(
        model: DataModel,
        view_wrapper: NapariImageView,
        channel_list: list[str] | None = None,
        view_kind: str = "view",
        scale: bool = False,
    ) -> tuple[list[Image] | None, list[Shapes] | None, list[Points] | None]:
        wrapper = model.wrapper
        if not wrapper:
            logger.error("Failed to get wrapper.")
            return None, None, None
        if channel_list is None:
            channel_list = wrapper.channel_names()
        image_layer, shape_layer, points_layer = [], [], []

        need_reset = len(view_wrapper.layers) == 0
        zoom = view_wrapper.viewer.scene.camera.zoom
        center = view_wrapper.viewer.scene.camera.center
        image_index = 0
        for _index, (name, array, reader) in enumerate(wrapper.channel_image_for_channel_names_iter(channel_list)):
            if name not in channel_list:
                continue
            logger.trace(f"Adding '{name}' to view...")
            with MeasureTimer() as timer:
                if name in view_wrapper.layers:
                    if reader.reader_type == "shapes":
                        shape_layer.append(view_wrapper.layers[name])
                    elif reader.reader_type == "points":
                        points_layer.append(view_wrapper.layers[name])
                    else:
                        image_layer.append(view_wrapper.layers[name])
                    continue

                # get current transform and scale
                # current_affine = reader.transform
                current_affine = wrapper.get_affine(reader, reader.resolution) if scale else reader.transform

                current_scale = reader.scale if scale else (1, 1)
                current_units = MICROMETER_UNITS if scale else PIXEL_UNITS
                try:
                    if reader.reader_type == "shapes" and hasattr(reader, "to_shapes_kwargs"):
                        display_type = reader.display_type or READER_CONFIG.shape_display
                        if display_type == "points" and hasattr(reader, "to_points_kwargs"):
                            face_color = get_next_color(0, view_wrapper.layers, "points")
                            kws = reader.to_points_kwargs(name=name, affine=current_affine, face_color=face_color)
                            kws.update(scale=current_scale, units=current_units)
                            logger.trace(f"Adding '{name}' to {view_kind} with {len(kws['data']):,} points...")
                            points_layer.append(view_wrapper.viewer.add_points(**kws))
                        else:
                            edge_color = get_next_color(0, view_wrapper.layers, "shapes")
                            kws = reader.to_shapes_kwargs(name=name, affine=current_affine, edge_color=edge_color)
                            kws.update(scale=current_scale, units=current_units)
                            logger.trace(f"Adding '{name}' to {view_kind} with {len(kws['data']):,} shapes...")
                            shape_layer.append(view_wrapper.viewer.add_shapes(**kws))
                    elif reader.reader_type == "points" and hasattr(reader, "to_points_kwargs"):
                        face_color = get_next_color(0, view_wrapper.layers, "points")
                        kws = reader.to_points_kwargs(name=name, affine=current_affine, face_color=face_color)
                        kws.update(scale=current_scale, units=current_units)
                        logger.trace(f"Adding '{name}' to {view_kind} with {len(kws['data']):,} points...")
                        points_layer.append(view_wrapper.viewer.add_points(**kws))
                    else:
                        if array is None:
                            raise ValueError(f"Failed to get array for '{name}'.")
                        contrast_limits, contrast_limits_range = get_cached_contrast_limits(
                            (str(getattr(reader, "path", "")), name), array
                        )
                        if any(v in name.lower() for v in ("brightfield", "bright")):
                            colormap = "gray"
                        else:
                            colormap = get_colormap(image_index, view_wrapper.layers)
                        image_index += 1
                        image_layer.append(
                            view_wrapper.viewer.add_image(
                                array,
                                name=name,
                                blending="additive",
                                colormap=colormap,
                                visible=name in channel_list,
                                affine=current_affine,
                                scale=current_scale,
                                units=current_units,
                                contrast_limits=contrast_limits,
                            )
                        )
                        if contrast_limits_range:
                            image_layer[-1].contrast_limits_range = contrast_limits_range
                    logger.trace(f"Added '{name}' to {view_kind} in {timer()}.")
                except (TypeError, ValueError, AssertionError):
                    logger.exception(f"Failed to add '{name}' to {view_kind}.")
                    continue
        if need_reset:
            view_wrapper.viewer.reset_view()
        else:
            if zoom:
                view_wrapper.viewer.scene.camera.zoom = zoom
            if center:
                view_wrapper.viewer.scene.camera.center = center
        return image_layer, shape_layer, points_layer

    @staticmethod
    def _get_reader_for_key(model: DataModel, key: str) -> tuple[BaseReader | None, str | None]:
        wrapper = model.wrapper
        if not wrapper:
            logger.error("Failed to get wrapper.")
            return None, None
        reader = wrapper.data[key]
        return reader, f"temporary-{reader.reader_type}"

    def _plot_temporary_layer(
        self,
        model: DataModel,
        view_wrapper: NapariImageView,
        key: str,
        channel_index: int,
        scale: bool = False,
    ) -> None:
        wrapper = model.wrapper
        if not wrapper:
            logger.error("Failed to get wrapper.")
            return
        with MeasureTimer() as timer:
            reader = wrapper.data[key]

            # get current transform and scale
            current_affine = wrapper.get_affine(reader, reader.resolution) if scale else reader.transform
            current_scale = reader.scale if scale else (1, 1)
            current_units = MICROMETER_UNITS if scale else PIXEL_UNITS
            full_channel_name = f"{reader.channel_names[channel_index]} | {key}"

            # get temporary layer
            name = f"temporary-{reader.reader_type}"
            layer, updated = None, False
            if name in view_wrapper.layers:
                layer = view_wrapper.layers[name]

            if reader.reader_type == "shapes" and hasattr(reader, "to_shapes_kwargs"):
                view_wrapper.remove_layer(name)
                if READER_CONFIG.shape_display == "points" and hasattr(reader, "to_points_kwargs"):
                    face_color = get_next_color(0, view_wrapper.layers, "points")
                    layer_data = reader.to_points_kwargs(face_color=face_color, name=name, affine=current_affine)
                    layer_data.update(scale=current_scale, units=current_units)
                    collected_in = timer(since_last=True)
                    layer = view_wrapper.viewer.add_points(**layer_data)
                    plotted_in = timer(since_last=True)
                else:
                    edge_color = get_next_color(0, view_wrapper.layers, "shapes")
                    layer_data = reader.to_shapes_kwargs(name=name, affine=current_affine, edge_color=edge_color)
                    layer_data.update(scale=current_scale, units=current_units)
                    collected_in = timer(since_last=True)
                    layer = view_wrapper.viewer.add_shapes(**layer_data)
                    plotted_in = timer(since_last=True)
            elif reader.reader_type == "points" and hasattr(reader, "to_points_kwargs"):
                view_wrapper.remove_layer(name)
                channel_name = reader.channel_names[channel_index]
                layer_data = reader.to_points_kwargs(face_color=channel_name, name=name, affine=current_affine)
                layer_data.update(scale=current_scale, units=current_units)
                collected_in = timer(since_last=True)
                layer = view_wrapper.viewer.add_points(**layer_data)
                plotted_in = timer(since_last=True)
            else:
                array = reader.get_channel_pyramid(channel_index)
                collected_in = timer(since_last=True)
                contrast_limits, contrast_limits_range = get_cached_contrast_limits(
                    (str(getattr(reader, "path", "")), full_channel_name), array
                )
                if any(v in name.lower() for v in ("brightfield", "bright")):
                    colormap = "gray"
                elif layer:
                    colormap = layer.colormap
                else:
                    colormap = get_colormap(channel_index, view_wrapper.layers)
                if layer and len(array) == 1:
                    layer_name = layer.metadata.get("name", " | ")
                    if layer_name.split(" | ")[1] == full_channel_name.split(" | ")[1]:
                        layer.data = array[0]
                        layer.contrast_limits = contrast_limits
                        updated = True
                if not updated:
                    view_wrapper.remove_layer(name)
                    layer = view_wrapper.viewer.add_image(
                        array,
                        name=name,
                        blending="additive",
                        colormap=colormap,
                        affine=current_affine,
                        scale=current_scale,
                        units=current_units,
                        contrast_limits=contrast_limits,
                        metadata={"name": full_channel_name},
                    )
                plotted_in = timer(since_last=True)
                if contrast_limits_range:
                    layer.contrast_limits_range = contrast_limits_range
            self.temporary_layers[key] = layer
        logger.trace(
            f"Plotted temporary layer for '{key}' in {timer()} (collected={collected_in}; plotted={plotted_in})."
        )

    @staticmethod
    def _closing_model(
        model: DataModel, channel_names: list[str], view_wrapper: NapariImageView, view_kind: str = "view"
    ) -> None:
        """Close model."""
        try:
            for name in channel_names:
                if view_wrapper.remove_layer(name, silent=True):
                    logger.trace(f"Removed '{name}' from {view_kind}.")
        except Exception as exc:  # noqa: BLE001
            log_exception_or_error(exc)

    @staticmethod
    def _close_model(
        model: DataModel, view_wrapper: NapariImageView, view_kind: str = "view", exclude_names: list[str] | None = None
    ) -> None:
        """Close model."""
        if not exclude_names:
            exclude_names = []
        try:
            channel_names = model.channel_names()
            layer_names = [layer.name for layer in view_wrapper.layers if isinstance(layer, Image | Shapes | Points)]
            for name in layer_names:
                if (
                    name not in exclude_names
                    and name not in channel_names
                    and view_wrapper.remove_layer(name, silent=True)
                ):
                    logger.trace(f"Removed '{name}' from {view_kind}.")
        except Exception as exc:  # noqa: BLE001
            log_exception_or_error(exc)

    @staticmethod
    def _move_layer(view: NapariImageView, layer: Layer, new_index: int = -1, select: bool = True) -> None:
        """Move a layer and select it."""
        view.layers.move(view.layers.index(layer), new_index)
        if select:
            view.layers.selection.select_only(layer)
        else:
            view.layers.selection.toggle(layer)

    def on_show_logger(self) -> None:
        """View console."""
        self.logger_dlg.show()

    def on_show_console(self) -> None:
        """View console."""
        if self._console is None:
            from qtextra.dialogs.qt_console import QtConsoleDialog

            self._console = QtConsoleDialog(self)
        self._console.push_variables(self._get_console_variables())
        self._console.show()

    def on_save_to_project(self) -> None:
        """Save data to config file."""

    def on_load_from_project(self) -> None:
        """Load previous data."""

    def _get_console_variables(self) -> dict:
        """Get variables for the console."""
        import numpy as np

        return {
            "window": self,
            "APP_CONFIG": get_app_config(),
            "CONFIG": self.CONFIG,
            "READER_CONFIG": READER_CONFIG,
            "np": np,
        }

    def _make_tools_menu(self, scalebar: bool = False, shortcut: bool = True) -> QMenu:
        """Make tools menu."""
        menu_tools = hp.make_menu(self, "Tools")
        if scalebar:
            hp.make_menu_item(
                self,
                "Show scale bar controls...",
                "Ctrl+B",
                menu=menu_tools,
                icon="ruler",
                func=self.on_show_scalebar,
            )
        if shortcut:
            hp.make_menu_item(
                self, "Show shortcuts...", "Ctrl+Y", menu=menu_tools, func=self.on_show_shortcuts, icon="shortcut"
            )
        hp.make_menu_item(self, "Show Log window...", "Ctrl+L", menu=menu_tools, func=self.on_show_logger, icon="log")
        hp.make_menu_item(
            self, "Show IPython console...", "Ctrl+T", menu=menu_tools, func=self.on_show_console, icon="ipython"
        )
        return menu_tools

    def _make_config_menu(self) -> QMenu:
        from koyo.path import open_directory_universal

        from image2image.utils._appdirs import USER_CONFIG_DIR, USER_LOG_DIR

        menu_config = hp.make_menu(self, "Config")
        hp.make_menu_item(self, "Save config", menu=menu_config, icon="save", func=self.on_save_config)
        hp.make_menu_item(
            self, "Open Config directory", menu=menu_config, func=lambda: open_directory_universal(USER_CONFIG_DIR)
        )
        hp.make_menu_item(
            self, "Open Log directory", menu=menu_config, func=lambda: open_directory_universal(USER_LOG_DIR)
        )
        return menu_config

    def _make_apps_menu(self) -> QMenu:
        from image2image.qt._apps import GROUPS, apps_in_group

        menu_apps = hp.make_menu(self, "Apps")
        for group in GROUPS:
            menu_apps.addSection(group)
            for app in apps_in_group(group):
                hp.make_menu_item(self, f"Open {app.title} App", menu=menu_apps, func=app.get_opener(), icon=app.icon)
        menu_apps.addSeparator()
        hp.make_menu_item(self, "Open Launcher App", menu=menu_apps, func=self.on_open_launcher, icon="launch")
        return menu_apps

    def _make_help_menu(self) -> QMenu:
        from image2image.qt._dialogs import open_about, open_sysinfo
        from image2image.qt._dialogs._sentry import ask_opt_in, send_feedback
        from image2image.utils.utilities import open_bug_report, open_docs, open_github, open_request

        menu_help = hp.make_menu(self, "Help")
        hp.make_menu_item(
            self,
            "Documentation (online)",
            menu=menu_help,
            icon="web",
            func=lambda: open_docs(app=self.APP_NAME),
            shortcut="F1",
        )
        hp.make_menu_item(
            self,
            "GitHub (online)",
            menu=menu_help,
            status_tip="Open project's GitHub page.",
            icon="github",
            func=open_github,
            disabled=True,
        )
        hp.make_menu_item(
            self,
            "Request Feature (online)",
            menu=menu_help,
            status_tip="Open project's GitHub feature request page.",
            icon="request",
            func=open_request,
            disabled=True,
        )
        hp.make_menu_item(
            self,
            "Report Bug (online)",
            menu=menu_help,
            status_tip="Open project's GitHub bug report page.",
            icon="bug",
            func=open_bug_report,
            disabled=True,
        )
        menu_help.addSeparator()
        hp.make_menu_item(
            self,
            "Send feedback or request...",
            menu=menu_help,
            func=partial(send_feedback, parent=self),
            icon="feedback",
        )
        hp.make_menu_item(self, "Telemetry...", menu=menu_help, func=partial(ask_opt_in, parent=self), icon="telemetry")
        hp.make_menu_item(
            self, "System info...", menu=menu_help, func=partial(open_sysinfo, parent=self), icon="settings"
        )
        hp.make_menu_item(self, "About...", menu=menu_help, func=partial(open_about, parent=self), icon="info")
        menu_help.addSeparator()
        hp.make_menu_item(
            self,
            "Check for updates...",
            "",
            icon="reload",
            menu=menu_help,
            func=self.on_check_new_version,
        )
        return menu_help

    @staticmethod
    def on_open_launcher(*args: str) -> None:
        """Open launcher application."""
        create_new_window("", *args)

    @staticmethod
    def on_open_convert(*args: str) -> None:
        """Open convert application."""
        if not STATE.allow_convert:
            hp.warn_pretty(
                None,
                "Not available on Apple Silicon - there is a bug that I can't find nor fix - sorry!",
                "App not available on this platform.",
            )
            return
        create_new_window("convert", *args)

    @staticmethod
    def on_open_volume(*args: str) -> None:
        """Open the OME-Zarr Volume Builder application."""
        create_new_window("volume", *args)

    @staticmethod
    def on_open_illumination(*args: str) -> None:
        """Open the illumination and background correction application."""
        create_new_window("illumination", *args)

    @staticmethod
    def on_open_stains(*args: str) -> None:
        """Open stain separation and reference normalization."""
        create_new_window("stains", *args)

    @staticmethod
    def on_open_fusion(*args: str) -> None:
        """Open fusion application."""
        create_new_window("fusion", *args)

    @staticmethod
    def on_open_merge(*args: str) -> None:
        """Open merge application."""
        create_new_window("merge", *args)

    @staticmethod
    def on_open_register(*args: str) -> None:
        """Open the Fiducials App."""
        create_new_window("register", *args)

    @staticmethod
    def on_open_warp(*args: str) -> None:
        """Open the Landmark Warp App."""
        create_new_window("warp", *args)

    @staticmethod
    def on_open_viewer(*args: str) -> None:
        """Open viewer application."""
        create_new_window("viewer", *args)

    @staticmethod
    def on_open_crop(*args: str) -> None:
        """Open crop application."""
        create_new_window("crop", *args)

    @staticmethod
    def on_open_elastix(*args: str) -> None:
        """Open elastix application."""
        create_new_window("elastix", *args)

    @staticmethod
    def on_open_valis(*args: str) -> None:
        """Open valis application."""
        if not STATE.allow_valis:
            logger.error("image2image-valis is not installed on this machine.")
        #     hp.warn_pretty(
        #     None,
        #     "Valis and/or pyvips is not installed on this machine. This app is not available, sorry!",
        #     "App not available on this platform.",
        # )
        # return

        create_new_window("valis", *args)

    @staticmethod
    def on_open_serial(*args: str) -> None:
        """Open the serial-section preparation and reconstruction workflow."""
        create_new_window("serial", *args)

    @staticmethod
    def on_open_validate(*args: str) -> None:
        """Open independent registration validation and deformation analysis."""
        create_new_window("validate", *args)

    @staticmethod
    def on_open_annotate(*args: str) -> None:
        """Open the Annotation and Label Editor."""
        create_new_window("annotate", *args)

    @staticmethod
    def on_open_runner(*args: str) -> None:
        """Open Elastix/Valis runner application."""
        create_new_window("runner", *args)


class Window(QMainWindow, IndicatorMixin, NewVersionMixin, ThemeMixin, BasePluginMixin):
    """Base class window for all apps."""

    APP_NAME: str = ""
    CONFIG: SingleAppConfig

    _console = None
    view: NapariImageView | None = None
    data_model: DataModel

    allow_drop: bool = True
    evt_dropped = Signal("QEvent")
    evt_initialized = Signal("QEvent")

    def __init__(self, parent: QWidget | None, title: str, delay_events: bool = False, run_check_version: bool = True):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setUnifiedTitleAndToolBarOnMac(True)
        self.setWindowTitle(title)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumSize(1200, 800)

        self._setup_ui()
        # check for updates every now and in then every 4 hours
        if run_check_version:
            hp.call_later(self, self.on_check_new_version, 5 * 1000)
            self.version_timer = hp.make_periodic_timer(self, self.on_check_new_version, 4 * 3600 * 1000)

        if not delay_events:
            self.setup_events()
        else:
            hp.call_later(self, self.setup_events, 3000)

        # synchronize themes
        THEMES.evt_theme_changed.connect(self.on_changed_theme)

        # add logger
        self.logger_dlg = QtLoggerDialog(self, USER_LOG_DIR)
        self.temporary_layers: dict[str, Layer] = {}
        self._setup_config()

    def event(self, event: QEvent) -> bool:
        """Release the logger sink once the window has actually closed.

        The logger dialog registers a global loguru sink that references this window, so without removing it every
        closed window (and its napari viewers) stays alive and keeps receiving log records.
        """
        result = super().event(event)
        if event.type() == QEvent.Type.Close and event.isAccepted() and hasattr(self, "logger_dlg"):
            self.logger_dlg.close()
        return result

    @staticmethod
    def _setup_config() -> None:
        raise NotImplementedError("Must implement method")

    def _setup_ui(self) -> None:
        """Create panel."""
        raise NotImplementedError("Must implement method")

    def setup_events(self, state: bool = True) -> None:
        """Additional setup."""
        raise NotImplementedError("Must implement method")

    def _make_icon(self) -> None:
        """Make icon."""
        from image2image.assets import ICON_ICO

        icon = hp.get_icon_from_img(ICON_ICO)
        if icon:
            self.setWindowIcon(icon)

    def _make_theme_statusbar(self) -> None:
        self.theme_btn = QtThemeButton(self)
        self.theme_btn.auto_connect()
        with hp.qt_signals_blocked(self.theme_btn):
            self.theme_btn.setDark(get_app_config().theme == "dark")
        self.theme_btn.clicked.connect(self.on_toggle_theme)  # noqa
        self.theme_btn.set_qta_size_preset("small")
        self.statusbar.addPermanentWidget(self.theme_btn)

    def _make_update_statusbar(self) -> None:
        self.update_status_btn = hp.make_btn(
            self,
            "Update available - click here to download!",
            tooltip="Show information about available updates.",
            func=self.on_show_update_info,
        )
        self.update_status_btn.setObjectName("update_btn")
        self.update_status_btn.hide()
        self.statusbar.addPermanentWidget(self.update_status_btn)

    def _make_tutorial_statusbar(self) -> None:
        self.tutorial_btn = hp.make_qta_btn(
            self, "help", tooltip="Give me a quick tutorial!", func=self.on_show_tutorial, size_preset="small"
        )
        self.statusbar.addPermanentWidget(self.tutorial_btn)

    def _make_ipython_statusbar(self) -> None:
        self.statusbar.addPermanentWidget(
            hp.make_qta_btn(
                self,
                "ipython",
                tooltip="Open IPython console",
                size_preset="small",
                func=self.on_show_console,
            )
        )

    def _make_shortcut_statusbar(self) -> None:
        self.shortcuts_btn = hp.make_qta_btn(
            self, "shortcut", tooltip="Show me shortcuts", func=self.on_show_shortcuts, size_preset="small"
        )
        self.statusbar.addPermanentWidget(self.shortcuts_btn)

    def _make_feedback_statusbar(self) -> None:
        from image2image.qt._dialogs._sentry import send_feedback

        self.feedback_btn = hp.make_qta_btn(
            self,
            "feedback",
            tooltip="Send feedback to the developers.",
            func=partial(send_feedback, parent=self),
            size_preset="small",
        )
        self.statusbar.addPermanentWidget(self.feedback_btn)

    def _make_logger_statusbar(self) -> None:
        self.logger_btn = hp.make_qta_btn(
            self,
            "log",
            tooltip="Open log window.",
            func=self.on_show_logger,
            size_preset="small",
        )
        self.statusbar.addPermanentWidget(self.logger_btn)

    def _make_scalebar_statusbar(self, front: bool = True) -> None:
        self.scalebar_btn = hp.make_qta_btn(
            self,
            "ruler",
            tooltip="Show scalebar.",
            func=self.on_activate_scalebar,
            func_menu=self.on_show_scalebar,
            size_preset="small",
        )
        if front:
            self.statusbar.insertPermanentWidget(0, self.scalebar_btn)
        else:
            self.statusbar.addPermanentWidget(self.scalebar_btn)

    def _make_export_statusbar(self, front: bool = True) -> None:
        if self.view is None:
            raise ValueError("View is not initialized.")

        self.clipboard_btn = hp.make_qta_btn(
            self,
            "screenshot",
            tooltip="Take a snapshot of the canvas and copy it into your clipboard. Right-click to show dialog with"
            " more options.",
            func=lambda _: self.view.widget.clipboard(),
            func_menu=self.on_show_save_figure,
            size_preset="small",
        )
        if front:
            self.statusbar.insertPermanentWidget(0, self.clipboard_btn)
        else:
            self.statusbar.addPermanentWidget(self.clipboard_btn)

        self.screenshot_btn = hp.make_qta_btn(
            self,
            "save",
            tooltip="Save snapshot of the canvas to file. Right-click to show dialog with more options.",
            func=lambda _: self.view.widget.on_save_figure(),
            func_menu=self.on_show_save_figure,
            size_preset="small",
        )
        if front:
            self.statusbar.insertPermanentWidget(0, self.screenshot_btn)
        else:
            self.statusbar.addPermanentWidget(self.screenshot_btn)

    def _make_statusbar(self) -> None:
        """Make statusbar."""
        self.statusbar = QStatusBar()  # noqa
        self.statusbar.setSizeGripEnabled(False)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setMaximumWidth(200)
        self.statusbar.addPermanentWidget(self.progress_bar)
        self.progress_bar.hide()

        self._make_feedback_statusbar()
        self._make_theme_statusbar()
        self._make_shortcut_statusbar()
        self._make_tutorial_statusbar()
        self._make_logger_statusbar()
        self._make_ipython_statusbar()
        self._make_update_statusbar()
        self.setStatusBar(self.statusbar)

    def on_show_shortcuts(self) -> None:
        """Show the keyboard shortcuts of the menus (apps with more shortcuts override this)."""
        from image2image.qt._dialogs._shortcuts import ShortcutsDialog

        lines = [f"<br><b>{key}</b> - {text}" for key, text in self.menu_shortcuts()]
        dlg = ShortcutsDialog(self)
        dlg.set_shortcuts("<br><b>F1</b> - Open documentation in the browser.<br>" + "".join(lines))
        dlg.show()

    def menu_shortcuts(self) -> list[tuple[str, str]]:
        """Return (key, description) for every menu action that has a keyboard shortcut."""
        items = []
        menubar = self.menuBar()
        for menu_action in menubar.actions() if menubar else []:
            menu = menu_action.menu()
            for action in menu.actions() if menu else []:
                key = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
                if key and key != "F1":
                    items.append((key, action.text().replace("&", "").rstrip(".") + "."))
        return items

    def on_activate_scalebar(self) -> None:
        """Activate scalebar."""
        if self.view is None:
            raise ValueError("View is not initialized.")
        self.view.viewer.canvas.overlays.scale_bar.visible = not self.view.viewer.canvas.overlays.scale_bar.visible

    def on_show_scalebar(self) -> None:
        """Show scale bar controls for the viewer."""
        from image2image.qt._dialogs._scalebar import QtScaleBarControls

        if self.view is None:
            raise ValueError("View is not initialized.")

        dlg = QtScaleBarControls(self.view.viewer, self.view.widget)
        dlg.show_above_widget(self.scalebar_btn)

    def on_show_save_figure(self) -> None:
        """Show scale bar controls for the viewer."""
        from qtextraplot._napari.widgets.screenshot_dialog import QtScreenshotDialog

        if self.view is None:
            raise ValueError("View is not initialized.")

        dlg = QtScreenshotDialog(self.view.widget, self)
        dlg.show_above_widget(self.screenshot_btn)

    def on_show_update_info(self) -> None:
        """Show information about available updates."""
        from koyo.release import format_version, get_latest_git
        from qtextra.dialogs.qt_changelog import QtChangelogDialog

        data = get_latest_git(package="image2image-docs")
        text = format_version(data)
        dlg = QtChangelogDialog(self, text)
        dlg.exec_()  # type: ignore

    def on_show_tutorial(self) -> None:
        """Quick tutorial."""
        hp.toast(self, "Tutorial", "Coming soon...", icon="info", position="top_left")

    def dragEnterEvent(self, event):
        """Override Qt method.

        Provide style updates on event.
        """
        if self.allow_drop:
            hp.update_property(self.centralWidget(), "drag", True)
            # child timer dies with the window, so the reset never runs on a deleted object
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda: hp.update_property(self.centralWidget(), "drag", False))
            timer.timeout.connect(timer.deleteLater)
            timer.start(2000)
            if event.mimeData().hasUrls():
                event.accept()
            else:
                event.ignore()
        else:
            hp.toast(
                self,
                "Drag & drop not allowed",
                "Drag & drop is not allowed in this app.",
                icon="error",
                position="top_right",
            )

    def dragLeaveEvent(self, event):
        """Override Qt method."""
        if self.allow_drop:
            hp.update_property(self.centralWidget(), "drag", False)

    def dropEvent(self, event):
        """Override Qt method."""
        if self.allow_drop:
            hp.update_property(self.centralWidget(), "drag", False)
            self.evt_dropped.emit(event)

    def _status_changed(self, event):
        """Update status bar."""
        if isinstance(event.value, str):
            self.statusbar.showMessage(event.value)
        elif isinstance(event.value, dict):
            d = event.value
            self.statusbar.showMessage(d["coordinates"])
        else:
            self.statusbar.showMessage("")

    def on_save_config(self) -> None:
        """Save configuration file."""
        self.CONFIG.save()

    def open_paths(self, paths: list[PathLike]) -> bool:
        """Load image files into this app; return False if the app has no shared image loader."""
        widget = getattr(self, "_image_widget", None)
        if widget is None or not hasattr(widget, "on_set_path"):
            return False
        widget.on_set_path(paths)
        return True

    def open_project(self, path: PathLike) -> bool:
        """Load a project into this app; return False if the app cannot load projects."""
        loader = getattr(getattr(self, "plugin", None), "_on_load_from_project", None)
        if loader is None:
            return False
        loader(path)
        return True

    def setMenuBar(self, menubar: QMenuBar) -> None:  # type: ignore[override]
        """Set the menu bar and add 'Open Recent' to its File menu."""
        super().setMenuBar(menubar)
        self._add_recent_menu(menubar)

    def _add_recent_menu(self, menubar: QMenuBar) -> None:
        from image2image.utils.recent import FILE_TOOLS, PROJECT_TOOLS

        if STATE.tool not in FILE_TOOLS + PROJECT_TOOLS:
            return
        menu_file = next(
            (
                action.menu()
                for action in menubar.actions()
                if action.menu() is not None and action.text().replace("&", "") == "File"
            ),
            None,
        )
        if menu_file is None:
            return
        self.recent_menu = hp.make_menu(self, "Open Recent")
        self.recent_menu.aboutToShow.connect(self._populate_recent_menu)
        separator = next((action for action in menu_file.actions() if action.isSeparator()), None)
        if separator is None:
            menu_file.addMenu(self.recent_menu)
        else:
            menu_file.insertMenu(separator, self.recent_menu)

    def _populate_recent_menu(self) -> None:
        """Fill 'Open Recent' with this app's recent items, newest first."""
        from image2image.utils.recent import clear_recent, format_age, recent_for_tool

        menu = self.recent_menu
        menu.clear()
        items = recent_for_tool(STATE.tool)
        for item in items[:15]:
            label = f"{item.name}   ({format_age(item.timestamp)})"
            if not item.exists:
                label += " - missing"
            action = hp.make_menu_item(
                self,
                label,
                menu=menu,
                func=partial(self.on_open_recent, item),
                icon="folder" if item.kind == "project" else "image",
                disabled=not item.exists,
            )
            action.setToolTip(item.path)
            action.setStatusTip(item.path)
        if not items:
            hp.make_menu_item(self, "No recent items", menu=menu, disabled=True)
        menu.addSeparator()
        hp.make_menu_item(
            self, "Clear recent items", menu=menu, func=partial(clear_recent, STATE.tool), disabled=not items
        )

    def on_open_recent(self, item: RecentItem) -> None:
        """Reopen a recent project or file in this app."""
        from image2image.utils.recent import remove_recent

        if not item.exists:
            remove_recent(item.path, item.tool)
            hp.toast(self, "Not found", f"'{item.path}' no longer exists.", icon="error", position="top_left")
            return
        opened = self.open_project(item.path) if item.kind == "project" else self.open_paths([item.path])
        if not opened:
            hp.toast(self, "Cannot open", f"This app cannot open '{item.name}'.", icon="error", position="top_left")


def create_new_window(plugin: str, *extra_args: ty.Any) -> None:
    """Create new window."""
    import os
    import sys

    from koyo.system import IS_WIN

    from image2image.utils.utilities import pad_str

    program = os.environ.get("IMAGE2IMAGE_PROGRAM", None)

    process = QProcess()
    args = sys.argv
    if not program and args:
        program = args.pop(0)
    if program in [None, "None", ""]:
        logger.warning("Failed to get program name from environment variable.")
        program = "i2i"
    process.setProgram(program)
    arguments = []
    if "--dev" in args:
        arguments.append("--dev")
    if plugin:
        arguments.append("--tool")
        # arguments.append(pad_str(plugin))
        arguments.append(plugin)
    if extra_args:
        for arg in extra_args:
            if isinstance(arg, str):
                # only the Windows command line needs quotes; setArguments passes each value through unchanged
                if arg.startswith("-") or not IS_WIN:
                    arguments.append(arg)
                else:
                    arguments.append(pad_str(arg))
    logger.trace(f"Executing {program} {' '.join(arguments)}...")
    if IS_WIN and hasattr(process, "setNativeArguments"):
        process.setNativeArguments(" ".join(arguments))
    else:
        process.setArguments(arguments)
    process.startDetached()

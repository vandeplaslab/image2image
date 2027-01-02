"""Main window."""

from __future__ import annotations

import os
import sys
import typing as ty

from loguru import logger

LOG_FMT = "[<level>{level: <8}</level>][{time:YYYY-MM-DD HH:mm:ss:SSS}][{extra[src]}] {message}"
COLOR_LOG_FMT = (
    "<green>[<level>{level: <8}</level>]</green>"
    "<cyan>[{time:YYYY-MM-DD HH:mm:ss:SSS}]</cyan>"
    "<red>[{process}]</red>"
    "<blue>[{extra[src]}]</blue>"
    " {message}"
)

AvailableTools = ty.Literal[
    "annotate",
    "launcher",
    "register",
    "registration",
    "fiducials",
    "warp",
    "viewer",
    "crop",
    "fusion",
    "convert",
    "volume",
    "illumination",
    "stains",
    "merge",
    "wsiprep",
    "elastix",
    "valis",
    "runner",
    "validate",
    "elastix3d",
    "serial",
]


# set by the launcher on the processes it starts, so it can tell when the new window is on screen
READY_FILE_ENV = "IMAGE2IMAGE_READY_FILE"


def _signal_launcher_ready() -> None:
    """Create the file the launcher waits for, then drop the variable so this app's own children do not reuse it."""
    from pathlib import Path

    ready_file = os.environ.pop(READY_FILE_ENV, None)
    if ready_file:
        try:
            Path(ready_file).touch()
        except OSError as exc:
            logger.warning(f"Could not signal the launcher: {exc}")


def setup_logger(
    level: int = 10,
    no_color: bool = False,
    modules: tuple[str, ...] = ("image2image", "image2image_io", "image2image_reg", "koyo"),
    setup: bool = True,
) -> None:
    """Setup logger."""
    from koyo.logging import set_loguru_log

    from image2image.assets import load_assets

    load_assets()

    # setup console logger
    if setup:
        set_loguru_log(
            level=level,
            no_color=no_color,
            diagnose=True,
            catch=True,
            logger=logger,
            remove=False,
            enqueue=True,
            fmt=LOG_FMT if no_color else COLOR_LOG_FMT,
        )
        logger.configure(extra={"src": "CLI"})
        [logger.enable(module) for module in modules]  # type: ignore
        logger.trace(f"Enabled logger at level={level}")


def run(
    level: int = 10,
    no_color: bool = False,
    dev: bool = False,
    tool: str | AvailableTools = "launcher",
    log: bool = True,
    **kwargs: ty.Any,
) -> None:
    """Execute command."""
    if tool in ("registration", "fiducials"):
        tool = "register"

    from image2image.config import STATE

    STATE.tool = str(tool)

    # disable some annoying warnings from napari
    import warnings

    warnings.filterwarnings("ignore", message="RuntimeWarning: overflow encountered in multiply")
    warnings.filterwarnings("ignore", message="RuntimeWarning: overflow encountered in square")
    warnings.filterwarnings("ignore", message="RuntimeWarning: overflow encountered in cast")

    from koyo.timer import MeasureTimer

    # setup file logger
    with MeasureTimer() as timer:
        from image2image_io.config import CONFIG as READER_CONFIG
        from koyo.faulthandler import install_segfault_handler, maybe_submit_segfault
        from qtextra.config import THEMES
        from qtextra.utils.context import _maybe_allow_interrupt

        import image2image.assets  # noqa: F401
        from image2image.config import get_app_config
        from image2image.qt.event_loop import get_app
        from image2image.utils._appdirs import USER_LOG_DIR

        time_import = timer(since_last=True)

        dev_modules = ["koyo", "qtextra", "qtextraplot", "image2image", "image2image_io", "image2image_reg"]
        if log:
            from koyo.logging import set_loguru_log

            log_path = USER_LOG_DIR / f"log_tool={tool}.txt"
            set_loguru_log(
                log_path,
                level=level,
                no_color=True,
                diagnose=True,
                catch=True,
                logger=logger,
                fmt=LOG_FMT,
                enqueue=True,
            )

            # setup console logger
            set_loguru_log(
                level=level,
                no_color=no_color,
                diagnose=True,
                catch=True,
                logger=logger,
                remove=False,
                enqueue=True,
                fmt=LOG_FMT if no_color else COLOR_LOG_FMT,
            )
            logger.configure(extra={"src": "Base"})
            [logger.enable(module) for module in dev_modules]
            logger.info(f"Enabled logger - logging to '{log_path}' at level={level}")

        run_check_version = not dev
        if dev:
            from koyo.hooks import install_debugger_hook

            install_debugger_hook()
            logger.debug(f"Installed debugger hook: {sys.excepthook.__name__}")

        # make app
        app = get_app()
        time_app = timer(since_last=True)

        # load config
        try:
            READER_CONFIG.load()
            # setup theme
            for theme in THEMES.themes:
                THEMES[theme].font_size = "10pt"
            THEMES.theme = get_app_config().theme
        except Exception as e:
            logger.exception(f"Failed to load config: {e}")

        # install error monitor
        if not dev:
            from image2image.qt._dialogs._sentry import install_error_monitor

            install_error_monitor()

        # install segfault handler
        segfault_filename = f"segfault_{tool}.log"
        maybe_submit_segfault(USER_LOG_DIR, segfault_filename)
        install_segfault_handler(USER_LOG_DIR, segfault_filename)
        time_setup = timer(since_last=True)

        args = sys.argv
        if args:
            for program in ["image2image", "image2image_", "i2i"]:
                if program in args or program in args[0]:
                    os.environ["IMAGE2IMAGE_PROGRAM"] = args[0]
                    logger.trace(
                        f"Updated environment variable. IMAGE2IMAGE_PROGRAM={os.environ['IMAGE2IMAGE_PROGRAM']}"
                    )
                    break
        if os.environ.get("IMAGE2IMAGE_PROGRAM") is None:
            logger.warning(f"Failed to set IMAGE2IMAGE_PROGRAM environment variable. - {args}")

        if tool == "launcher":
            from image2image.qt.launcher import Launcher

            dlg = Launcher(None)  # type: ignore[no-untyped-call]
        elif tool == "register":
            from image2image.qt.dialog_register import ImageRegistrationWindow

            dlg = ImageRegistrationWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(1800, 1200)
        elif tool == "warp":
            from image2image.qt.dialog_warp import LandmarkWarpWindow

            dlg = LandmarkWarpWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(1800, 1200)
        elif tool == "viewer":
            from image2image.qt.dialog_viewer import ImageViewerWindow

            dlg = ImageViewerWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(1200, 800)
        elif tool == "crop":
            from image2image.qt.dialog_crop import ImageCropWindow

            dlg = ImageCropWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(1200, 800)
        elif tool == "fusion":
            from image2image.qt.dialog_fusion import ImageFusionWindow

            dlg = ImageFusionWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(600, 400)
        elif tool == "convert":
            from image2image.qt.dialog_convert import ImageConvertWindow

            dlg = ImageConvertWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(600, 400)
        elif tool == "volume":
            from image2image.qt.dialog_volume import ImageVolumeWindow

            dlg = ImageVolumeWindow(None, run_check_version=run_check_version, **kwargs)
        elif tool == "illumination":
            from image2image.qt.dialog_illumination import ImageIlluminationWindow

            dlg = ImageIlluminationWindow(None, run_check_version=run_check_version, **kwargs)
        elif tool == "stains":
            from image2image.qt.dialog_stains import ImageStainsWindow

            dlg = ImageStainsWindow(None, run_check_version=run_check_version, **kwargs)
        elif tool == "merge":
            from image2image.qt.dialog_merge import ImageMergeWindow

            dlg = ImageMergeWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(600, 400)
        elif tool in ("elastix3d", "serial"):
            from image2image.qt.dialog_elastix3d import ImageElastix3dWindow

            dlg = ImageElastix3dWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                serial_mode=tool == "serial",
                **kwargs,
            )
            dlg.setMinimumSize(1200, 800)
        elif tool == "elastix":
            from image2image.qt.dialog_elastix import ImageElastixWindow

            dlg = ImageElastixWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(1200, 800)
        elif tool == "valis":
            from image2image.qt.dialog_valis import ImageValisWindow

            dlg = ImageValisWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(1200, 800)
        elif tool == "annotate":
            from image2image.qt.dialog_annotate import ImageAnnotationWindow

            dlg = ImageAnnotationWindow(None, run_check_version=run_check_version, **kwargs)
        elif tool == "validate":
            from image2image.qt.dialog_validate import ImageValidationWindow

            dlg = ImageValidationWindow(None, run_check_version=run_check_version, **kwargs)
        elif tool == "runner":
            from image2image.qt.dialog_runner import ImageRunnerWindow

            dlg = ImageRunnerWindow(  # type: ignore[assignment]
                None,
                run_check_version=run_check_version,
                **kwargs,
            )
            dlg.setMinimumSize(900, 700)
        elif tool == "napari":
            from napari import Viewer

            viewer = Viewer()
            dlg = viewer.window._qt_window
        else:
            raise ValueError("Launcher is not implemented yet.")
        time_widget = timer(since_last=True)

        if tool != "napari":
            THEMES.set_theme_stylesheet(dlg)
            THEMES.evt_theme_changed.connect(lambda: THEMES.set_theme_stylesheet(dlg))

        if dev:
            import logging

            from qtextra.dialogs.qt_dev import QDevPopup
            from qtextra.helpers import make_qta_btn

            # from qtextra.utils.dev import qdev

            logger.enable("qtextra")
            logging.getLogger("qtreload").setLevel(level)

            dev_dlg = QDevPopup(dlg, modules=dev_modules)
            dev_dlg.qdev.evt_stylesheet.connect(lambda: THEMES.set_theme_stylesheet(dlg))
            if hasattr(dlg, "statusbar"):
                dlg.dev_btn = make_qta_btn(
                    dlg,
                    "dev",
                    tooltip="Open development tools.",
                    func=dev_dlg.show,  # type: ignore[attr-defined]
                    size_preset="small",
                )
                dlg.statusbar.addPermanentWidget(dlg.dev_btn)  # type: ignore[attr-defined]
        os.environ["IMAGE2IMAGE_DEV_MODE"] = "1" if dev else "0"
        time_dev = timer(since_last=True)

        # tools that have no `image_path` argument of their own can still open files (e.g. from the recent list)
        image_path = kwargs.get("image_path")
        if image_path and tool in ("crop", "convert", "merge", "fusion") and hasattr(dlg, "open_paths"):
            dlg.open_paths(list(image_path))

        # show dialog
        dlg.show()
        _signal_launcher_ready()
        time_show = timer(since_last=True)
        with _maybe_allow_interrupt(app):
            logger.trace(
                f"Launched {tool} in {timer()}, Import={time_import}; App={time_app}; Setup={time_setup}; "
                f"Widget={time_widget}; Dev={time_dev}; Show={time_show}"
            )
            sys.exit(app.exec_())

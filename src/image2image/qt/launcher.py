"""Launcher application for image2image."""

from __future__ import annotations

import os
import tempfile
import time
import typing as ty
import uuid
from functools import partial
from pathlib import Path

import qtextra.helpers as hp
from image2image_io.config import CONFIG as READER_CONFIG
from qtextra.config import THEMES
from qtextra.dialogs.qt_logger import QtLoggerDialog
from qtextra.widgets.qt_dialog import QtDialog
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor, QMouseEvent
from qtpy.QtWidgets import QFrame, QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from image2image import __version__
from image2image.config import get_app_config
from image2image.main import READY_FILE_ENV
from image2image.qt._apps import GROUPS, AppSpec, apps_in_group, get_app
from image2image.utils._appdirs import USER_LOG_DIR
from image2image.utils.recent import RecentItem, clear_recent, format_age, launch_args, load_recent, remove_recent

CARD_COLUMNS = 3
READY_POLL_MS = 250
READY_TIMEOUT_S = 120.0


class AppCard(QFrame):
    """Compact, clickable card that opens one app."""

    def __init__(self, parent: QWidget | None, app: AppSpec, func: ty.Callable[[], None]):
        super().__init__(parent)
        self.app = app
        self.func = func
        self.setObjectName("app_card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(220)

        color = THEMES.get_hex_color("warning") if app.warning else None
        icon = hp.make_qta_label(self, app.icon, size_preset="medium", **({"color": color} if color else {}))
        title = hp.make_label(self, app.title, bold=True)
        description = hp.make_label(self, app.description, wrap=True, object_name="app_description")
        tooltip = app.description + (f"<br><br>{app.warning}" if app.warning else "")
        self.setToolTip(tooltip)

        text = hp.make_v_layout(title, description, spacing=0, margin=0, stretch_after=True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)
        layout.addWidget(icon, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(text, stretch=1)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # type: ignore[override]
        """Open the app when the card is clicked."""
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.func()
        super().mouseReleaseEvent(event)


class Launcher(QtDialog):
    """General launcher application."""

    def __init__(self, parent=None):
        self._pending: dict[Path, float] = {}
        super().__init__(parent, title=f"image2image Launcher (v{__version__})")
        self.console = None
        self.logger_dlg = QtLoggerDialog(self, USER_LOG_DIR)
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowType.WindowMinimizeButtonHint | Qt.WindowType.WindowMaximizeButtonHint
        )
        self.resize(self.sizeHint())
        self._ready_timer = QTimer(self)
        self._ready_timer.setInterval(READY_POLL_MS)
        self._ready_timer.timeout.connect(self._check_ready)
        self._apply_card_style()
        THEMES.evt_theme_changed.connect(self._apply_card_style)

    # noinspection PyAttributeOutsideInit
    def make_panel(self) -> QVBoxLayout:
        """Make panel."""
        # one grid for every group so the columns line up
        apps_layout = hp.make_grid_layout(spacing=6, margin=0, column_to_stretch=dict.fromkeys(range(CARD_COLUMNS), 1))
        row = 0
        for group in GROUPS:
            apps_layout.addWidget(hp.make_h_line_with_text(group, self, position="left", bold=True), row, 0, 1, -1)
            row += 1
            apps = apps_in_group(group)
            for index, app in enumerate(apps):
                card = AppCard(self, app, partial(self.on_open_spec, app))
                apps_layout.addWidget(card, row + index // CARD_COLUMNS, index % CARD_COLUMNS)
            row += -(-len(apps) // CARD_COLUMNS)
        apps_layout.setRowStretch(row, 1)

        self.recent_list = QListWidget(self)
        self.recent_list.setMinimumWidth(260)
        self.recent_list.setToolTip("Double-click to open")
        self.recent_list.itemActivated.connect(self._on_recent_activated)
        self.recent_empty = hp.make_label(
            self, "Projects and files you open will show up here.", wrap=True, alignment=Qt.AlignmentFlag.AlignCenter
        )
        recent_layout = hp.make_v_layout(
            hp.make_h_line_with_text("Recent", self, position="left", bold=True),
            self.recent_empty,
            self.recent_list,
            hp.make_h_layout(
                hp.make_btn(self, "Open", func=self.on_open_selected_recent),
                hp.make_btn(self, "Remove", func=self.on_remove_selected_recent),
                hp.make_btn(self, "Clear", func=self.on_clear_recent),
                spacing=2,
            ),
            spacing=4,
            stretch_id=(1, 2),
        )

        self.progress_label = hp.make_label(self, "")
        self.spinner, _ = hp.make_loading_gif(self, which="infinity", size=(24, 24), retain_size=False, hide=True)
        footer = hp.make_h_layout(
            self.spinner,
            self.progress_label,
            hp.make_qta_btn(self, "log", tooltip="Show logger...", func=self.on_show_logger, size_preset="normal"),
            hp.make_qta_btn(
                self, "ipython", tooltip="Show IPython console...", func=self.on_show_console, size_preset="normal"
            ),
            stretch_id=(1,),
            spacing=2,
        )

        content = hp.make_h_layout(spacing=12)
        content.addLayout(apps_layout, stretch=3)
        content.addLayout(recent_layout, stretch=1)

        main_layout = QVBoxLayout()
        main_layout.addLayout(content, stretch=1)
        main_layout.addWidget(hp.make_h_line())
        main_layout.addLayout(footer)
        self.refresh_recent()
        return main_layout

    def _apply_card_style(self) -> None:
        """Style the app cards with the current theme colours."""
        foreground = THEMES.get_hex_color("foreground")
        highlight = THEMES.get_hex_color("highlight")
        self.setStyleSheet(
            f"QFrame#app_card {{ border: 1px solid {foreground}; border-radius: 6px; }}"
            f"QFrame#app_card:hover {{ border: 2px solid {highlight}; }}"
            "QFrame#app_card QLabel { border: none; }"
        )

    def refresh_recent(self) -> None:
        """Reload the list of recent projects and files."""
        self.recent_list.clear()
        now = time.time()
        for item in load_recent():
            app = get_app(item.tool)
            if app is None:
                continue
            missing = "" if item.exists else " - missing"
            widget_item = QListWidgetItem(f"{item.name}\n{app.title} - {format_age(item.timestamp, now)}{missing}")
            widget_item.setToolTip(item.path)
            widget_item.setIcon(hp.make_qta_icon(app.icon))
            widget_item.setData(Qt.ItemDataRole.UserRole, item)
            if not item.exists:
                widget_item.setForeground(QColor(THEMES.get_hex_color("warning")))
            self.recent_list.addItem(widget_item)
        has_items = self.recent_list.count() > 0
        self.recent_list.setVisible(has_items)
        self.recent_empty.setVisible(not has_items)

    def _selected_recent(self) -> RecentItem | None:
        widget_item = self.recent_list.currentItem()
        return widget_item.data(Qt.ItemDataRole.UserRole) if widget_item else None

    def _on_recent_activated(self, widget_item: QListWidgetItem) -> None:
        self.on_open_recent(widget_item.data(Qt.ItemDataRole.UserRole))

    def on_open_selected_recent(self) -> None:
        """Open the selected recent item."""
        item = self._selected_recent()
        if item:
            self.on_open_recent(item)

    def on_remove_selected_recent(self) -> None:
        """Forget the selected recent item."""
        item = self._selected_recent()
        if item:
            remove_recent(item.path, item.tool)
            self.refresh_recent()

    def on_clear_recent(self) -> None:
        """Forget all recent items."""
        if self.recent_list.count() and hp.confirm(self, "Clear the list of recent projects and files?"):
            clear_recent()
            self.refresh_recent()

    def on_open_recent(self, item: RecentItem) -> None:
        """Open a recent project or file in the app it was used with."""
        app = get_app(item.tool)
        if app is None:
            return
        if not item.exists:
            hp.toast(self, "Not found", f"'{item.path}' no longer exists.", icon="warning")
            remove_recent(item.path, item.tool)
            self.refresh_recent()
            return
        self.on_open_spec(app, *launch_args(item))

    def on_open_spec(self, app: AppSpec, *args: str) -> None:
        """Open an app, optionally with extra command-line arguments."""
        if app.key == "convert" and not app.available:
            app.get_opener()()  # shows the 'not available' message
            return
        self.on_open_app(partial(app.get_opener(), *args))

    def on_open_app(self, func: ty.Callable) -> None:
        """Start an app and show the spinner until its window appears."""
        ready_file = Path(tempfile.gettempdir()) / f"image2image-ready-{uuid.uuid4().hex}"
        os.environ[READY_FILE_ENV] = str(ready_file)
        try:
            func()
        finally:
            os.environ.pop(READY_FILE_ENV, None)
        self._pending[ready_file] = time.monotonic() + READY_TIMEOUT_S
        self.spinner.show()
        self.progress_label.setText("Opening application - this can take a little while the first time...")
        self._ready_timer.start()

    def _check_ready(self) -> None:
        """Hide the spinner once every app that was started has shown its window (or timed out)."""
        now = time.monotonic()
        for ready_file, deadline in list(self._pending.items()):
            if ready_file.exists() or now > deadline:
                ready_file.unlink(missing_ok=True)
                del self._pending[ready_file]
        if not self._pending:
            self._ready_timer.stop()
            self._open_finished()

    def _open_finished(self) -> None:
        """Hide the spinner."""
        self.spinner.hide()
        self.progress_label.setText("")
        self.refresh_recent()

    def on_show_logger(self) -> None:
        """View console."""
        self.logger_dlg.show()

    def on_show_console(self) -> None:
        """View console."""
        if self.console is None:
            from qtextra.dialogs.qt_console import QtConsoleDialog

            self.console = QtConsoleDialog(self)
            self.console.push_variables(
                {"window": self, "APP_CONFIG": get_app_config(), "READER_CONFIG": READER_CONFIG}
            )
        self.console.show()

    @staticmethod
    def on_toggle_theme() -> None:
        """Toggle theme."""
        THEMES.theme = "dark" if THEMES.theme == "light" else "light"
        get_app_config().theme = THEMES.theme

    def changeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        """Refresh the recent list when the launcher becomes active again."""
        super().changeEvent(event)
        if event.type() == event.Type.ActivationChange and self.isActiveWindow() and hasattr(self, "recent_list"):
            self.refresh_recent()

    def keyPressEvent(self, evt):
        """Key press event."""
        if evt.key() == Qt.Key.Key_Escape:
            evt.ignore()
        else:
            super().keyPressEvent(evt)


if __name__ == "__main__":  # pragma: no cover
    from image2image.main import run

    run(tool="launcher", level=0, dev=True)

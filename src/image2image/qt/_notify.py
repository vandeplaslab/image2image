"""Tell the user that a long job ended while they were working in another window."""

from __future__ import annotations

import typing as ty

from loguru import logger
from qtpy.QtCore import QObject, QTimer
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import QApplication, QSystemTrayIcon, QWidget

if ty.TYPE_CHECKING:
    from qtextra.queue.task import Task

TRAY_VISIBLE_MS = 30_000
MESSAGE_MS = 10_000

_tray: QSystemTrayIcon | None = None


def notify_job_done(parent: QWidget | None, title: str, message: str, error: bool = False) -> None:
    """Bounce the dock icon (macOS) or flash the taskbar entry and show a system notification.

    Nothing happens while the window is active, since the app already shows the result there.
    """
    window = parent.window() if parent is not None else None
    if window is not None and window.isActiveWindow():
        return
    if window is not None:
        QApplication.alert(window)
    _show_system_message(title, message, error)


def _show_system_message(title: str, message: str, error: bool) -> None:
    global _tray

    app = QApplication.instance()
    if app is None or not QSystemTrayIcon.isSystemTrayAvailable() or not QSystemTrayIcon.supportsMessages():
        return
    if _tray is None:
        from image2image.assets import ICON_PNG

        _tray = QSystemTrayIcon(QIcon(ICON_PNG), app)
        _tray.setToolTip("image2image")
    icon = QSystemTrayIcon.MessageIcon.Critical if error else QSystemTrayIcon.MessageIcon.Information
    _tray.show()
    _tray.showMessage(title, message, icon, MESSAGE_MS)
    # the tray icon is only needed to send the message, so do not leave it in the menu bar or taskbar
    QTimer.singleShot(TRAY_VISIBLE_MS, _tray.hide)
    logger.trace(f"Notified user: {title} - {message}")


class QueueNotifier(QObject):
    """Notify the user once the shared task queue has nothing left to run."""

    def __init__(self, parent: QWidget) -> None:
        from qtextra.queue.popup import QUEUE

        super().__init__(parent)
        self._window = parent
        self._queue = QUEUE
        QUEUE.evt_finished.connect(self._on_finished)
        QUEUE.evt_errored.connect(self._on_errored)

    def _on_finished(self, task: Task, *_args: ty.Any) -> None:
        self._notify(task, failed=False)

    def _on_errored(self, task: Task, *_args: ty.Any) -> None:
        self._notify(task, failed=True)

    def _notify(self, task: Task, failed: bool) -> None:
        if self._queue.taskCount() != (0, 0):  # more tasks to come
            return
        name = task.task_name_repr or task.task_name
        if failed:
            notify_job_done(self._window, "Task failed", f"'{name}' failed. No more tasks are queued.", error=True)
        else:
            notify_job_done(self._window, "All tasks finished", f"'{name}' finished. No more tasks are queued.")

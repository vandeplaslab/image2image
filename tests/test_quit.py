"""Tests for application-wide quit confirmation."""

import os
import subprocess
import sys
from textwrap import dedent


def test_quit_action_confirms_before_closing_windows() -> None:
    """Quit always shows the close dialog with its opt-out hidden."""
    # A separate process lets the test create and run its own QApplication.
    code = dedent(
        """
        from types import SimpleNamespace
        from unittest.mock import patch

        from qtextra.dialogs.qt_close_window import QtConfirmCloseDialog
        from qtpy.QtCore import QTimer
        from qtpy.QtWidgets import QMainWindow

        from image2image.qt.event_loop import _MacApplication, add_quit_action

        app = _MacApplication([])
        window = QMainWindow()
        other_window = QMainWindow()
        window.CONFIG = SimpleNamespace(confirm_close=False)
        other_window.CONFIG = window.CONFIG
        menu = window.menuBar().addMenu("File")
        add_quit_action(window, menu)
        action = menu.actions()[0]
        window.show()
        other_window.show()
        visible_after_cancel = False
        responses = iter(("cancel_btn", "close_btn"))
        hidden_checkboxes = []
        exec_dialog = QtConfirmCloseDialog.exec

        def respond(dialog):
            hidden_checkboxes.append(dialog.do_not_ask.isHidden())
            QTimer.singleShot(0, getattr(dialog, next(responses)).click)
            return exec_dialog(dialog)

        def request_quit_twice():
            global visible_after_cancel
            action.trigger()
            visible_after_cancel = window.isVisible() and other_window.isVisible()
            action.trigger()

        with patch.object(QtConfirmCloseDialog, "exec", respond):
            QTimer.singleShot(0, request_quit_twice)
            QTimer.singleShot(2000, lambda: app.exit(1))
            assert app.exec() == 0
            assert hidden_checkboxes == [True, True]
            assert visible_after_cancel
            assert not window.isVisible() and not other_window.isVisible()
        """
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        timeout=15,
    )

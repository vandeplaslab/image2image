"""Tests for job-finished notifications."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import QWidget

from image2image.qt import _notify


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []
    monkeypatch.setattr(_notify.QApplication, "alert", lambda widget, *args: calls.append(("alert",)))
    monkeypatch.setattr(_notify, "_show_system_message", lambda *args: calls.append(("message", *args)))
    return calls


def test_inactive_window_is_alerted(qtbot, calls: list[tuple]) -> None:
    widget = QWidget()
    qtbot.addWidget(widget)
    _notify.notify_job_done(widget, "Done", "It worked.")
    assert calls == [("alert",), ("message", "Done", "It worked.", False)]


def test_active_window_is_left_alone(qtbot, calls: list[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
    widget = QWidget()
    qtbot.addWidget(widget)
    monkeypatch.setattr(widget, "isActiveWindow", lambda: True)
    _notify.notify_job_done(widget, "Done", "It worked.")
    assert calls == []


def test_queue_notifier_waits_for_the_last_task(qtbot, calls: list[tuple]) -> None:
    widget = QWidget()
    qtbot.addWidget(widget)
    notifier = _notify.QueueNotifier(widget)
    queue = SimpleNamespace(taskCount=lambda: (0, 1))
    notifier._queue = queue
    task = SimpleNamespace(task_name="project.wsireg", task_name_repr=None)
    notifier._on_finished(task)
    assert calls == []
    queue.taskCount = lambda: (0, 0)
    notifier._on_errored(task, "error output")
    assert calls[-1][:2] == ("message", "Task failed")
    assert calls[-1][3] is True

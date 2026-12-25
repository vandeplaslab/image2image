"""Tests for the registration runner dialog helpers."""

from __future__ import annotations

import sys
import typing as ty
from pathlib import Path
from types import SimpleNamespace

import pytest
from image2image_reg.workflows import ElastixReg
from pytestqt.qtbot import QtBot
from qtextra.queue import cli_queue, popup, queue_widget
from qtextra.queue.task import Task
from qtextra.typing import TaskState
from qtpy.QtCore import QCoreApplication, QMimeData, QPoint, QPointF, Qt, QUrl
from qtpy.QtGui import QDragEnterEvent, QDropEvent, QImage, QWheelEvent

from image2image.qt import dialog_runner
from image2image.qt._runner._card import QtRunnerProjectCard
from image2image.qt._runner.utilities import (
    discover_overlap_images,
    has_registration_images,
    load_registration_project,
    project_matches_filters,
    read_review_state,
    write_review_state,
)
from image2image.qt.dialog_runner import (
    ImageRunnerWindow,
    RunnerProject,
)


@pytest.mark.parametrize("suffix", [".elastix", ".wsireg"])
def test_load_elastix_project(tmp_path: Path, suffix: str) -> None:
    """Load both folder formats through the registration runner."""
    project = ElastixReg(project_dir=tmp_path / f"demo{suffix}")
    config_path = project.save()

    for path in (project.project_dir, config_path):
        loaded = load_registration_project(path)
        assert loaded.kind == "elastix"
        assert loaded.project_dir == project.project_dir


def test_load_missing_project_reports_reason(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A project that cannot be loaded shows the reason to the user."""
    import qtextra.helpers as hp

    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    toasts = []
    monkeypatch.setattr(hp, "long_toast", lambda *args, **_kwargs: toasts.append(args))

    window.on_add_project_paths([tmp_path / "missing.elastix"])

    assert not window.projects
    assert len(toasts) == 1
    assert "does not exist" in toasts[0][2]


def test_load_non_project_folder_reports_reason(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing folder that is not a project is reported instead of raising."""
    import qtextra.helpers as hp

    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    toasts = []
    monkeypatch.setattr(hp, "long_toast", lambda *args, **_kwargs: toasts.append(args))
    folder = tmp_path / "not_a_project"
    folder.mkdir()

    window.on_add_project_paths([folder])

    assert not window.projects
    assert len(toasts) == 1
    assert "is not a valid" in toasts[0][2]


def test_has_registration_images(tmp_path) -> None:
    """Detect image output files in the project Images directory."""
    assert not has_registration_images(tmp_path)

    image_dir = tmp_path / "Images"
    image_dir.mkdir()
    assert not has_registration_images(tmp_path)

    (image_dir / "nested").mkdir()
    assert not has_registration_images(tmp_path)

    (image_dir / "registered.ome.tiff").write_text("image")
    assert has_registration_images(tmp_path)


def test_review_state_roundtrip_and_invalid(tmp_path) -> None:
    """Load and save runner review sidecar state."""
    assert read_review_state(tmp_path) == "unknown"

    write_review_state(tmp_path, "bad")
    assert read_review_state(tmp_path) == "bad"

    (tmp_path / ".image2image-runner-review.json").write_text("{")
    assert read_review_state(tmp_path) == "unknown"

    (tmp_path / ".image2image-runner-review.json").write_text('{"review_state": "maybe"}')
    assert read_review_state(tmp_path) == "unknown"


def test_project_matches_filters() -> None:
    """Match projects by name, run state, and review state."""
    assert project_matches_filters("sample", "Finished", "good", "sam", "Finished", "Good")
    assert project_matches_filters("sample", "In progress", "unknown", "", "Running", "Unknown")
    assert project_matches_filters("sample", "Already queued", "bad", "", "Queued", "Bad")
    assert project_matches_filters("sample", "Invalid", "bad", "", "Failed", "All")
    assert not project_matches_filters("sample", "Finished", "good", "other", "All", "All")
    assert not project_matches_filters("sample", "Finished", "good", "", "Running", "All")
    assert not project_matches_filters("sample", "Finished", "good", "", "All", "Bad")


def test_discover_overlap_images(tmp_path) -> None:
    """Return sorted overlap PNG files."""
    overlap_dir = tmp_path / "Overlap"
    overlap_dir.mkdir()
    (overlap_dir / "b.png").write_text("b")
    (overlap_dir / "a.png").write_text("a")
    (overlap_dir / "c.txt").write_text("c")

    assert [path.name for path in discover_overlap_images(tmp_path)] == ["a.png", "b.png"]


def _make_runner_project(tmp_path: Path) -> RunnerProject:
    """Create a minimal runner project for card tests."""
    return RunnerProject(
        "elastix",
        tmp_path,
        ty.cast(
            ty.Any,
            SimpleNamespace(name="demo", modalities={}, output_dir=tmp_path, project_dir=tmp_path),
        ),
    )


@pytest.fixture
def runner_queue(monkeypatch: pytest.MonkeyPatch) -> cli_queue.CLIQueueHandler:
    """Use a fresh queue with normal scheduling for the runner and popup."""
    queue = cli_queue.CLIQueueHandler()
    for module in (dialog_runner, popup, queue_widget):
        monkeypatch.setattr(module, "QUEUE", queue)
    monkeypatch.setattr(cli_queue, "running_under_pytest", lambda: False)
    return queue


def test_project_card_overlap_preview_navigation(qtbot, tmp_path) -> None:
    """Display sorted overlap previews and navigate between them by chevron."""
    overlap_dir = tmp_path / "Overlap"
    overlap_dir.mkdir()
    for index, name in enumerate(("b.png", "a.png")):
        path = overlap_dir / name
        image = QImage(12, 12, QImage.Format.Format_RGB32)
        image.fill(index)
        assert image.save(str(path))

    card = QtRunnerProjectCard(_make_runner_project(tmp_path))
    qtbot.addWidget(card)

    assert card.current_overlap_path == overlap_dir / "a.png"
    assert card.prev_overlap_btn.isEnabled() is False
    assert card.next_overlap_btn.isEnabled() is True
    qtbot.mouseClick(card.next_overlap_btn, Qt.MouseButton.LeftButton)
    assert card.current_overlap_path == overlap_dir / "b.png"
    assert card.prev_overlap_btn.isEnabled() is True
    assert card.next_overlap_btn.isEnabled() is False


def test_project_card_refreshes_new_overlap_previews(qtbot, tmp_path) -> None:
    """Show overlap previews created after a card was loaded."""
    card = QtRunnerProjectCard(_make_runner_project(tmp_path))
    qtbot.addWidget(card)

    assert card.current_overlap_path is None
    assert card.overlap_unavailable_label.isHidden() is False

    overlap_dir = tmp_path / "Overlap"
    overlap_dir.mkdir()
    image = QImage(12, 12, QImage.Format.Format_RGB32)
    image.fill(0)
    preview_path = overlap_dir / "preview.png"
    assert image.save(str(preview_path))

    card.set_status("Finished")

    assert card.current_overlap_path == preview_path
    assert card.overlap_viewer.isHidden() is False


def test_project_card_overlap_preview_zooms(qtbot, tmp_path) -> None:
    """Zoom an inline overlap preview while retaining an accessible reset level."""
    overlap_dir = tmp_path / "Overlap"
    overlap_dir.mkdir()
    image = QImage(120, 90, QImage.Format.Format_RGB32)
    image.fill(0)
    assert image.save(str(overlap_dir / "preview.png"))
    card = QtRunnerProjectCard(_make_runner_project(tmp_path))
    qtbot.addWidget(card)

    assert card.zoom_label.text() == "100%"
    assert card.zoom_out_btn.isEnabled() is False
    qtbot.mouseClick(card.zoom_in_btn, Qt.MouseButton.LeftButton)
    assert card.zoom_label.text() == "110%"
    assert card.overlap_viewer.zoom_level == 1
    assert card.zoom_out_btn.isEnabled() is True

    wheel_event = QWheelEvent(
        QPointF(100, 100),
        QPointF(100, 100),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    card.overlap_viewer.wheelEvent(wheel_event)
    assert card.zoom_label.text() == "121%"
    assert card.overlap_viewer.zoom_level == 2


def test_project_card_keeps_overlap_view_during_progress(qtbot: QtBot, tmp_path: Path) -> None:
    """Keep the selected preview, zoom and pan while discovering and updating images."""
    overlap_dir = tmp_path / "Overlap"
    overlap_dir.mkdir()
    preview_path = overlap_dir / "b.png"
    image = QImage(800, 800, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.black)
    assert image.save(str(preview_path))

    card = QtRunnerProjectCard(_make_runner_project(tmp_path))
    qtbot.addWidget(card)
    card.show()
    QCoreApplication.processEvents()
    viewer = card.overlap_viewer
    viewer.reset_zoom()
    for _ in range(10):
        card.zoom_overlap_preview(1)
    scrollbar = viewer.verticalScrollBar()
    scrollbar.setValue(scrollbar.maximum())
    assert scrollbar.maximum() > scrollbar.minimum()
    center = viewer.mapToScene(viewer.viewport().rect().center())
    transform = viewer.transform()

    assert image.save(str(overlap_dir / "a.png"))
    card.set_status("In progress", "Running 1/2 commands.")
    assert card.current_overlap_path == preview_path
    assert card.overlap_index_label.text() == "2/2: b.png"
    assert viewer.zoom_level == 10
    assert viewer.transform() == transform
    assert viewer.mapToScene(viewer.viewport().rect().center()) == center

    image.fill(Qt.GlobalColor.red)
    assert image.save(str(preview_path))
    card.set_status("Finished")
    assert viewer.pixmap_item.pixmap().toImage().pixelColor(0, 0) == Qt.GlobalColor.red
    assert viewer.zoom_level == 10
    assert viewer.transform() == transform
    assert viewer.mapToScene(viewer.viewport().rect().center()) == center


def test_project_card_path_summary_keeps_final_components() -> None:
    """Keep compact project paths readable in a card summary."""
    assert QtRunnerProjectCard._summarize_path(Path("/one/two/three/four")) in [
        ".../two/three/four",
        ".../two\\three\\four",
    ]


def test_remove_project_unloads_card_without_deleting_files(qtbot, tmp_path) -> None:
    """Unload a finished card while preserving its registration directory."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    project = _make_runner_project(tmp_path)
    window.projects[tmp_path] = project
    window._add_project_card(project)
    window.cards[tmp_path].set_status("Finished")

    window.on_remove_project(tmp_path)

    assert tmp_path.exists()
    assert tmp_path not in window.projects
    assert tmp_path not in window.cards


def test_remove_queued_project_removes_pending_task(qtbot, tmp_path, monkeypatch) -> None:
    """Remove a queued task before unloading its project card."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    project = _make_runner_project(tmp_path)
    window.projects[tmp_path] = project
    window._add_project_card(project)
    window.cards[tmp_path].set_status("Queued")
    window.task_to_project["task-1"] = tmp_path

    removed: list[str] = []
    queue = SimpleNamespace(pending_queue=["task-1"], running_queue=[], remove_task=removed.append)
    monkeypatch.setattr(dialog_runner, "QUEUE", queue)

    window.on_remove_project(tmp_path)

    assert removed == ["task-1"]
    assert "task-1" not in window.task_to_project
    assert tmp_path not in window.cards


def test_running_project_cannot_be_removed(qtbot, tmp_path) -> None:
    """Keep a running project card loaded and disable its removal action."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    project = _make_runner_project(tmp_path)
    window.projects[tmp_path] = project
    window._add_project_card(project)
    card = window.cards[tmp_path]
    card.set_status("Running")

    assert card.remove_btn.isEnabled() is False
    window.on_remove_project(tmp_path)

    assert tmp_path in window.projects
    assert tmp_path in window.cards


def test_queue_controls_below_progress_report(qtbot: QtBot) -> None:
    """Keep the queue actions together below the only progress report."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)

    layout = window.centralWidget().layout()
    progress_index = layout.indexOf(window.progress_report)
    controls = layout.itemAt(progress_index + 1).layout()
    for button in (
        window.queue_all_btn,
        window.queue_bad_btn,
        window.start_queue_btn,
        window.queue_btn,
        window.clear_btn,
    ):
        assert controls.indexOf(button) >= 0
        assert not button.icon().isNull()
        assert button.toolTip()
    assert not hasattr(window, "status_counts_label")


def test_registration_options_reach_elastix_tasks_only(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass the Elastix registration options to Elastix tasks, but not to Valis tasks."""
    from image2image.qt import dialog_elastix, dialog_valis

    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    # restore the user config after the test
    monkeypatch.setattr(window.CONFIG, "initialize_with_mask", window.CONFIG.initialize_with_mask)
    monkeypatch.setattr(window.CONFIG, "minimum_pyramid_size", window.CONFIG.minimum_pyramid_size)
    for name in ("auto_initialize", "auto_mask", "linear_pixel_size", "nonlinear_pixel_size"):
        monkeypatch.setattr(window.CONFIG, name, getattr(window.CONFIG, name))

    calls: dict[str, dict[str, ty.Any]] = {}
    monkeypatch.setattr(dialog_elastix, "make_registration_task", lambda **kws: calls.setdefault("elastix", kws))
    monkeypatch.setattr(dialog_valis, "make_registration_task", lambda **kws: calls.setdefault("valis", kws))

    window.initialize_with_mask_check.setChecked(True)
    window.minimum_pyramid_spin.setValue(16)
    assert window.CONFIG.initialize_with_mask is True
    assert window.CONFIG.minimum_pyramid_size == 16
    window.auto_initialize_check.setChecked(True)
    window.auto_mask_check.setChecked(True)
    window.linear_pixel_size_spin.setValue(2.0)
    window.nonlinear_pixel_size_spin.setValue(8.0)
    assert window.CONFIG.auto_initialize is True
    assert window.CONFIG.auto_mask is True
    assert window.CONFIG.linear_pixel_size == 2.0
    assert window.CONFIG.nonlinear_pixel_size == 8.0

    project = _make_runner_project(tmp_path)
    window._make_registration_task(project)
    window._make_registration_task(RunnerProject("valis", project.project_dir, project.project))
    assert calls["elastix"]["initialize_with_mask"] is True
    assert calls["elastix"]["minimum_pyramid_size"] == 16
    assert "initialize_with_mask" not in calls["valis"]
    assert "minimum_pyramid_size" not in calls["valis"]
    assert calls["elastix"]["auto_initialize"] is True
    assert calls["elastix"]["auto_mask"] is True
    assert calls["elastix"]["linear_pixel_size"] == 2.0
    assert calls["elastix"]["nonlinear_pixel_size"] == 8.0
    for name in ("auto_initialize", "auto_mask", "linear_pixel_size", "nonlinear_pixel_size"):
        assert name not in calls["valis"]

    window.minimum_pyramid_spin.setValue(0)
    window.linear_pixel_size_spin.setValue(0)
    assert window.minimum_pyramid_spin.text() == "Default"
    assert window.linear_pixel_size_spin.text() == "Off"
    assert window.CONFIG.minimum_pyramid_size == 0
    assert window.CONFIG.linear_pixel_size == 0


def test_progress_report_shows_project_state_counts(qtbot: QtBot, tmp_path: Path) -> None:
    """Show aggregate project states in the runner progress report."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)

    assert "0 loaded | 0 valid | 0 queued | 0 running" in window.progress_report.text()

    statuses = ["Queued", "Already queued", "Running", "In progress", "Finished", "Failed", "Invalid"]
    for index, status in enumerate(statuses):
        project_dir = tmp_path / f"project-{index}"
        project = _make_runner_project(project_dir)
        window.projects[project_dir] = project
        window._add_project_card(project)
        window.cards[project_dir].set_status(status)

    window._refresh_progress_report()

    assert "7 loaded | 0 valid | 2 queued | 2 running | 1 finished | 2 failed/invalid" in window.progress_report.text()


def test_drop_project_on_overlap_preview(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A project file dropped on an existing card's image preview reaches the runner."""
    project_dir = tmp_path / "existing"
    overlap_dir = project_dir / "Overlap"
    overlap_dir.mkdir(parents=True)
    image = QImage(12, 12, QImage.Format.Format_RGB32)
    image.fill(0)
    assert image.save(str(overlap_dir / "overlap.png"))

    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    window._add_project_card(_make_runner_project(project_dir))
    window.show()
    viewport = window.cards[project_dir].overlap_viewer.viewport()
    point = viewport.mapTo(window, viewport.rect().center())
    assert window.childAt(point) is viewport

    dropped_path = tmp_path / "new" / "valis.config.json"
    monkeypatch.setattr(dialog_runner, "load_registration_project", lambda path: _make_runner_project(path.parent))
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(dropped_path))])
    actions = Qt.DropAction.CopyAction
    buttons = Qt.MouseButton.LeftButton
    modifiers = Qt.KeyboardModifier.NoModifier
    enter = QDragEnterEvent(point, actions, mime, buttons, modifiers)
    drop = QDropEvent(QPointF(point), actions, mime, buttons, modifiers)

    QCoreApplication.sendEvent(window.windowHandle(), enter)
    QCoreApplication.sendEvent(window.windowHandle(), drop)

    assert dropped_path.parent in window.projects


@pytest.mark.parametrize("keep_running", [False, True])
def test_clear_queue_popup_updates_project_cards(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_queue: cli_queue.CLIQueueHandler,
    keep_running: bool,
) -> None:
    """Clear pending jobs without starting them and keep completed results and running jobs."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    window.n_parallel.setValue(1)
    monkeypatch.setattr(dialog_runner.hp, "confirm", lambda *_args: True)

    def queue_project(name: str) -> Task:
        path = tmp_path / name
        project = window.projects[path] = _make_runner_project(path)
        window._add_project_card(project)
        task = Task(name, [[sys.executable, "-c", "pass"]], metadata={"project_dir": path})
        runner_queue.add_task(task)
        return task

    completed = queue_project("completed")
    runner_queue.task_started(completed)
    completed.state = TaskState.FINISHED
    runner_queue.task_finished(completed)
    if keep_running:
        running = queue_project("running")
        running.state = TaskState.RUNNING
        runner_queue.task_started(running)
    queue_project("waiting-1")
    queue_project("waiting-2")

    qtbot.mouseClick(window.queue_popup.clear_btn, Qt.MouseButton.LeftButton)

    assert "0 queued" in window.progress_report.text()
    assert not runner_queue.pending_queue
    assert not runner_queue.finished_queue
    assert list(runner_queue.active_tasks) == (["running"] if keep_running else [])
    assert [task.task_id for task in window.queue_popup.queue_list.task_iter()] == (["running"] if keep_running else [])
    for name in ("waiting-1", "waiting-2"):
        assert window.cards[tmp_path / name].status == "Ready"
        assert window.cards[tmp_path / name].queue_btn.isEnabled()
    assert window.cards[tmp_path / "completed"].status == "Finished"
    if keep_running:
        assert window.cards[tmp_path / "running"].status == "Running"
        running.state = TaskState.FINISHED
        runner_queue.task_finished(running)


def test_adding_projects_to_active_queue(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner_queue: cli_queue.CLIQueueHandler
) -> None:
    """Keep idle jobs pending and fill available slots in order after the queue starts."""
    queue = runner_queue
    monkeypatch.setattr(dialog_runner.ih, "warn_if_uint8", lambda _parent: None)

    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    monkeypatch.setattr(window, "_validate_project", lambda _project: True)
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    for path in (first, second, third):
        project = window.projects[path] = _make_runner_project(path)
        window._add_project_card(project)

    def make_task(project: RunnerProject) -> Task:
        path = project.project_dir
        wait_for_release = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "while not Path(sys.argv[1]).exists():\n"
            "    time.sleep(0.01)\n"
        )
        return Task(path.name, [[sys.executable, "-c", wait_for_release, str(path)]], metadata={"project_dir": path})

    monkeypatch.setattr(window, "_make_registration_task", make_task)
    try:
        window.n_parallel.setValue(1)
        assert window.queue_popup.n_tasks.value() == 1
        window._queue_projects([first])
        window.rename_check.toggle()
        window.queue_popup.n_tasks.setValue(window.n_parallel.maximum())
        assert window.n_parallel.value() == window.n_parallel.maximum()
        assert queue.n_parallel == window.n_parallel.value() == window.CONFIG.n_parallel
        window.queue_popup.n_tasks.setValue(2)
        assert queue.n_parallel == window.n_parallel.value() == window.CONFIG.n_parallel == 2
        assert queue.pending_queue == ["first"]
        assert not queue.is_running()

        window.on_start_queue()
        qtbot.waitUntil(lambda: queue.running_queue == ["first"])

        window._queue_projects([first, second])
        window._queue_projects([third])
        qtbot.waitUntil(lambda: queue.running_queue == ["first", "second"])
        assert queue.pending_queue == ["third"]
        assert window.cards[first].status == "Running"

        first.touch()
        qtbot.waitUntil(lambda: queue.running_queue == ["second", "third"])
        assert window.cards[first].status == "Finished"
    finally:
        for path in (first, second, third):
            path.touch()
        qtbot.waitUntil(lambda: not queue.active_tasks)


def test_parallel_jobs_saved_immediately(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing the number of parallel jobs saves the runner config straight away."""
    window = ImageRunnerWindow(None, run_check_version=False)
    qtbot.addWidget(window)
    config = window.CONFIG
    saved: list[int] = []
    monkeypatch.setattr(type(config), "save", lambda self: saved.append(self.n_parallel))
    monkeypatch.setattr(config, "n_parallel", config.n_parallel)  # restore singleton on teardown
    monkeypatch.setattr(dialog_runner.QUEUE, "n_parallel", dialog_runner.QUEUE.n_parallel)

    new_value = 3 if window.n_parallel.value() != 3 else 2
    window.queue_popup.n_tasks.setValue(new_value)
    assert config.n_parallel == new_value
    assert window.n_parallel.value() == new_value
    assert saved[0] == new_value

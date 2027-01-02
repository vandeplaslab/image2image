"""Elastix app"""

import pytest

from image2image.qt._wsi._network import NetworkViewer
from image2image.qt.dialog_elastix import ImageElastixWindow


def test_network_viewer(qtbot) -> None:
    """Test ImageElastixWindow."""
    window = ImageElastixWindow(None)
    qtbot.addWidget(window)
    assert isinstance(window, ImageElastixWindow), "Window is not an instance of ImageElastixWindow."

    widget = NetworkViewer(window)
    qtbot.addWidget(widget)
    assert isinstance(widget, NetworkViewer), "Window is not an instance of NetworkViewer."
    widget.on_plot()


def test_parallel_tasks_persist(qtbot, monkeypatch) -> None:
    """Changing the number of parallel tasks in the queue popup is stored in the config."""
    from qtextra.queue.popup import QUEUE

    window = ImageElastixWindow(None)
    qtbot.addWidget(window)
    config = window.plugin.CONFIG
    saved: list[int] = []
    monkeypatch.setattr(type(config), "save", lambda self: saved.append(self.n_parallel))
    monkeypatch.setattr(config, "n_parallel", config.n_parallel)  # restore singleton on teardown
    monkeypatch.setattr(QUEUE, "n_parallel", QUEUE.n_parallel)

    slider = window.plugin.queue_popup.n_tasks
    new_value = 3 if slider.value() != 3 else 2
    slider.setValue(new_value)
    assert config.n_parallel == new_value
    assert QUEUE.n_parallel == new_value
    assert saved == [new_value]


def test_registration_quality_is_shown(qtbot, tmp_path, monkeypatch) -> None:
    """The measured quality of the registrations of a finished task is shown in a toast."""
    from types import SimpleNamespace

    import qtextra.helpers as hp
    from image2image_reg.workflows.elastix import ElastixReg
    from koyo.json import write_json_data

    quality = {
        "status": "warn",
        "reasons": ["tissue overlap 0.70 below 0.8"],
        "tissue_iou_start": 0.2,
        "tissue_iou": 0.7,
        "nmi_start": 1.1,
        "nmi": 1.2,
        "scale": 1.0,
        "anisotropy": 1.0,
        "folded_fraction": 0.0,
        "jacobian_std": 0.0,
    }
    edge = {"modalities": {"source": "a", "target": "b"}, "registered": True, "quality": quality}
    write_json_data(tmp_path / ElastixReg.REGISTERED_CONFIG_NAME, {"registration_graph_edges": [edge]})
    window = ImageElastixWindow(None)
    qtbot.addWidget(window)
    toasts = []
    monkeypatch.setattr(hp, "toast", lambda *args, **kwargs: toasts.append((args, kwargs)))

    window.plugin.show_registration_quality(SimpleNamespace(metadata={"project_dir": tmp_path}))
    assert len(toasts) == 1
    (_, _, message), kwargs = toasts[0]
    assert "a » b" in message
    assert "tissue overlap 0.70 below 0.8" in message
    assert kwargs["icon"] == "warning"

    # a project that was not registered shows nothing
    window.plugin.show_registration_quality(SimpleNamespace(metadata={"project_dir": tmp_path / "other"}))
    assert len(toasts) == 1


def _write_quality_project(path, measured: bool = True) -> None:
    """Write the registered config of a project with one measured and one older registration."""
    from image2image_reg.workflows.elastix import ElastixReg
    from koyo.json import write_json_data

    quality = {
        "status": "warn",
        "reasons": ["tissue overlap 0.70 below 0.8"],
        "tissue_iou_start": 0.2,
        "tissue_iou": 0.7,
        "nmi_start": 1.1,
        "nmi": 1.2,
        "nmi_peak": 0.5,
        "scale": 1.0,
        "anisotropy": 1.0,
        "folded_fraction": 0.0,
        "jacobian_std": 0.0,
    }
    edges = [
        {"modalities": {"source": "a", "target": "b"}, "registered": True, "quality": quality if measured else None},
        {"modalities": {"source": "c", "target": "b"}, "registered": True, "quality": None},
    ]
    write_json_data(path / ElastixReg.REGISTERED_CONFIG_NAME, {"registration_graph_edges": edges})


def test_quality_dialog_shows_measures(qtbot, tmp_path) -> None:
    """Each registration gets a header with its status, then one row per measure; older ones are not measured."""
    from image2image.qt._wsi._quality import QualityDialog

    _write_quality_project(tmp_path)
    dialog = QualityDialog(None, tmp_path)
    qtbot.addWidget(dialog)
    table, config = dialog.table, dialog.TABLE_CONFIG

    # header + 7 measures, then header + placeholder
    assert table.rowCount() == 10
    assert table.item(0, 0).text() == "a » b: warn (tissue overlap 0.70 below 0.8)"
    assert table.item(1, config.metric).text() == "Tissue overlap"
    assert table.item(1, config.before).text() == "0.20"
    assert table.item(1, config.after).text() == "0.70"
    assert table.item(1, config.change).text() == "+0.50 (better)"
    assert table.item(1, config.verdict).text() == "warn"
    assert table.item(1, config.interpretation).text()
    # measures only taken after the registration have no before or change
    assert table.item(4, config.metric).text() == "Scale"
    assert table.item(4, config.before).text() == ""
    assert table.item(4, config.change).text() == ""
    assert table.item(4, config.verdict).text() == "pass"
    assert table.item(8, 0).text() == "c » b: not measured"
    assert "click Measure" in table.item(9, config.interpretation).text()
    assert "<b>1</b> registration(s)" in dialog.info_label.text()
    assert dialog.measure_btn.isEnabled()

    with qtbot.waitSignal(dialog.evt_measure):
        dialog.measure_btn.click()
    dialog.set_measuring(True)
    assert not dialog.measure_btn.isEnabled()


def test_quality_dialog_of_project_that_was_not_registered(qtbot, tmp_path) -> None:
    """A project without a registration shows nothing to measure."""
    from image2image.qt._wsi._quality import QualityDialog

    dialog = QualityDialog(None, tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.table.rowCount() == 0
    assert not dialog.measure_btn.isEnabled()
    assert "not been registered" in dialog.info_label.text()


def test_make_quality_task(tmp_path) -> None:
    """The quality task runs `i2reg elastix quality` on the project."""
    from image2image.qt.dialog_elastix import make_quality_task

    task = make_quality_task(tmp_path, cli_command_func=lambda: "i2reg")
    assert task.commands == [["i2reg", "--no_color", "--debug", "elastix", "quality", "--project_dir", str(tmp_path)]]
    assert task.metadata == {"project_dir": tmp_path, "quality": True}


def test_measure_quality_from_window(qtbot, tmp_path, monkeypatch) -> None:
    """Measure queues the quality task, and its end refreshes the dialog without opening the viewer."""
    from types import SimpleNamespace

    import qtextra.helpers as hp
    from qtextra.queue.popup import QUEUE

    plugin = ImageElastixWindow(None)
    qtbot.addWidget(plugin)
    plugin = plugin.plugin
    toasts = []
    monkeypatch.setattr(hp, "toast", lambda *args, **kwargs: toasts.append((args, kwargs)))
    queued = []
    monkeypatch.setattr(QUEUE, "add_task", lambda task, **kwargs: queued.append(task))
    monkeypatch.setattr(QUEUE, "is_queued", lambda task_id: False)
    monkeypatch.setattr(QUEUE, "is_finished", lambda task_id: False)
    monkeypatch.setattr(plugin, "on_open_viewer", lambda *args: pytest.fail("the viewer must not open"))
    monkeypatch.setattr(plugin, "_registration_model", SimpleNamespace(project_dir=tmp_path))

    # a project that was not registered has nothing to show
    plugin.on_open_quality_dialog()
    assert plugin._quality_dlg is None
    assert toasts[-1][1]["icon"] == "warning"

    _write_quality_project(tmp_path, measured=False)
    plugin.on_open_quality_dialog()
    dialog = plugin._quality_dlg
    assert dialog is not None
    assert dialog.table.item(0, 0).text() == "a » b: not measured"

    dialog.measure_btn.click()
    (task,) = queued
    assert "quality" in task.commands[0]
    assert not dialog.measure_btn.isEnabled()

    # the task failed
    plugin.on_registration_finished(task, "error")
    assert toasts[-1][1]["icon"] == "error"
    assert dialog.measure_btn.isEnabled()

    # the task finished and measured the quality
    _write_quality_project(tmp_path, measured=True)
    plugin.on_registration_finished(task)
    assert dialog.table.item(0, 0).text().startswith("a » b: warn")
    assert "Registration quality" in toasts[-1][0]

    # the task was cancelled
    dialog.measure_btn.click()
    assert not dialog.measure_btn.isEnabled()
    QUEUE.evt_cancelled.emit(queued[-1])
    assert dialog.measure_btn.isEnabled()

    dialog.close()
    assert plugin._quality_dlg is None

"""Elastix app"""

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

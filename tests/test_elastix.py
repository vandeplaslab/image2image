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

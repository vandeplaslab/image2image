"""Crop app cancel handling."""

import pytest

from image2image.qt.dialog_crop import ImageCropWindow


class FakeWorker:
    """Record quit requests."""

    def __init__(self) -> None:
        self.quit_called = False

    def quit(self) -> None:
        """Record quit."""
        self.quit_called = True


@pytest.mark.parametrize(
    ("which", "attr"),
    [
        ("preview_crop", "worker_preview_crop"),
        ("crop", "worker_crop"),
        ("preview_mask", "worker_preview_mask"),
        ("mask", "worker_mask"),
    ],
)
def test_crop_cancel_stops_matching_worker(which: str, attr: str) -> None:
    """Test that each cancel button stops only its own task."""
    window = ImageCropWindow.__new__(ImageCropWindow)
    workers = {
        name: FakeWorker() for name in ("worker_preview_crop", "worker_crop", "worker_preview_mask", "worker_mask")
    }
    for name, worker in workers.items():
        setattr(window, name, worker)
    window.on_cancel(which)
    assert {name for name, worker in workers.items() if worker.quit_called} == {attr}

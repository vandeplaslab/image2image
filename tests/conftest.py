"""Shared pytest fixtures."""

import pytest


@pytest.fixture
def skip_hidden_canvas_gpu_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep napari scene updates while avoiding GPU cleanup for hidden workflow views."""
    from napari._vispy.canvas import VispyCanvas

    cleanup = VispyCanvas._clean_and_update_scenegraph

    def update_scenegraph(canvas: VispyCanvas) -> None:
        if canvas.native.window().isVisible():
            cleanup(canvas)
        else:
            # Napari forces a full garbage collection and GPU flush on layer removal,
            # including when an empty layer list is cleared.
            canvas._update_scenegraph()

    monkeypatch.setattr(VispyCanvas, "_clean_and_update_scenegraph", update_scenegraph)

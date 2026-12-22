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


@pytest.fixture(autouse=True)
def isolated_recent_items(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests from reading or writing the user's real list of recent projects and files."""
    path = tmp_path_factory.mktemp("recent") / "recent.json"
    monkeypatch.setattr("image2image.utils.recent.get_recent_path", lambda: path)


@pytest.fixture(autouse=True)
def isolated_recovery_files(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests from writing autosave files into the user's config folder."""
    path = tmp_path_factory.mktemp("recovery")
    monkeypatch.setattr("image2image.qt._register._recovery.get_recovery_dir", lambda: path)

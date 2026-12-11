"""Tests for the Elastix app and its modality cards."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from image2image_reg.models import Preprocessing
from image2image_reg.workflows.elastix import ElastixReg
from qtpy.QtWidgets import QWidget

from image2image.qt._wsi._list import PALETTE_SIZE, QtModalityList, get_next_color
from image2image.qt.dialog_elastix import ImageElastixPlugin


def _write_image(path: Path) -> Path:
    """Write a small image to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.zeros((8, 8), dtype=np.uint8))
    return path


def _make_project(tmp_path: Path, names: list[str]) -> ElastixReg:
    """Create a project with one modality per name."""
    project = ElastixReg(name="test", output_dir=tmp_path, init=False)
    for name in names:
        path = _write_image(tmp_path / f"{name}.tiff")
        project.add_modality(name=name, path=path, preprocessing=Preprocessing.fluorescence(), on_error="ignore")
    return project


class _ListParent(QWidget):
    """Minimal stand-in for the app that owns the modality list."""

    def __init__(self, project: ElastixReg):
        super().__init__()
        self.view = SimpleNamespace(layers={})
        self.registration_model = project


@pytest.fixture
def modality_list(qtbot, tmp_path) -> QtModalityList:
    """Modality list with three cards."""
    parent = _ListParent(_make_project(tmp_path, ["b_image", "a_image", "c_image"]))
    qtbot.addWidget(parent)
    widget = QtModalityList(parent)
    widget.populate()
    return widget


def _displayed_names(modality_list: QtModalityList) -> list[str]:
    """Names of cards in the order in which they are displayed."""
    layout = modality_list._layout
    return [layout.itemAt(i).widget().modality.name for i in range(layout.count() - 1)]


def test_filter_is_case_insensitive(modality_list) -> None:
    """Filter text matches modality names regardless of case."""
    modality_list.on_filter_by_dataset_name("A_IMAGE")
    assert [w.modality.name for w in modality_list.widget_iter() if not w.isHidden()] == ["a_image"]


@pytest.mark.parametrize(
    ("reverse", "expected"), [(True, ["a_image", "b_image", "c_image"]), (False, ["c_image", "b_image", "a_image"])]
)
def test_sort_keeps_iteration_in_display_order(modality_list, reverse, expected) -> None:
    """After sorting, iterating over cards (e.g. when recoloring) follows the displayed order."""
    modality_list.on_sort_modalities("name", reverse=reverse)
    assert _displayed_names(modality_list) == expected
    assert [w.modality.name for w in modality_list.widget_iter()] == expected


def test_cards_get_distinct_colors_and_palette_wraps(modality_list) -> None:
    """Each new card gets an unused color and the palette never runs out."""
    assert len(set(modality_list.used_colors)) == 3
    assert get_next_color(PALETTE_SIZE + 1) == get_next_color(1)


def test_populate_replaces_stale_card(modality_list) -> None:
    """A card holding an outdated modality instance is recreated instead of left behind."""
    project = modality_list.registration_model
    project.modalities["a_image"] = deepcopy(project.modalities["a_image"])
    modality_list.populate()
    assert len(modality_list.widgets) == 3
    assert len(_displayed_names(modality_list)) == 3
    assert (
        modality_list.get_widget_for_modality(project.modalities["a_image"]).modality is project.modalities["a_image"]
    )


def test_magic_targets_exclude_source_by_name(modality_list) -> None:
    """Magic targets exclude the source modality."""
    source = modality_list.registration_model.modalities["a_image"]
    assert sorted(m.name for m in modality_list.get_magic_targets(source)) == ["b_image", "c_image"]


def test_task_uses_clip_and_native_resolution(tmp_path) -> None:
    """Export options from the UI end up in the write command and the task id."""
    project = ElastixReg(name="test", output_dir=tmp_path, init=False)

    def _make(clip: str):
        return ImageElastixPlugin.make_registration_task(
            project, write_transformed=True, write_native=True, clip=clip, cli_command_func=lambda: "i2reg"
        )

    task = _make("ignore")
    write_command = task.commands[-1]
    assert "--native_resolution" in write_command
    assert write_command[write_command.index("--clip") + 1].strip("\"'") == "ignore"
    assert task.task_id != _make("clip").task_id


# Tests below need the full Elastix plugin (and therefore an OpenGL context).


class _Reader:
    """Minimal image reader."""

    def __init__(self, path: Path, name: str):
        self.path = path
        self.key = name
        self.clean_name = name
        self.is_rgb = False
        self.resolution = 1.0
        self.channel_names = ["c0"]
        self.reader_kws = {}
        self._image = np.random.default_rng(0).integers(0, 255, (16, 16), dtype=np.uint8)

    def get_thumbnail(self) -> tuple[np.ndarray, tuple[float, float]]:
        return self._image, (1.0, 1.0)

    def get_channel_axis_and_n_channels(self) -> tuple[None, int]:
        return None, 1

    def get_channel(self, _index: int, _pyramid: int) -> np.ndarray:
        return self._image


class _Wrapper:
    """Minimal reader wrapper."""

    def __init__(self, readers: list[_Reader]):
        self.readers = readers

    def reader_iter(self):
        yield from self.readers

    def get_reader_for_path(self, path: Path) -> _Reader:
        return next(reader for reader in self.readers if reader.path == Path(path))


@pytest.fixture
def plugin(qtbot) -> ImageElastixPlugin:
    """Elastix plugin."""
    widget = ImageElastixPlugin(None)
    qtbot.addWidget(widget)
    return widget


def _load(plugin, monkeypatch, tmp_path, names: list[str], clean_names: list[str] | None = None) -> _Wrapper:
    """Pretend that images were loaded and populate the modality list."""
    clean_names = clean_names or names
    readers = [_Reader(_write_image(tmp_path / name / "image.tiff"), clean) for name, clean in zip(names, clean_names, strict=False)]
    wrapper = _Wrapper(readers)
    monkeypatch.setattr(type(plugin.data_model), "get_wrapper", lambda *_args, **_kwargs: wrapper)
    monkeypatch.setattr(
        "image2image.qt.dialog_elastix.guess_preprocessing", lambda _reader: Preprocessing.fluorescence()
    )
    plugin.on_populate_list()
    return wrapper


def test_duplicate_image_names_get_unique_cards(plugin, monkeypatch, tmp_path) -> None:
    """Images with the same name from different directories all get a card."""
    _load(plugin, monkeypatch, tmp_path, ["one", "two", "three"], ["image", "image", "other"])
    assert sorted(plugin.registration_model.modalities) == ["image", "image-1", "other"]
    assert len(plugin.modality_list.widgets) == 3


def test_spatial_preview_adds_layer_with_current_hash(plugin, monkeypatch, tmp_path) -> None:
    """Spatial preview works without an existing layer and records the previewed settings."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    modality = plugin.registration_model.modalities["image"]
    plugin.view.remove_layer("image")

    plugin.on_preview_transform(modality, modality.preprocessing)
    layer = plugin.view.get_layer("image")
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, modality.preprocessing)

    rotated = modality.preprocessing.model_copy(update={"rotate_counter_clockwise": 90})
    plugin.on_preview_transform(modality, rotated)
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, rotated)


def test_hiding_does_not_process_image(plugin, monkeypatch, tmp_path) -> None:
    """Hiding a modality never reads or preprocesses the image."""
    wrapper = _load(plugin, monkeypatch, tmp_path, ["image"])
    modality = plugin.registration_model.modalities["image"]

    def _fail(_path):
        raise AssertionError("Image should not be read when hiding")

    monkeypatch.setattr(wrapper, "get_reader_for_path", _fail)
    plugin.on_show_modality(modality, state=False)
    assert not plugin.modality_list.get_widget_for_modality(modality).visible_btn.state


def test_resolution_change_redraws_modality(plugin, monkeypatch, tmp_path) -> None:
    """Changing the pixel size on a card redraws that modality."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    modality = plugin.registration_model.modalities["image"]
    calls = []
    monkeypatch.setattr(
        plugin, "on_show_modality", lambda m, state=True, overwrite=False: calls.append((m.name, state))
    )
    modality.pixel_size = 2.0
    plugin.on_update_resolution_from_list(modality)
    assert calls == [("image", True)]


def test_hide_others_restores_visibility(plugin, monkeypatch, tmp_path) -> None:
    """Closing the preview restores the visibility the user had chosen."""
    _load(plugin, monkeypatch, tmp_path, ["a", "b", "c"])
    widgets = {m.name: w for m, w in plugin.modality_list.model_widget_iter()}
    widgets["b"].visible_btn.set_state(False, trigger=False)
    plugin.hide_others_check.setChecked(True)

    widgets["a"]._preprocessing_dlg = object()
    plugin.on_hide_not_previewed_modalities()
    assert {name: w.visible_btn.state for name, w in widgets.items()} == {"a": True, "b": False, "c": False}

    widgets["a"]._preprocessing_dlg = None
    plugin.on_preview_close(widgets["a"].modality)
    assert {name: w.visible_btn.state for name, w in widgets.items()} == {"a": True, "b": False, "c": True}


def test_loading_project_closes_images_before_swapping_model(plugin, monkeypatch, tmp_path) -> None:
    """Open images are closed against the old model, so the loaded project is left untouched."""
    old_model = plugin.registration_model
    project = ElastixReg(name="loaded", output_dir=tmp_path, init=False)
    seen = []
    monkeypatch.setattr(
        plugin._image_widget, "on_close_dataset", lambda *_a, **_k: seen.append(plugin._registration_model)
    )
    monkeypatch.setattr(ElastixReg, "from_path", classmethod(lambda _cls, *_a, **_k: project))
    plugin._on_load_from_project(tmp_path)
    assert seen == [old_model]
    assert plugin.registration_model is project


def test_copy_command_without_valid_project(plugin, monkeypatch) -> None:
    """Copying the command does nothing when the project could not be validated."""
    monkeypatch.setattr(plugin, "_queue_registration_model", lambda **_kwargs: False)
    plugin.on_copy_to_clipboard("all")


@pytest.mark.parametrize(("option", "applied"), [("Unknown option", False), ("Channel(id): 0", True)])
def test_apply_action_rejects_unknown_options(plugin, monkeypatch, tmp_path, option, applied) -> None:
    """Unknown apply options are ignored, known ones are applied."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    calls = []
    monkeypatch.setattr(plugin.modality_list, "update_preprocessing_info", lambda: calls.append(True))
    monkeypatch.setattr(plugin, "on_show_modalities", lambda *_args: None)
    plugin._on_apply_action(option)
    assert bool(calls) is applied

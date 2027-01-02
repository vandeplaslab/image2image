"""Tests for the Elastix app and its modality cards."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from threading import get_ident
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import qtextra.helpers as hp
import tifffile
from image2image_reg.models import Preprocessing
from image2image_reg.workflows.elastix import ElastixReg
from pytestqt.qtbot import QtBot
from qtpy.QtWidgets import QWidget

from image2image.qt._wsi._list import PALETTE_SIZE, QtModalityItem, QtModalityList, get_next_color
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


def test_auto_translate_targets_exclude_source_by_name(modality_list) -> None:
    """Auto-translation targets exclude the source modality."""
    source = modality_list.registration_model.modalities["a_image"]
    assert sorted(m.name for m in modality_list.get_translation_targets(source)) == ["b_image", "c_image"]


def test_auto_attach_uses_file_stems_and_selected_pixel_size(
    modality_list: QtModalityList, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each dropped shape or point file becomes a named attachment at the selected resolution."""
    project = modality_list.registration_model
    card = modality_list.get_widget_for_modality(project.modalities["a_image"])
    shapes = tmp_path / "regions.geojson"
    points = tmp_path / "centroids.csv"
    shapes.write_text('{"type": "FeatureCollection", "features": []}')
    points.write_text("x,y\n1,2\n")
    monkeypatch.setattr(card, "_get_attachment_pixel_size", lambda: 2.5)

    card.auto_add_attachments([str(shapes), str(points)])

    assert project.attachment_shapes == {
        "regions": {"files": [str(shapes.resolve())], "pixel_size": 2.5, "attach_to": "a_image"}
    }
    assert project.attachment_points == {
        "centroids": {"files": [str(points.resolve())], "pixel_size": 2.5, "attach_to": "a_image"}
    }


def test_task_uses_clip_and_native_resolution(tmp_path) -> None:
    """Export options from the UI end up in the write command and the task id."""
    project = ElastixReg(name="test", output_dir=tmp_path, init=False)

    def _make(clip: str, **kwargs):
        return ImageElastixPlugin.make_registration_task(
            project, write_transformed=True, write_native=True, clip=clip, cli_command_func=lambda: "i2reg", **kwargs
        )

    task = _make("ignore")
    write_command = task.commands[-1]
    assert "--native_resolution" in write_command
    assert "--overwrite" in write_command
    assert write_command[write_command.index("--clip") + 1].strip("\"'") == "ignore"
    assert task.task_id != _make("clip").task_id
    assert task.task_id != _make("ignore", remove_merged=True).task_id


def test_task_passes_registration_options_only_when_set(tmp_path) -> None:
    """Registration options end up in the register command and the task id, and are omitted when off."""
    project = ElastixReg(name="test", output_dir=tmp_path, init=False)

    def _make(**kwargs):
        return ImageElastixPlugin.make_registration_task(project, cli_command_func=lambda: "i2reg", **kwargs)

    default = _make()
    register_command = default.commands[1]
    assert "--initialize_with_mask" not in register_command
    assert "--minimum_pyramid_size" not in register_command
    for flag in ("--auto_initialize", "--auto_mask", "--linear_pixel_size", "--nonlinear_pixel_size"):
        assert flag not in register_command

    task = _make(
        initialize_with_mask=True,
        minimum_pyramid_size=16,
        auto_initialize=True,
        auto_mask=True,
        linear_pixel_size=2.0,
        nonlinear_pixel_size=8.0,
    )
    register_command = task.commands[1]
    assert "--initialize_with_mask" in register_command
    assert register_command[register_command.index("--minimum_pyramid_size") + 1] == "16"
    assert "--auto_initialize" in register_command
    assert "--auto_mask" in register_command
    assert register_command[register_command.index("--linear_pixel_size") + 1] == "2.0"
    assert register_command[register_command.index("--nonlinear_pixel_size") + 1] == "8.0"
    assert task.task_id != default.task_id

    # each new option changes the task id and only adds its own flag
    for kwargs, flag in (
        ({"auto_initialize": True}, "--auto_initialize"),
        ({"auto_mask": True}, "--auto_mask"),
        ({"linear_pixel_size": 2.0}, "--linear_pixel_size"),
        ({"nonlinear_pixel_size": 8.0}, "--nonlinear_pixel_size"),
    ):
        single = _make(**kwargs)
        assert single.task_id != default.task_id
        assert next(arg for arg in single.commands[1] if arg not in default.commands[1]) == flag


def test_registration_option_widgets_follow_config(qtbot) -> None:
    """Registration option widgets start from the config, write changes back and feed the task options."""
    widget = QWidget()
    qtbot.addWidget(widget)
    widget.CONFIG = SimpleNamespace(
        initialize_with_mask=True,
        minimum_pyramid_size=16,
        auto_initialize=True,
        auto_mask=True,
        linear_pixel_size=2.0,
        nonlinear_pixel_size=8.0,
    )
    for name in ("_make_registration_option_widgets", "on_update_registration_config", "get_registration_options"):
        setattr(widget, name, MethodType(getattr(ImageElastixPlugin, name), widget))

    widget._make_registration_option_widgets(widget)
    assert widget.get_registration_options() == {
        "initialize_with_mask": True,
        "minimum_pyramid_size": 16,
        "auto_initialize": True,
        "auto_mask": True,
        "linear_pixel_size": 2.0,
        "nonlinear_pixel_size": 8.0,
    }

    widget.initialize_with_mask_check.setChecked(False)
    widget.minimum_pyramid_spin.setValue(0)
    widget.auto_initialize_check.setChecked(False)
    widget.auto_mask_check.setChecked(False)
    widget.linear_pixel_size_spin.setValue(0)
    widget.nonlinear_pixel_size_spin.setValue(0)
    assert widget.minimum_pyramid_spin.text() == "Default"
    assert widget.linear_pixel_size_spin.text() == "Off"
    assert widget.nonlinear_pixel_size_spin.text() == "Off"
    assert widget.CONFIG.initialize_with_mask is False
    assert widget.CONFIG.minimum_pyramid_size == 0
    assert widget.CONFIG.auto_initialize is False
    assert widget.CONFIG.auto_mask is False
    assert widget.CONFIG.linear_pixel_size == 0
    assert widget.CONFIG.nonlinear_pixel_size == 0
    assert widget.get_registration_options() == {
        "initialize_with_mask": False,
        "minimum_pyramid_size": 0,
        "auto_initialize": False,
        "auto_mask": False,
        "linear_pixel_size": 0,
        "nonlinear_pixel_size": 0,
    }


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

    def scale_for_pyramid(self, _pyramid: int) -> tuple[float, float]:
        return self.resolution, self.resolution

    def get_channel(self, _index: int, _pyramid: int, split_rgb: bool | None = None) -> np.ndarray:
        # like image2image-io, RGB images are split into separate channels unless told otherwise
        if self.is_rgb and split_rgb is not False:
            return self._image[..., 0]
        return self._image


class _Wrapper:
    """Minimal reader wrapper."""

    def __init__(self, readers: list[_Reader]):
        self.readers = readers

    def reader_iter(self):
        yield from self.readers

    def get_reader_for_path(self, path: Path) -> _Reader:
        return next(reader for reader in self.readers if reader.path == Path(path))

    def get_key_for_path(self, path: Path) -> list[str]:
        """Return keys for the given path."""
        return [reader.key for reader in self.readers if reader.path == Path(path)]


@pytest.fixture
def plugin(qtbot) -> ImageElastixPlugin:
    """Elastix plugin that doesn't leave any image jobs behind."""
    widget = ImageElastixPlugin(None)
    qtbot.addWidget(widget)
    yield widget
    widget._cancel_all_image_jobs()
    _wait_for_images(qtbot, widget)


def _load(plugin, monkeypatch, tmp_path, names: list[str], clean_names: list[str] | None = None) -> _Wrapper:
    """Pretend that images were loaded and populate the modality list."""
    clean_names = clean_names or names
    readers = [_Reader(_write_image(tmp_path / name / "image.tiff"), clean) for name, clean in zip(names, clean_names, strict=False)]
    wrapper = _Wrapper(readers)
    plugin.data_model.wrapper = wrapper
    monkeypatch.setattr(
        "image2image.qt.dialog_elastix.guess_preprocessing", lambda _reader: Preprocessing.fluorescence()
    )
    plugin.on_populate_list()
    return wrapper


def _wait_for_images(qtbot, plugin) -> None:
    """Wait until all images were read and preprocessed in the background."""
    qtbot.waitUntil(lambda: not plugin._running_image_jobs, timeout=5000)


def test_duplicate_image_names_get_unique_cards(plugin, monkeypatch, tmp_path) -> None:
    """Images with the same name from different directories all get a card."""
    _load(plugin, monkeypatch, tmp_path, ["one", "two", "three"], ["image", "image", "other"])
    assert sorted(plugin.registration_model.modalities) == ["image", "image-1", "other"]
    assert len(plugin.modality_list.widgets) == 3


@pytest.mark.parametrize("signal_name", ["evt_preview_preprocessing", "evt_preview_transform_preprocessing"])
def test_preview_adds_layer_with_current_hash(
    qtbot: QtBot, plugin: ImageElastixPlugin, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, signal_name: str
) -> None:
    """Both preview signals hash the applied settings and let the raw image be shown again."""
    monkeypatch.setattr(QtModalityItem, "_on_show_image", lambda _self: None)
    _load(plugin, monkeypatch, tmp_path, ["image"])
    plugin.setup_events()
    modality = plugin.registration_model.modalities["image"]
    card = plugin.modality_list.get_widget_for_modality(modality)
    signal = getattr(card, signal_name)
    with hp.qt_signals_blocked(plugin.use_preview_check):
        plugin.use_preview_check.setChecked(False)

    signal.emit(modality, modality.preprocessing)
    _wait_for_images(qtbot, plugin)
    layer = plugin.view.get_layer("image")
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, preview=True)

    rotated = modality.preprocessing.model_copy(update={"rotate_counter_clockwise": 90})
    signal.emit(modality, rotated)
    _wait_for_images(qtbot, plugin)
    layer = plugin.view.get_layer("image")
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, rotated, preview=True)

    plugin.on_show_modality(modality)
    _wait_for_images(qtbot, plugin)
    layer = plugin.view.get_layer("image")
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, preview=False)


def test_newer_preview_supersedes_pending_one(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """Only the most recently requested preview ends up in the viewer."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)
    modality = plugin.registration_model.modalities["image"]
    rotated = modality.preprocessing.model_copy(update={"rotate_counter_clockwise": 90})
    translated = modality.preprocessing.model_copy(update={"translate_x": 5})

    plugin.on_preview(modality, rotated)
    plugin.on_preview(modality, translated)
    _wait_for_images(qtbot, plugin)
    layer = plugin.view.get_layer("image")
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, translated)


def test_hiding_cancels_pending_image(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """A modality that is hidden while its image is being processed stays hidden."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)
    modality = plugin.registration_model.modalities["image"]

    plugin.on_show_modality(modality, overwrite=True)
    plugin.on_show_modality(modality, state=False)
    _wait_for_images(qtbot, plugin)
    layer = plugin.view.get_layer("image")
    assert layer is None or not layer.visible


def test_show_without_preview_skips_thumbnail(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """When preview is off, the (unused) thumbnail is never read."""
    wrapper = _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)
    modality = plugin.registration_model.modalities["image"]
    with hp.qt_signals_blocked(plugin.use_preview_check):
        plugin.use_preview_check.setChecked(False)

    calls = []
    monkeypatch.setattr(wrapper.readers[0], "get_thumbnail", lambda: calls.append(True))
    plugin.on_show_modality(modality, overwrite=True)
    _wait_for_images(qtbot, plugin)
    assert not calls
    layer = plugin.view.get_layer("image")
    assert layer.metadata["preview_hash"] == plugin._get_preprocessing_hash(modality, preview=False)


def test_show_reuses_loaded_reader_and_reads_off_gui_thread(
    qtbot: QtBot, plugin: ImageElastixPlugin, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Showing an image bypasses project path reconciliation and reads in a worker thread."""
    monkeypatch.setattr(QtModalityItem, "_on_show_image", lambda _self: None)
    wrapper = _load(plugin, monkeypatch, tmp_path, ["image"])
    modality = plugin.registration_model.modalities["image"]
    reader = wrapper.readers[0]
    gui_thread = get_ident()
    reads: list[int] = []
    get_channel = reader.get_channel

    def read(index: int, pyramid: int, split_rgb: bool | None = None) -> np.ndarray:
        reads.append(get_ident())
        return get_channel(index, pyramid, split_rgb)

    def fail_if_loading_paths(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Showing a loaded modality should not call get_wrapper")

    monkeypatch.setattr(type(plugin.data_model), "get_wrapper", fail_if_loading_paths)
    monkeypatch.setattr(reader, "get_channel", read)
    with hp.qt_signals_blocked(plugin.use_preview_check):
        plugin.use_preview_check.setChecked(False)

    plugin.on_show_modality(modality)
    _wait_for_images(qtbot, plugin)

    assert len(reads) == 1
    assert reads[0] != gui_thread
    assert plugin.view.get_layer("image") is not None


def test_show_rgb_without_preview(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """Unprocessed RGB images are shown with all of their color channels."""
    wrapper = _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)
    reader = wrapper.readers[0]
    reader.is_rgb = True
    reader._image = np.zeros((16, 16, 3), dtype=np.uint8)
    with hp.qt_signals_blocked(plugin.use_preview_check):
        plugin.use_preview_check.setChecked(False)

    plugin.on_show_modality(plugin.registration_model.modalities["image"], overwrite=True)
    _wait_for_images(qtbot, plugin)
    assert plugin.view.get_layer("image").rgb


def test_runtime_error_is_reported(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """RuntimeErrors (e.g. from SimpleITK) are reported and the job still finishes."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)

    def _fail(*_args):
        raise RuntimeError("sitk failed")

    toasts = []
    monkeypatch.setattr(plugin, "_read_and_preprocess", _fail)
    monkeypatch.setattr(hp, "toast", lambda *args, **_kwargs: toasts.append(args))
    plugin.on_show_modality(plugin.registration_model.modalities["image"], overwrite=True)
    _wait_for_images(qtbot, plugin)
    assert len(toasts) == 1
    assert "sitk failed" in toasts[0][2]
    assert not plugin._image_jobs


def test_renaming_keeps_pending_image(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """An image that is still being processed when its modality is renamed is shown under the new name."""
    _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)
    modality = plugin.registration_model.modalities["image"]
    plugin.view.remove_layer("image")

    plugin.on_show_modality(modality, overwrite=True)
    plugin.on_rename_modality(plugin.modality_list.get_widget_for_modality(modality), "renamed")
    _wait_for_images(qtbot, plugin)
    assert plugin.view.get_layer("image") is None
    assert plugin.view.get_layer("renamed") is not None


def test_worker_gets_copy_of_preprocessing(qtbot, plugin, monkeypatch, tmp_path) -> None:
    """Edits made in the preprocessing dialog while a job runs don't leak into that job."""
    wrapper = _load(plugin, monkeypatch, tmp_path, ["image"])
    _wait_for_images(qtbot, plugin)
    modality = plugin.registration_model.modalities["image"]
    seen = []

    def _record(_reader, _pyramid, preprocessing):
        seen.append(preprocessing)
        return wrapper.readers[0]._image, (1.0, 1.0)

    monkeypatch.setattr(plugin, "_read_and_preprocess", _record)
    preprocessing = modality.preprocessing.model_copy(deep=True)
    plugin.on_preview(modality, preprocessing)
    _wait_for_images(qtbot, plugin)
    assert seen == [preprocessing]
    assert seen[0] is not preprocessing


def test_hiding_does_not_process_image(plugin, monkeypatch, tmp_path) -> None:
    """Hiding a modality never reads or preprocesses the image."""
    wrapper = _load(plugin, monkeypatch, tmp_path, ["image"])
    modality = plugin.registration_model.modalities["image"]

    def _fail(_path):
        raise AssertionError("Image should not be read when hiding")

    monkeypatch.setattr(wrapper, "get_reader_for_path", _fail)
    plugin.on_show_modality(modality, state=False)
    assert not plugin.modality_list.get_widget_for_modality(modality).visible_btn.currentState()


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
    assert {name: w.visible_btn.currentState() for name, w in widgets.items()} == {"a": True, "b": False, "c": False}

    widgets["a"]._preprocessing_dlg = None
    plugin.on_preview_close(widgets["a"].modality)
    assert {name: w.visible_btn.currentState() for name, w in widgets.items()} == {"a": True, "b": False, "c": True}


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


@pytest.mark.parametrize("suffix", [".elastix", ".wsireg"])
def test_loaded_project_saves_in_place(
    plugin: ImageElastixPlugin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    """Saving an opened project keeps using its existing folder."""
    project = ElastixReg(project_dir=tmp_path / f"demo{suffix}")
    config_path = project.save()
    monkeypatch.setattr(hp, "confirm", lambda *_args, **_kwargs: True)

    plugin._on_load_from_project(project.project_dir)

    assert plugin.save_model() == config_path
    assert set(tmp_path.iterdir()) == {project.project_dir}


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


def test_loading_missing_project_notifies_user(
    plugin: ImageElastixPlugin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project that no longer exists is reported to the user instead of failing silently."""
    toasts = []
    monkeypatch.setattr(hp, "long_toast", lambda *args, **_kwargs: toasts.append(args))
    old_model = plugin.registration_model

    plugin._on_load_from_project(tmp_path / "missing.elastix")

    assert len(toasts) == 1
    assert "does not exist" in toasts[0][2]
    assert plugin.registration_model is old_model


def test_loading_project_with_moved_image_notifies_user(
    plugin: ImageElastixPlugin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project whose images were moved away is reported with the missing path."""
    project = ElastixReg(project_dir=tmp_path / "demo.elastix")
    image_path = _write_image(tmp_path / "images" / "image.tiff")
    project.add_modality(name="image", path=image_path, preprocessing=Preprocessing.fluorescence())
    project.save()
    image_path.unlink()
    toasts = []
    monkeypatch.setattr(hp, "long_toast", lambda *args, **_kwargs: toasts.append(args))

    plugin._on_load_from_project(project.project_dir)

    assert len(toasts) == 1
    assert "image.tiff" in toasts[0][2]


def test_loading_non_project_folder_reports_reason(
    plugin: ImageElastixPlugin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing folder that is not a project reports why, not a low-level file error."""
    toasts = []
    monkeypatch.setattr(hp, "long_toast", lambda *args, **_kwargs: toasts.append(args))

    plugin._on_load_from_project(tmp_path)

    assert len(toasts) == 1
    assert "is not a valid ElastixReg project" in toasts[0][2]

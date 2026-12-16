"""Tests for auto-translation of preprocessing."""

from __future__ import annotations

import numpy as np
from image2image_reg.models import Modality, Preprocessing

from image2image.qt._wsi._list import QtModalityList
from image2image.qt._wsi._preprocessing import PreprocessingDialog


def _make_modality(name: str = "source") -> Modality:
    """Create a minimal modality for preprocessing dialog tests."""
    preprocessing = Preprocessing.basic(channel_indices=[0], channel_names=["channel"])
    return Modality(
        name=name,
        path=np.zeros((16, 16), dtype=np.uint8),
        channel_names=["channel"],
        preprocessing=preprocessing,
    )


def test_auto_translate_result_replaces_translation_and_previews(qtbot) -> None:
    """Auto-translation results update the working translation and request a spatial preview."""
    modality = _make_modality()
    dialog = PreprocessingDialog(modality)
    qtbot.addWidget(dialog)
    previewed = []
    dialog.evt_preview_transform_preprocessing.connect(lambda *_: previewed.append(True))

    dialog._on_auto_translate_finished((126.4, -17.6))

    assert dialog.preprocessing.translate_x == 126
    assert dialog.preprocessing.translate_y == -18
    qtbot.waitUntil(lambda: bool(previewed), timeout=1_000)
    assert previewed == [True]


def test_auto_translate_cancelled_result_is_ignored(qtbot) -> None:
    """A late worker result cannot overwrite translation after cancellation."""
    dialog = PreprocessingDialog(_make_modality())
    qtbot.addWidget(dialog)
    dialog.preprocessing.translate_x = 10
    dialog.preprocessing.translate_y = 20
    dialog._auto_translate_cancelled = True

    dialog._on_auto_translate_finished((126.4, -17.6))

    assert dialog.preprocessing.translate_x == 10
    assert dialog.preprocessing.translate_y == 20


def test_auto_translate_targets_exclude_the_source_modality() -> None:
    """Target selection never presents the image being translated."""
    source = _make_modality("source")
    target = _make_modality("target")

    class FakeModalityList:
        def model_iter(self):
            return [source, target]

    assert QtModalityList.get_translation_targets(FakeModalityList(), source) == [target]


def test_valis_keeps_only_translation_controls_unlocked(qtbot) -> None:
    """Valis allows auto-translation refinement without unlocking other spatial settings."""
    dialog = PreprocessingDialog(_make_modality(), valis=True)
    qtbot.addWidget(dialog)

    assert dialog.translate_x.isEnabled()
    assert dialog.translate_y.isEnabled()
    assert dialog.auto_translate_btn.isEnabled()
    assert not dialog.rotate_spin.isEnabled()
    assert not dialog.downsample_spin.isEnabled()


def _fake_estimate(moving, fixed, moving_preprocessing, fixed_preprocessing):
    """Return a translation derived from the name, failing for modalities named 'bad'."""
    if moving.name == "bad":
        raise ValueError("low response")
    return float(len(moving.name)), -1.0


def test_iter_translation_estimates_continues_after_failure(monkeypatch) -> None:
    """Every modality is estimated in order, and one failure does not stop the rest."""
    import image2image_reg.elastix.auto_translate as auto_translate

    from image2image.qt._wsi._auto_translate import ProgressStepStatus, iter_translation_estimates

    monkeypatch.setattr(auto_translate, "estimate_translation", _fake_estimate)
    reference = _make_modality("ref")
    outputs = list(iter_translation_estimates([_make_modality("bad"), _make_modality("abcd")], reference))

    statuses = [(index, status) for index, status, _ in outputs]
    assert statuses == [
        (0, ProgressStepStatus.IN_PROGRESS),
        (0, ProgressStepStatus.FAILED),
        (1, ProgressStepStatus.IN_PROGRESS),
        (1, ProgressStepStatus.COMPLETE),
    ]
    assert isinstance(outputs[1][2], ValueError)
    assert outputs[3][2] == (4.0, -1.0)


def test_auto_translate_dialog_reports_results(qtbot, monkeypatch) -> None:
    """The progress dialog emits successful translations and records failures."""
    import image2image_reg.elastix.auto_translate as auto_translate

    from image2image.qt._wsi._auto_translate import AutoTranslateDialog

    monkeypatch.setattr(auto_translate, "estimate_translation", _fake_estimate)
    dialog = AutoTranslateDialog(None, _make_modality("ref"), [_make_modality("bad"), _make_modality("abcd")])
    qtbot.addWidget(dialog)
    emitted = []
    dialog.evt_translation.connect(lambda *args: emitted.append(args))

    dialog.start()
    qtbot.waitUntil(lambda: not dialog.is_running, timeout=5_000)

    assert emitted == [("abcd", 4.0, -1.0)]
    assert list(dialog.failed) == ["bad"]
    assert dialog.n_completed == 1
    assert dialog.cancel_btn.text() == "Close"


def test_translation_estimate_is_written_to_the_model() -> None:
    """A batch result rounds into the modality preprocessing and refreshes its label and layers."""
    from types import SimpleNamespace

    from image2image.qt._dialog_wsi import ImageWsiPluginWidget

    modality = _make_modality("moving")
    calls = []
    widget = SimpleNamespace(on_update_preprocessing=lambda: calls.append("label"))
    fake = SimpleNamespace(
        registration_model=SimpleNamespace(modalities={"moving": modality}),
        modality_list=SimpleNamespace(get_widget_for_modality=lambda _: widget),
        on_show_modalities=lambda: calls.append("show"),
    )

    ImageWsiPluginWidget._on_translation_estimated(fake, "moving", 12.6, -3.4)
    ImageWsiPluginWidget._on_translation_estimated(fake, "missing", 1.0, 1.0)

    assert (modality.preprocessing.translate_x, modality.preprocessing.translate_y) == (13, -3)
    assert calls == ["label", "show"]


def test_reference_picker_preselects_reference(qtbot) -> None:
    """The preselected reference is listed first, labelled, and is the default button."""
    from qtpy.QtWidgets import QPushButton

    from image2image.qt._wsi._auto_translate import make_reference_picker

    dialog = make_reference_picker(None, ["a", "b", "c"], preselected="b")
    qtbot.addWidget(dialog)

    assert list(dialog.options) == ["b (reference)", "a", "c"]
    defaults = [btn.text() for btn in dialog.findChildren(QPushButton) if btn.isDefault()]
    assert defaults == ["b (reference)"]
    dialog.findChildren(QPushButton)[0].click()
    assert dialog.option == "b"


def test_reference_picker_without_reference(qtbot) -> None:
    """Without a reference the order is kept and no button is the default."""
    from qtpy.QtWidgets import QPushButton

    from image2image.qt._wsi._auto_translate import make_reference_picker

    dialog = make_reference_picker(None, ["a", "b"])
    qtbot.addWidget(dialog)

    assert list(dialog.options) == ["a", "b"]
    assert not any(btn.isDefault() for btn in dialog.findChildren(QPushButton))

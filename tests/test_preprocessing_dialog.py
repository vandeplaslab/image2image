"""Tests for the preprocessing dialog."""

from __future__ import annotations

import numpy as np
import pytest
from image2image_reg.models import Modality, Preprocessing

from image2image.config import STATE
from image2image.qt._wsi._preprocessing import PreprocessingDialog, get_methods_for_modality

RGB_ONLY = ["ColorfulStandardizer", "HEDeconvolution", "JCDist", "ColorDeconvolver"]


def _make_modality(channel_names: list[str] | None = None, **kwargs) -> Modality:
    """Create a minimal multi-channel modality."""
    channel_names = channel_names or ["a", "b", "c", "d"]
    return Modality(
        name="source",
        path=np.zeros((len(channel_names), 16, 16), dtype=np.uint8),
        channel_names=channel_names,
        preprocessing=Preprocessing.basic(channel_names=channel_names, **kwargs),
    )


@pytest.fixture
def allow_valis(monkeypatch) -> None:
    """Pretend that valis is installed."""
    monkeypatch.setattr(type(STATE), "allow_valis", property(lambda self: True))


@pytest.mark.parametrize("channel_indices", [None, []])
def test_no_channel_indices_selects_all_channels(qtbot, channel_indices) -> None:
    """Dialog opens when no channels were saved and shows all channels as used."""
    dialog = PreprocessingDialog(_make_modality(channel_indices=channel_indices))
    qtbot.addWidget(dialog)
    assert dialog.channel_table.get_all_checked() == [0, 1, 2, 3]


def test_vertical_flip_is_loaded(qtbot) -> None:
    """Vertical flip is shown as vertical and survives a spatial edit."""
    dialog = PreprocessingDialog(_make_modality(flip="v"))
    qtbot.addWidget(dialog)
    assert dialog.flip_choices_toggle.currentValue() == "Vertical"
    dialog.on_update_transform_model()
    assert dialog.preprocessing.flip == "v"


def test_methods_filtered_for_non_rgb(allow_valis) -> None:
    """RGB-only methods are not offered for multi-channel images."""
    methods = get_methods_for_modality(_make_modality())
    assert not set(RGB_ONLY) & set(methods)
    assert "MaxIntensityProjection" in methods
    assert "ChannelGetter" in methods


def test_rgb_methods_offered_for_rgb(allow_valis) -> None:
    """RGB images are offered every image2image-valis processor."""
    methods = get_methods_for_modality(_make_modality(["R", "G", "B"]))
    assert set(RGB_ONLY) <= set(methods)
    assert "HEPreprocessing" not in methods


def test_methods_filtered_without_valis(monkeypatch) -> None:
    """Only non-valis methods are offered when valis is not available."""
    monkeypatch.setattr(type(STATE), "allow_valis", property(lambda self: False))
    assert get_methods_for_modality(_make_modality()) == ["NoProcessing", "I2RegPreprocessor"]


def test_saved_method_is_kept_when_not_offered(qtbot, allow_valis) -> None:
    """A saved method that is not offered for the modality is not overwritten on edit."""
    modality = _make_modality()
    modality.preprocessing.method = "ColorfulStandardizer"
    dialog = PreprocessingDialog(modality, valis=True)
    qtbot.addWidget(dialog)
    assert dialog.method.currentText() == "ColorfulStandardizer"
    dialog.contrast_check.setChecked(not dialog.contrast_check.isChecked())
    assert dialog.preprocessing.method == "ColorfulStandardizer"


def test_intensity_edit_keeps_projection_and_dtype(qtbot) -> None:
    """Editing intensity settings does not override max intensity projection or uint8 conversion."""
    dialog = PreprocessingDialog(_make_modality(max_intensity_projection=False, as_uint8=False))
    qtbot.addWidget(dialog)
    dialog.contrast_check.setChecked(not dialog.contrast_check.isChecked())
    assert dialog.preprocessing.max_intensity_projection is False
    assert dialog.preprocessing.as_uint8 is False


def test_clip_percentile_round_trip(qtbot) -> None:
    """The clip percentile is loaded into the dialog, and 'Off' (0) is saved as None."""
    dialog = PreprocessingDialog(_make_modality(clip_percentile=99.5))
    qtbot.addWidget(dialog)
    assert dialog.clip_spin.value() == 99.5

    dialog.clip_spin.setValue(98.0)
    assert dialog.preprocessing.clip_percentile == 98.0
    dialog.clip_spin.setValue(0)
    assert dialog.clip_spin.text() == "Off"
    assert dialog.preprocessing.clip_percentile is None


def test_selected_channels_ignore_table_sorting(qtbot) -> None:
    """Channel names are saved in reader order even if the table is sorted."""
    channel_names = ["d", "b", "c", "a"]
    dialog = PreprocessingDialog(_make_modality(channel_names, channel_indices=[0, 3]))
    qtbot.addWidget(dialog)
    dialog.channel_table.model().sort(dialog.TABLE_CONFIG.channel_name)
    channel_ids, names = dialog.get_selected_channels()
    assert channel_ids == [0, 3]
    assert names == channel_names


@pytest.mark.parametrize(("start", "step", "expected"), [(350, 15, 5), (-350, -15, -5), (10, 15, 25)])
def test_rotate_wraps(qtbot, start, step, expected) -> None:
    """Rotation buttons wrap around instead of clamping at +/-360."""
    dialog = PreprocessingDialog(_make_modality())
    qtbot.addWidget(dialog)
    dialog.rotate_spin.setValue(start)
    dialog.on_rotate(step)
    assert dialog.rotate_spin.value() == expected


def test_close_button_reverts_label(qtbot) -> None:
    """The title-bar close button goes through `on_close` and emits the original preprocessing."""
    modality = _make_modality()
    dialog = PreprocessingDialog(modality)
    qtbot.addWidget(dialog)
    emitted = []
    dialog.evt_update.connect(emitted.append)
    dialog._close_handle.click()
    assert emitted == [modality.preprocessing]

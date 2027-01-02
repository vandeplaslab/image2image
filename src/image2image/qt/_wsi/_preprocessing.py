"""Pre-processing dialog."""

from __future__ import annotations

import math
import typing as ty
from copy import deepcopy
from functools import partial

from koyo.secret import hash_parameters
from loguru import logger
from qtextra import helpers as hp
from qtextra.utils.table_config import TableConfig
from qtextra.widgets.qt_dialog import QtFramelessTool
from qtextra.widgets.qt_table_view_check import MultiColumnSingleValueProxyModel, QtCheckableTableView
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QDialog, QFormLayout, QWidget
from superqt.utils import FunctionWorker, create_worker, qdebounced

from image2image.config import STATE

if ty.TYPE_CHECKING:
    from image2image_reg.models import Modality, Preprocessing


def get_methods_for_modality(modality: Modality) -> list[str]:
    """Select options that are appropriate for the modality."""

    def _maybe_pop(option: str) -> None:
        if option in options:
            options.remove(option)

    options = [
        "NoProcessing",
        "I2RegPreprocessor",
        "OD",
        "ColorfulStandardizer",  # only for RGB
        "Luminosity",  # only for RGB
        "BgColorDistance",  # only for RGB
        "StainFlattener",  # only for RGB
        "Gray",  # only for RGB
        "JCDist",  # only for RGB
        "ColorDeconvolver",  # only for RGB
        "HEDeconvolution",  # only for RGB
        "ChannelGetter",
        "MaxIntensityProjection",
    ]
    rgb_only = [
        "ColorfulStandardizer",
        "Luminosity",
        "BgColorDistance",
        "StainFlattener",
        "Gray",
        "JCDist",
        "ColorDeconvolver",
        "HEDeconvolution",
    ]
    to_pop = []
    # if not rgb, remove a couple of options
    if len(modality.channel_names) != 3 and "R" not in modality.channel_names:
        to_pop.extend(rgb_only)
    # the other methods are image2image-valis processors
    if not STATE.allow_valis:
        to_pop.extend(options[2:])
    for option in set(to_pop):
        _maybe_pop(option)
    return options


def handle_default(option: str, preprocessing: Preprocessing, valis: bool = False) -> Preprocessing:
    """Handle setting of default."""
    from image2image_reg.models import Preprocessing

    channel_names = preprocessing.channel_names
    channel_indices = preprocessing.channel_indices

    option = option.lower()

    kwargs = {
        "valis": valis,
        "channel_names": channel_names,
        "channel_indices": channel_indices,
        # retain spatial settings
        "flip": preprocessing.flip,
        "translate_x": preprocessing.translate_x,
        "translate_y": preprocessing.translate_y,
        "rotate_counter_clockwise": preprocessing.rotate_counter_clockwise,
        "downsample": preprocessing.downsample,
        "affine": preprocessing.affine,
        # retain crop and mask
        "use_mask": preprocessing.use_mask,
        "mask": preprocessing.mask,
        "mask_bbox": preprocessing.mask_bbox,
        "mask_polygon": preprocessing.mask_polygon,
        "use_crop": preprocessing.use_crop,
        "crop_bbox": preprocessing.crop_bbox,
        "crop_polygon": preprocessing.crop_polygon,
    }
    if option == "brightfield":
        new_preprocessing = Preprocessing.brightfield(**kwargs)
    elif option == "fluorescence":
        new_preprocessing = Preprocessing.fluorescence(**kwargs)
    elif option == "h&e":
        new_preprocessing = Preprocessing.he(**kwargs)
    elif option == "pas":
        new_preprocessing = Preprocessing.pas(**kwargs)
    elif option in ["postaf(e)", "postaf(egfp)"]:
        new_preprocessing = Preprocessing.postaf(which="egfp", **kwargs)
    elif option in ["postaf(b)", "postaf(brightfield)"]:
        new_preprocessing = Preprocessing.postaf(which="brightfield", **kwargs)
    elif option == "dapi":
        new_preprocessing = Preprocessing.dapi(**kwargs)
    else:
        new_preprocessing = Preprocessing.basic(**kwargs)
    return new_preprocessing


class PreprocessingDialog(QtFramelessTool):
    """Pre-processing."""

    evt_update = Signal(object)  # used to update the model
    evt_preview_preprocessing = Signal(object, object)  # used to preview the entire preprocessing pipeline
    evt_preview_transform_preprocessing = Signal(object, object)  # used to preview the preprocessing (spatial)
    evt_set_preprocessing = Signal(object)  # used to set the preprocessing

    TABLE_CONFIG = (
        TableConfig()
        .add("", "check", "bool", 25, no_sort=True, sizing="fixed")
        .add("index", "channel_index", "int", 100, sizing="contents")
        .add("name", "channel_name", "str", 250, sizing="stretch")
    )
    MINIMUM_WIDTH = 400
    MAXIMUM_WIDTH = 450

    def __init__(
        self,
        modality: Modality,
        color: str = "#f0f0f0",
        parent: QWidget | None = None,
        locked: bool = False,
        valis: bool = False,
        translation_targets: ty.Callable[[], ty.Iterable[Modality]] | None = None,
    ):
        self.valis = valis
        self.color = color
        self.modality = modality
        self._translation_targets = translation_targets
        self._auto_translate_worker: FunctionWorker[tuple[float, float]] | None = None
        self._auto_translate_cancelled = False
        self._auto_translate_widget_state: dict[QWidget, bool] | None = None
        super().__init__(parent)
        self.setMinimumWidth(self.MINIMUM_WIDTH)
        self.setMaximumWidth(self.MAXIMUM_WIDTH)
        self.setMinimumHeight(400)

        self.preprocessing = deepcopy(modality.preprocessing)
        self.original_hash = hash_parameters(**self.preprocessing.to_dict())
        self.set_from_model()
        self.lock(locked)
        self.on_toggle_available()

    def lock(self, lock: bool) -> None:
        """Lock/unlock widgets."""
        hp.disable_widgets(
            *self.flip_choices_toggle.buttonList(),
            self.rotate_spin,
            self.rotate_bck,
            self.rotate_fwd,
            self.downsample_spin,
            disabled=lock or self.valis,
        )
        hp.disable_widgets(
            self.translate_x,
            self.translate_left,
            self.translate_right,
            self.translate_y,
            self.translate_up,
            self.translate_down,
            self.auto_translate_btn,
            disabled=lock,
        )

    def on_toggle_available(self) -> None:
        """Toggle available options."""
        if not self.valis:
            return
        hp.disable_widgets(
            *self.type_choice_toggle.buttonList(),
            self.equalize_check,
            self.contrast_check,
            self.invert_check,
            self.clip_spin,
            disabled=self.method.currentText() != "I2RegPreprocessor",
        )
        hp.disable_widgets(
            self.channel_table,
            self.filter_by_channel,
            disabled=self.method.currentText() not in ["I2RegPreprocessor", "MaxIntensityProjection"],
        )

    @qdebounced(timeout=500, leading=False)
    def on_preview_preprocessing(self) -> None:
        """Preview preprocessing."""
        if not self.preview_check.isChecked():
            return
        self.evt_preview_preprocessing.emit(self.modality, self.preprocessing)

    @qdebounced(timeout=300, leading=False)
    def on_preview_preprocessing_transform(self) -> None:
        """Preview preprocessing."""
        if not self.preview_check.isChecked():
            return
        self.evt_preview_transform_preprocessing.emit(self.modality, self.preprocessing)

    def set_from_model(self) -> None:
        """Set from the model."""
        from image2image_reg.models.preprocessing import CoordinateFlip

        with self.setting_config():
            self._title_label.setText(f"{self.modality.name}")
            method = {None: "NoProcessing", "None": "NoProcessing"}.get(
                self.preprocessing.method, self.preprocessing.method
            )
            # keep a saved method visible even if it's not offered for this modality, so that it's not overwritten
            if self.method.findText(method) == -1:
                self.method.addItem(method)
            self.method.setCurrentText(method)
            image_type = {"BF": 0, "FL": 1}[self.preprocessing.image_type.value]
            self.type_choice_toggle.setValue(["Brightfield", "Fluorescence"][image_type])
            background_subtract = self.preprocessing.background_subtract.value.capitalize()
            self.background_toggle.setValue(background_subtract)
            # spectral
            self.contrast_check.setChecked(self.preprocessing.contrast_enhance)
            self.equalize_check.setChecked(self.preprocessing.equalize_histogram)
            self.invert_check.setChecked(self.preprocessing.invert_intensity)
            self.clip_spin.setValue(self.preprocessing.clip_percentile or 0)
            # spatial
            flip = {"None": 0, CoordinateFlip.HORIZONTAL: 1, CoordinateFlip.VERTICAL: 2}.get(self.preprocessing.flip, 0)
            self.flip_choices_toggle.setValue(["None", "Horizontal", "Vertical"][flip])
            self.translate_x.setValue(self.preprocessing.translate_x)
            self.translate_y.setValue(self.preprocessing.translate_y)
            self.rotate_spin.setValue(self.preprocessing.rotate_counter_clockwise)
            self.downsample_spin.setValue(self.preprocessing.downsample)
            self.set_selected_channels()
        self.on_preview_preprocessing()

    def set_selected_channels(self) -> None:
        """Set selected channels."""
        channel_names = self.modality.channel_names
        # no channel indices means that all channels are used, so reflect that in the table
        channel_ids = self.preprocessing.channel_indices or list(range(len(channel_names)))

        data = []
        for i, name in enumerate(channel_names):
            data.append([i in channel_ids, i, name])
        self.channel_table.reset_data()
        self.channel_table.add_data(data)

    def get_selected_channels(self) -> tuple[list[int], list[str]]:
        """Get selected channel indices and all channel names (in the reader's order)."""
        checked = self.channel_table.get_all_checked()
        channel_ids = sorted(self.channel_table.get_value(self.TABLE_CONFIG.channel_index, i) for i in checked)
        return channel_ids, list(self.modality.channel_names)

    def on_update_model(self, _: ty.Any = None) -> None:
        """Update model."""
        if self._is_setting_config:
            return
        image_type = self.type_choice_toggle.currentValue().lower()
        background_subtract = self.background_toggle.currentValue().lower()
        self.preprocessing.method = self.method.currentText()
        self.preprocessing.image_type = {"brightfield": "BF", "fluorescence": "FL"}[image_type]
        self.preprocessing.background_subtract = background_subtract
        self.preprocessing.contrast_enhance = self.contrast_check.isChecked()
        self.preprocessing.equalize_histogram = self.equalize_check.isChecked()
        self.preprocessing.invert_intensity = self.invert_check.isChecked()
        # 0 is shown as "Off"
        self.preprocessing.clip_percentile = self.clip_spin.value() or None
        self.preprocessing.channel_indices, self.preprocessing.channel_names = self.get_selected_channels()
        self.evt_update.emit(self.preprocessing)
        self.on_preview_preprocessing()

    def on_update_transform_model(self, _=None) -> None:
        """Update model."""
        if self._is_setting_config:
            return
        flip = self.flip_choices_toggle.currentValue()
        self.preprocessing.flip = {"None": None, "": None, "Horizontal": "h", "Vertical": "v"}[flip]
        # x = self.translate_x.value() * self.modality.pixel_size
        # y = self.translate_y.value() * self.modality.pixel_size
        # set values in physical units (microns)
        self.preprocessing.translate_x = self.translate_x.value()
        self.preprocessing.translate_y = self.translate_y.value()
        self.preprocessing.rotate_counter_clockwise = self.rotate_spin.value()
        self.preprocessing.downsample = self.downsample_spin.value()
        self.evt_update.emit(self.preprocessing)
        self.on_preview_preprocessing_transform()

    def on_set_defaults(self, text: str) -> None:
        """Set defaults."""
        if not hp.confirm(
            self, f"Are you sure you want to set to <b>{text}</b> defaults? This will overwrite other settings."
        ):
            return
        self.preprocessing = handle_default(text, self.preprocessing, valis=self.valis)
        self.set_from_model()
        self.evt_update.emit(self.preprocessing)
        if self.preview_check.isChecked():
            self.evt_preview_transform_preprocessing.emit(self.modality, self.preprocessing)
        self.on_preview_preprocessing()

    def on_accept(self) -> None:
        """Accept."""
        self.evt_update.emit(self.preprocessing)
        self.evt_set_preprocessing.emit(self.preprocessing)
        self.close()

    def on_close(self) -> None:
        """Close model."""
        new_hash = hash_parameters(**self.preprocessing.to_dict())
        if new_hash != self.original_hash and not hp.confirm(
            self,
            "You've made changes to the preprocessing settings. Closing will discard them. "
            "<br><b>Are you sure you wish to continue?</b>",
        ):
            return False
        self._cancel_auto_translate()
        self.evt_update.emit(self.modality.preprocessing)
        self.close()
        return None

    def on_rotate(self, value: int, **_kwargs: ty.Any) -> None:
        """Increment rotation by specified value, wrapping around at +/-360 degrees (same as the model)."""
        self.rotate_spin.setValue(math.fmod(self.rotate_spin.value() + value, 360))

    def on_translate_x(self, value: int) -> None:
        """Increment translation(x) by specified value."""
        self.translate_x.setValue(self.translate_x.value() + value)

    def on_translate_y(self, value: int) -> None:
        """Increment translation(y) by specified value."""
        self.translate_y.setValue(self.translate_y.value() + value)

    def on_auto_translate(self) -> None:
        """Select a target image and estimate the translation in a worker."""
        if self._auto_translate_worker is not None:
            return
        targets = (
            {target.name: target for target in self._translation_targets() if target != self.modality}
            if self._translation_targets
            else {}
        )
        if not targets:
            hp.warn_pretty(self, "Load another image before using auto-translation.", "No target image")
            return

        from qtextra.widgets.qt_select_one import QtScrollablePickOption

        dialog = QtScrollablePickOption(
            self,
            "Select the target image. The open preprocessing dialog image will be translated to overlap it.",
            options={name: name for name in targets},
            orientation="vertical",
        )
        dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        hp.show_above_widget(dialog, self.auto_translate_btn)
        if dialog.exec_() != QDialog.DialogCode.Accepted:
            return
        target = targets.get(dialog.option)
        if target is None or target.preprocessing is None:
            hp.warn_pretty(self, "The selected target does not have preprocessing settings.", "Invalid target")
            return
        self._start_auto_translate(target)

    def _start_auto_translate(self, target: Modality) -> None:
        """Start a background translation estimate against ``target``."""
        from image2image_reg.elastix.auto_translate import estimate_translation

        self._auto_translate_cancelled = False
        self._set_auto_translate_busy(True)
        self._auto_translate_worker = create_worker(
            estimate_translation,
            self.modality,
            target,
            deepcopy(self.preprocessing),
            deepcopy(target.preprocessing),
            _start_thread=True,
            _connect={
                "returned": self._on_auto_translate_finished,
                "errored": self._on_auto_translate_error,
                "finished": self._on_auto_translate_worker_finished,
            },
        )

    def _set_auto_translate_busy(self, busy: bool) -> None:
        """Disable editing controls while a translation estimate is running."""
        if busy:
            self._auto_translate_widget_state = {
                widget: widget.isEnabled() for widget in self.findChildren(QWidget) if widget is not self.cancel_btn
            }
            for widget in self._auto_translate_widget_state:
                widget.setEnabled(False)
            self.cancel_btn.setEnabled(True)
            self.auto_translate_btn.setText("Working...")
            return
        if self._auto_translate_widget_state is not None:
            for widget, enabled in self._auto_translate_widget_state.items():
                widget.setEnabled(enabled)
        self._auto_translate_widget_state = None
        self.auto_translate_btn.setText("")

    def _cancel_auto_translate(self) -> None:
        """Discard a running auto-translation result when the dialog closes."""
        self._auto_translate_cancelled = True
        if self._auto_translate_worker is not None:
            self._auto_translate_worker.quit()

    def _on_auto_translate_finished(self, translation: tuple[float, float]) -> None:
        """Apply a completed translation estimate to the current dialog state."""
        if self._auto_translate_cancelled:
            return
        translate_x, translate_y = translation
        with self.setting_config():
            self.translate_x.setValue(round(translate_x))
            self.translate_y.setValue(round(translate_y))
        self.on_update_transform_model()

    def _on_auto_translate_error(self, exception: Exception) -> None:
        """Report a failed translation estimate without changing the translation."""
        if not self._auto_translate_cancelled:
            logger.exception("Auto-translation failed: {}", exception)
            hp.warn_pretty(self, str(exception), "Auto-translation failed")

    def _on_auto_translate_worker_finished(self) -> None:
        """Restore editing controls after an auto-translation worker exits."""
        self._auto_translate_worker = None
        self._set_auto_translate_busy(False)

    def on_auto_clip(self) -> None:
        """Select clip intensity from a couple of common values."""
        menu = hp.make_menu(self)
        hp.make_menu_from_options(
            self, menu, ["0%", "75%", "95%", "97.5%", "99%", "99.5%"], func=self._on_set_clip_intensity
        )
        hp.show_below_widget(menu, self.auto_clip)

    def _on_set_clip_intensity(self, intensity: str) -> None:
        """Set clip intensity."""
        intensity = float(intensity.strip("%"))
        self.clip_spin.setValue(intensity)

    # noinspection PyAttributeOutsideInit
    def make_panel(self) -> QFormLayout:
        """Make panel."""
        button_layout_1 = hp.make_h_layout(
            hp.make_btn(
                self, "Basic", tooltip="Apply basic preprocessing.", func=lambda: self.on_set_defaults("Basic")
            ),
            hp.make_btn(
                self,
                "Brightfield",
                tooltip="Apply brightfield preprocessing.",
                func=lambda: self.on_set_defaults("Brightfield"),
            ),
            hp.make_btn(
                self,
                "Fluorescence",
                tooltip="Apply fluorescence preprocessing.",
                func=lambda: self.on_set_defaults("Fluorescence"),
            ),
            hp.make_btn(self, "H&E", tooltip="Apply H&E preprocessing.", func=lambda: self.on_set_defaults("H&E")),
            hp.make_btn(self, "PAS", tooltip="Apply PAS preprocessing.", func=lambda: self.on_set_defaults("PAS")),
            spacing=1,
            margin=1,
            stretch_after=True,
            stretch_before=True,
        )
        button_layout_2 = hp.make_h_layout(
            hp.make_btn(
                self,
                "postAF(B)",
                tooltip="Apply postAF(B) preprocessing.",
                func=lambda: self.on_set_defaults("postAF(B)"),
            ),
            hp.make_btn(
                self,
                "postAF(E)",
                tooltip="Apply postAF(E) preprocessing.",
                func=lambda: self.on_set_defaults("postAF(E)"),
            ),
            hp.make_btn(self, "DAPI", tooltip="Apply DAPI preprocessing.", func=lambda: self.on_set_defaults("DAPI")),
            spacing=1,
            margin=1,
            stretch_after=True,
            stretch_before=True,
        )

        # pre-processing method
        self.method = hp.make_combobox(
            self,
            get_methods_for_modality(self.modality),
            tooltip="Preprocessing method. This is only available for Valis registration.",
            func=[self.on_toggle_available, self.on_update_model],
        )
        self.method.setHidden(not self.valis)

        # intensity preprocessing
        self.type_choice_toggle = hp.make_toggle(
            self,
            "Brightfield",
            "Fluorescence",
            tooltip="Image type. This determines how certain preprocessing steps are applied.",
            func=self.on_update_model,
        )
        self.equalize_check = hp.make_checkbox(
            self, "", tooltip="Equalize histogram enhancement", func=self.on_update_model
        )
        self.contrast_check = hp.make_checkbox(self, "", tooltip="Contrast enhancement", func=self.on_update_model)
        self.background_toggle = hp.make_toggle(
            self,
            "None",
            "Sharp",
            "Smooth",
            "Blackhat",
            "Tophat",
            "Bilateral",
            tooltip="Background subtraction to increase contrast of the image.",
            func=self.on_update_model,
        )
        self.invert_check = hp.make_checkbox(self, "", tooltip="Invert intensity", func=self.on_update_model)
        self.clip_spin = hp.make_double_spin_box(
            self,
            minimum=0,
            maximum=100,
            step_size=0.1,
            n_decimals=2,
            value=0,
            special_value="Off",
            tooltip="Upper intensity percentile used when converting the image to 8-bit, e.g. 99.5.<br>Brighter pixels"
            " (debris, saturated spots) are clipped so they don't compress the tissue into a few grey levels."
            "<br>Off uses the image minimum and maximum.<br>Has no effect on RGB images (e.g. H&E or PAS), which"
            " are converted to greyscale instead.",
            func=self.on_update_model,
        )
        self.auto_clip = hp.make_qta_btn(
            self,
            "magic",
            tooltip="Estimate the upper intensity percentile to use for clipping.",
            func=self.on_auto_clip,
            size_preset="normal",
            standout=True,
        )

        self.channel_table = QtCheckableTableView(
            self, config=self.TABLE_CONFIG, enable_all_check=True, sortable=True, double_click_to_check=True
        )
        self.channel_table.setCornerButtonEnabled(False)
        hp.set_font(self.channel_table)
        self.channel_table.setup_model(
            self.TABLE_CONFIG.header, self.TABLE_CONFIG.no_sort_columns, self.TABLE_CONFIG.hidden_columns
        )
        self.table_proxy = MultiColumnSingleValueProxyModel(self)
        self.table_proxy.setSourceModel(self.channel_table.model())
        self.channel_table.model().table_proxy = self.table_proxy
        self.channel_table.setModel(self.table_proxy)

        self.filter_by_channel = hp.make_line_edit(
            self,
            placeholder="Type in channel name...",
            func_changed=lambda text, col=self.TABLE_CONFIG.channel_name: self.table_proxy.setFilterByColumn(text, col),
        )

        self.channel_table.evt_checked.connect(self.on_update_model)

        # spatial preprocessing
        self.flip_choices_toggle = hp.make_toggle(
            self,
            "None",
            "Horizontal",
            "Vertical",
            tooltip="Horizontal or vertical image flip.",
            func=self.on_update_transform_model,
        )
        self.translate_x = hp.make_int_spin_box(
            self,
            value=0,
            minimum=-100_000,
            maximum=100_000,
            step_size=10,
            suffix="µm",
            tooltip="Translate X",
            func=self.on_update_transform_model,
        )
        self.translate_left = hp.make_qta_btn(
            self,
            "arrow_left",
            tooltip="Add 500um from current value (it might not be left!)\nRight-click will add 1500um",
            func=partial(self.on_translate_x, value=500),
            func_menu=lambda _: self.on_translate_x(value=1500),
            size_preset="normal",
            standout=True,
        )
        self.translate_right = hp.make_qta_btn(
            self,
            "arrow_right",
            tooltip="Subtract 500um to the current value (it might not be right!) \nRight-click will subtract 1500um",
            func=partial(self.on_translate_x, value=-500),
            func_menu=lambda _: self.on_translate_x(value=-1500),
            size_preset="normal",
            standout=True,
        )
        self.translate_y = hp.make_int_spin_box(
            self,
            value=0,
            minimum=-100_000,
            maximum=100_000,
            step_size=10,
            suffix="µm",
            tooltip="Translate Y",
            func=self.on_update_transform_model,
        )
        self.translate_up = hp.make_qta_btn(
            self,
            "arrow_up",
            tooltip="Add 500um from current value (it might not be up!)\nRight-click will add 1500um)",
            func=partial(self.on_translate_y, value=500),
            func_menu=lambda _: self.on_translate_y(value=1500),
            size_preset="normal",
            standout=True,
        )
        self.translate_down = hp.make_qta_btn(
            self,
            "arrow_down",
            tooltip="Subtract 500um to the current value (it might not be down!)\nRight-click will subtract 1500um",
            func=partial(self.on_translate_y, value=-500),
            func_menu=lambda _: self.on_translate_y(value=-1500),
            size_preset="normal",
            standout=True,
        )
        self.rotate_bck = hp.make_qta_btn(
            self,
            "rotate_left",
            tooltip="Subtract 15 degrees from the counter-clockwise rotation.\nRight-click will subtract 90 degrees.",
            func=partial(self.on_rotate, value=-15),
            func_menu=lambda _: self.on_rotate(value=-90),
            size_preset="normal",
            standout=True,
        )
        self.rotate_fwd = hp.make_qta_btn(
            self,
            "rotate_right",
            tooltip="Add 15 degrees to the counter-clockwise rotation.\nRight-click will add 90 degrees.",
            func=partial(self.on_rotate, value=15),
            func_menu=lambda _: self.on_rotate(value=90),
            size_preset="normal",
            standout=True,
        )
        self.rotate_spin = hp.make_double_spin_box(
            self,
            value=0,
            minimum=-360,
            maximum=360,
            step_size=1,
            suffix="°",
            tooltip="Rotate (counter-clockwise)",
            func=self.on_update_transform_model,
        )
        self.downsample_spin = hp.make_int_spin_box(
            self, default=1, minimum=1, maximum=10, tooltip="Downsample", func=self.on_update_transform_model
        )
        self.auto_translate_btn = hp.make_qta_btn(
            self,
            "magic",
            tooltip="Estimate translation to overlap this image with another loaded image.",
            func=self.on_auto_translate,
            size_preset="normal",
            standout=True,
        )

        self.preview_check = hp.make_checkbox(self, "", func=self.on_preview_preprocessing, value=True)
        self.apply_btn = hp.make_btn(self, "Apply", func=self.on_accept)
        self.cancel_btn = hp.make_btn(self, "Cancel", func=self.on_close)

        close_btn, title_layout = self._make_close_handle("Preprocessing")
        # route the title-bar close button through `on_close` so that changes are confirmed and reverted
        close_btn.clicked.disconnect()
        close_btn.clicked.connect(self.on_close)
        color_icon = hp.make_swatch(self, self.color, tooltip="Color of the modality (for reference only).")
        color_icon.setEnabled(False)
        title_layout.insertWidget(0, color_icon)

        layout = hp.make_form_layout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(6)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        layout.addRow(title_layout)
        layout.addRow(
            hp.make_label(
                self,
                "Preprocessing will be applied to the image before registration. You want images that look most"
                " alike to each other as it will improve registration.<br><b>Note</b> If you are using spatial"
                " transformations, make sure images are not cropped.",
                wrap=True,
            )
        )
        layout.addRow(hp.make_h_line_with_text("Defaults", self))
        layout.addRow(button_layout_1)
        layout.addRow(button_layout_2)
        if self.valis:
            layout.addRow(hp.make_h_line_with_text("Valis", self))
        method_label = hp.make_label(self, "Method")
        method_label.setHidden(not self.valis)
        layout.addRow(method_label, self.method)
        layout.addRow(hp.make_h_line(self))
        layout.addRow("Preview", self.preview_check)
        layout.addRow(hp.make_h_line_with_text("Intensity", self))
        layout.addRow("Image type", self.type_choice_toggle)
        layout.addRow("Histogram equalization", self.equalize_check)
        layout.addRow("Contrast enhancement", self.contrast_check)
        layout.addRow(
            "Clip intensity (percentile)", hp.make_h_layout(self.clip_spin, self.auto_clip, stretch_id=(0,), spacing=1)
        )
        layout.addRow("Background subtraction", self.background_toggle)
        layout.addRow("Invert intensity", self.invert_check)
        layout.addRow(self.channel_table)
        layout.addRow(hp.make_h_layout(self.filter_by_channel, stretch_id=(0,), spacing=1))
        layout.addRow(hp.make_h_line_with_text("Spatial", self))
        layout.addRow("Flip", self.flip_choices_toggle)
        layout.addRow(
            "Translate (x)",
            hp.make_h_layout(
                hp.make_warning_label(
                    self,
                    "Setting this value is not fully supported yet.<br>Aim to move your image to the <b>top left!</b>",
                    size_preset="small",
                ),
                self.translate_x,
                self.translate_left,
                self.translate_right,
                self.auto_translate_btn,
                stretch_id=(1,),
                margin=0,
                spacing=0,
            ),
        )
        layout.addRow(
            "Translate (y)",
            hp.make_h_layout(
                hp.make_warning_label(
                    self,
                    "Setting this value is not fully supported yet.<br>Aim to move your images to the <b>top left!</b>",
                    size_preset="small",
                ),
                self.translate_y,
                self.translate_up,
                self.translate_down,
                stretch_id=(1,),
                margin=0,
                spacing=0,
            ),
        )
        layout.addRow(
            "Rotate (counter-clockwise)",
            hp.make_h_layout(self.rotate_spin, self.rotate_bck, self.rotate_fwd, spacing=1, margin=0, stretch_id=(0,)),
        )
        layout.addRow("Downsample", self.downsample_spin)
        layout.addRow(
            hp.make_h_layout(
                self.apply_btn,
                self.cancel_btn,
                spacing=2,
            )
        )
        return layout

"""Linked orthogonal views and a bounded 3D preview of serial volumes."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import qtextra.helpers as hp
from image2image_io.volume import Volume, open_volume
from napari.layers import Labels
from qtextraplot._napari.image.wrapper import NapariImageView
from qtpy.QtCore import QTimer
from qtpy.QtGui import QShowEvent
from qtpy.QtWidgets import QGridLayout, QVBoxLayout, QWidget
from superqt.utils import create_worker

PreviewResult = tuple[np.ndarray, tuple[float, ...], tuple[float, float]]
# work to run in the background, what shows its result, and whether that result is still wanted
PreviewJob = tuple[Callable[[], Any], Callable[[Any], None], Callable[[], bool]]


class SerialVolumeWidget(QWidget):
    """Explore calibrated slices without materializing the full volume."""

    PREVIEW_BYTES = 64 * 1024 * 1024

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.volume: Volume | None = None
        self.labels: Volume | None = None
        self._syncing = False
        self._generation = 0
        self._workers: list[Any] = []
        self._pending_preview: PreviewJob | None = None
        self._preview_strides = (1, 1, 1)
        layout = QVBoxLayout(self)
        self.channel = hp.make_combobox(self, func_index=self.show_channel)
        self.coordinates = hp.make_label(self, "Open a reconstructed volume to inspect its physical coordinates.")
        self.preview_label = hp.make_label(self, "Downsampled 3D preview (maximum 64 MiB)")
        self.labels_btn = hp.make_btn(
            self,
            "Open labels...",
            tooltip="Overlay a label volume with the same shape, spacing and origin as the open volume.",
            func=self.choose_labels,
        )
        self.labels_btn.setEnabled(False)
        layout.addLayout(
            hp.make_h_layout(
                hp.make_btn(self, "Open volume...", func=self.choose_volume), self.labels_btn, self.channel
            )
        )
        self.labels_visible = hp.make_checkbox(self, "Show labels", value=True, func=self.on_labels_changed)
        self.labels_opacity = hp.make_slider_with_text(self, value=60, func=self.on_labels_changed)
        self.labels_controls = QWidget(self)
        hp.make_h_layout(
            self.labels_visible,
            hp.make_label(self, "Label opacity (%)"),
            self.labels_opacity,
            margin=0,
            parent=self.labels_controls,
        )
        self.labels_controls.setEnabled(False)
        layout.addWidget(self.labels_controls)
        self.contrast = [
            hp.make_double_spin_box(self, minimum=-1e30, maximum=1e30, n_decimals=4, func=self.on_contrast_changed)
            for _ in range(2)
        ]
        layout.addLayout(hp.make_h_layout(hp.make_label(self, "Display contrast min / max"), *self.contrast))
        layout.addWidget(self.coordinates)
        grid = QGridLayout()
        self.views = []
        for index, (name, order) in enumerate((("XY", (0, 1, 2)), ("XZ", (1, 0, 2)), ("YZ", (2, 0, 1)))):
            panel = QWidget(self)
            box = QVBoxLayout(panel)
            box.addWidget(hp.make_label(panel, name))
            view = NapariImageView(panel, add_toolbars=False, disable_new_layers=True, allow_crosshair=False)
            box.addWidget(view.widget)
            view.viewer.dims.events.current_step.connect(partial(self.sync_position, index))
            view.viewer.mouse_drag_callbacks.append(partial(self._click_position, index))
            self.views.append((view, order))
            grid.addWidget(panel, index // 2, index % 2)
        preview_panel = QWidget(self)
        box = QVBoxLayout(preview_panel)
        box.addWidget(self.preview_label)
        self.preview = NapariImageView(
            preview_panel, add_toolbars=False, disable_new_layers=True, allow_crosshair=False
        )
        box.addWidget(self.preview.widget)
        grid.addWidget(preview_panel, 1, 1)
        layout.addLayout(grid)

    def showEvent(self, event: QShowEvent) -> None:
        """Fit slice views once their visible canvas dimensions are known."""
        super().showEvent(event)
        QTimer.singleShot(0, self._fit_slices)

    def _fit_slices(self) -> None:
        if self.volume is not None:
            for view, _order in self.views:
                view.viewer.reset_view()

    def choose_volume(self) -> None:
        """Select an existing OME-Zarr store."""
        path = hp.get_directory(self, "Open OME-Zarr volume")
        if path:
            try:
                self.open(path)
            except (OSError, ValueError, KeyError) as exc:
                hp.warn_pretty(self, str(exc))

    def open(self, path: str | Path) -> None:
        """Open a completed volume and display its first channel, removing any label overlay."""
        self.volume = open_volume(path)
        self.clear_labels()
        self.labels_btn.setEnabled(True)
        with hp.qt_signals_blocked(self.channel):
            self.channel.clear()
            self.channel.addItems(self.volume.channel_names)
            if self.volume.provenance.get("rgb"):
                self.channel.addItem("RGB composite")
                self.channel.setCurrentIndex(len(self.volume.channel_names))
        self.show_channel(self.channel.currentIndex())

    def choose_labels(self) -> None:
        """Select a label volume to overlay on the open volume."""
        path = hp.get_directory(self, "Open OME-Zarr label volume")
        if path:
            try:
                self.open_labels(path)
            except (OSError, ValueError, KeyError) as exc:
                hp.warn_pretty(self, str(exc))

    def open_labels(self, path: str | Path) -> None:
        """Overlay the label ids in the first channel of a volume on the open intensity volume.

        Label 0 is background. Only full-resolution labels are read, because stored pyramid levels are averaged.

        Parameters
        ----------
        path : str or Path
            Volume of an unsigned integer type with the same ZYX shape, spacing and origin as the open volume.

        Raises
        ------
        ValueError
            If no volume is open or the labels do not match it. The widget is left unchanged.
        """
        volume = self.volume
        if volume is None:
            raise ValueError("Open an intensity volume before its labels.")
        labels = open_volume(path)
        if labels.levels[0].dtype.kind != "u":
            raise ValueError(f"Labels must be unsigned integers, not {labels.levels[0].dtype}.")
        shape, expected = labels.levels[0].shape[1:], volume.levels[0].shape[1:]
        if shape != expected:
            raise ValueError(f"The labels have ZYX shape {shape}, but the open volume has {expected}.")
        if not np.allclose(labels.spacing, volume.spacing, rtol=1e-5, atol=0):
            raise ValueError(
                f"The labels have ZYX spacing {labels.spacing} um, but the open volume has {volume.spacing}."
            )
        if np.any(np.abs(np.subtract(labels.origin, volume.origin)) > 1e-3 * np.array(volume.spacing)):
            raise ValueError(f"The labels have ZYX origin {labels.origin} um, but the open volume has {volume.origin}.")
        self.clear_labels()
        self.labels = labels
        self.labels_controls.setEnabled(True)
        self._add_slice_labels()
        # Without an image the preview is still loading, and shows the labels once it is done.
        if self.preview.viewer.layers:
            self._queue_label_preview()

    def clear_labels(self) -> None:
        """Remove the label overlay, if there is one."""
        self.labels = None
        self.labels_controls.setEnabled(False)
        for view in self._all_views():
            for layer in [layer for layer in view.viewer.layers if isinstance(layer, Labels)]:
                view.viewer.layers.remove(layer)

    def on_labels_changed(self, _value: Any = None) -> None:
        """Apply the visibility and opacity of the label overlay to every view."""
        for view in self._all_views():
            for layer in view.viewer.layers:
                if isinstance(layer, Labels):
                    layer.visible = self.labels_visible.isChecked()
                    layer.opacity = self.labels_opacity.value() / 100

    def _all_views(self) -> list[NapariImageView]:
        return [*(view for view, _order in self.views), self.preview]

    def _add_labels(self, view: NapariImageView, data: Any, scale: tuple[float, ...], multiscale: bool = False) -> None:
        layer = view.viewer.add_labels(
            data,
            multiscale=multiscale,
            scale=scale,
            translate=self.volume.origin,
            units=("um", "um", "um"),
            name="Labels",
            visible=self.labels_visible.isChecked(),
            opacity=self.labels_opacity.value() / 100,
        )
        layer.editable = False

    def _add_slice_labels(self) -> None:
        """Overlay lazy labels, strided to the grid of each pyramid level of the open volume."""
        data = self.labels.levels[0][0]
        arrays = [data[:, :: 2**level, :: 2**level] for level in range(len(self.volume.levels))]
        syncing, self._syncing = self._syncing, True
        try:
            for view, _order in self.views:
                multiscale = len(arrays) > 1
                self._add_labels(view, arrays if multiscale else arrays[0], self.volume.spacing, multiscale)
        finally:
            self._syncing = syncing

    def _queue_label_preview(self) -> None:
        """Load labels on the grid of the shown preview, strided further only if they exceed its memory limit."""
        labels, generation, strides = self.labels, self._generation, list(self._preview_strides)
        spacing = self.volume.spacing

        def load_labels() -> tuple[np.ndarray, tuple[float, ...]]:
            data = labels.levels[0][0][tuple(slice(None, None, stride) for stride in strides)]
            while data.nbytes > self.PREVIEW_BYTES:
                axis = int(np.argmax(data.shape))
                data = data[tuple(slice(None, None, 2 if i == axis else 1) for i in range(3))]
                strides[axis] *= 2
            return data.compute(), tuple(s * stride for s, stride in zip(spacing, strides, strict=True))

        self._pending_preview = (
            load_labels,
            lambda result: self._add_labels(self.preview, *result),
            lambda: generation == self._generation and labels is self.labels,
        )
        self._start_preview()

    def show_channel(self, index: int) -> None:
        """Share lazy image arrays between orthogonal views and refresh the preview."""
        if self.volume is None or index < 0:
            return
        self._generation += 1
        generation = self._generation
        volume = self.volume
        rgb = index == len(volume.channel_names)
        arrays = [da.moveaxis(level, 0, -1) if rgb else level[index] for level in volume.levels]
        dtype = arrays[0].dtype
        limits = (float(np.iinfo(dtype).min), float(np.iinfo(dtype).max)) if dtype.kind in "ui" else (0.0, 1.0)
        self._syncing = True
        try:
            for view, order in self.views:
                view.viewer.layers.clear()
                layer = view.viewer.add_image(
                    arrays if len(arrays) > 1 else arrays[0],
                    rgb=rgb,
                    multiscale=len(arrays) > 1,
                    scale=volume.spacing,
                    translate=volume.origin,
                    units=("um", "um", "um"),
                    name=self.channel.currentText(),
                    contrast_limits=limits,
                )
                layer.events.contrast_limits.connect(partial(self._sync_contrast, layer))
                view.viewer.dims.order = order
                view.viewer.dims.axis_labels = ("Z", "Y", "X")
                view.viewer.dims.set_current_step((0, 1, 2), tuple(size // 2 for size in arrays[0].shape[:3]))
            if self.labels is not None:
                self._add_slice_labels()
        finally:
            self._syncing = False
        self.sync_position(0)
        self.preview.viewer.layers.clear()
        self.preview_label.setText("Loading downsampled 3D preview (maximum 64 MiB)...")

        def load_preview() -> PreviewResult:
            level = len(arrays) - 1
            data = arrays[level]
            strides = [1, 1, 1]
            while int(np.prod(data.shape)) * data.dtype.itemsize > self.PREVIEW_BYTES:
                axis = int(np.argmax(data.shape[:3]))
                slices = [slice(None)] * data.ndim
                slices[axis] = slice(None, None, 2)
                data = data[tuple(slices)]
                strides[axis] *= 2
            pixels = data.compute()
            # XY levels preserve Z spacing; additional striding is preview-only.
            scale = tuple(
                s * stride * (1 if axis == 0 else 2**level)
                for axis, (s, stride) in enumerate(zip(volume.spacing, strides, strict=False))
            )
            sample = pixels.reshape(-1)[:: max(1, pixels.size // 100_000)]
            finite = sample[np.isfinite(sample)]
            low, high = np.percentile(finite, [1, 99]) if finite.size else (0.0, 1.0)
            return pixels, scale, (float(low), float(high) if high > low else float(low) + 1.0)

        self._pending_preview = (
            load_preview,
            partial(self._show_preview, generation, rgb),
            lambda: generation == self._generation,
        )
        self._start_preview()

    def _start_preview(self) -> None:
        if self._workers or self._pending_preview is None:
            return
        load, show, is_current = self._pending_preview
        self._pending_preview = None
        worker = create_worker(load)
        worker.returned.connect(lambda result: show(result) if is_current() else None)
        worker.errored.connect(
            lambda exc: self.preview_label.setText(f"Preview failed: {exc}") if is_current() else None
        )
        worker.finished.connect(partial(self._preview_finished, worker))
        self._workers.append(worker)
        worker.start()

    def _preview_finished(self, worker: Any) -> None:
        self._workers.remove(worker)
        self._start_preview()

    def _show_preview(self, generation: int, rgb: bool, result: PreviewResult) -> None:
        if generation != self._generation or self.volume is None:
            return
        pixels, scale, limits = result
        layer = self.preview.viewer.add_image(
            pixels,
            rgb=rgb,
            scale=scale,
            translate=self.volume.origin,
            contrast_limits=limits,
            name="Downsampled preview",
            units=("um", "um", "um"),
        )
        self.preview.viewer.dims.ndisplay = 3
        self.preview.viewer.reset_view()
        self.preview.viewer.scene.camera.angles = (25, 35, 30)
        self.preview_label.setText(f"Downsampled 3D preview: {pixels.shape[:3]} ZYX, {pixels.nbytes / 1024**2:.1f} MiB")
        self._sync_contrast(layer)
        # The spacing of the preview is a whole number of source voxels along each axis.
        self._preview_strides = tuple(round(s / v) for s, v in zip(scale, self.volume.spacing, strict=True))
        if self.labels is not None:
            self._queue_label_preview()

    def _sync_contrast(self, layer: Any, _event: Any = None) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            for control, value in zip(self.contrast, layer.contrast_limits, strict=True):
                with hp.qt_signals_blocked(control):
                    control.setValue(value)
            for view in self._all_views():
                for other in view.viewer.layers:
                    if not isinstance(other, Labels):
                        other.contrast_limits = layer.contrast_limits
        finally:
            self._syncing = False

    def on_contrast_changed(self, _value: float) -> None:
        """Apply shared display limits without changing stored intensities."""
        if self._syncing or self.volume is None:
            return
        limits = tuple(control.value() for control in self.contrast)
        if limits[0] < limits[1] and self.views[0][0].viewer.layers:
            self.views[0][0].viewer.layers[0].contrast_limits = limits

    def _click_position(self, index: int, viewer: Any, event: Any) -> None:
        if self.volume is None or event.type != "mouse_press":
            return
        coordinates = tuple(
            round((p - o) / s)
            for p, o, s in zip(event.position[-3:], self.volume.origin, self.volume.spacing, strict=False)
        )
        viewer.dims.set_current_step((0, 1, 2), coordinates)
        self.sync_position(index)

    def sync_position(self, index: int, _event: Any = None) -> None:
        """Synchronize physical slice positions across XY, XZ and YZ views."""
        if self._syncing or self.volume is None:
            return
        self._syncing = True
        try:
            step = self.views[index][0].viewer.dims.current_step
            for view, _order in self.views:
                view.viewer.dims.set_current_step((0, 1, 2), step)
            physical = [o + s * i for o, s, i in zip(self.volume.origin, self.volume.spacing, step, strict=False)]
            present = self.volume.present[min(max(step[0], 0), len(self.volume.present) - 1)]
            self.coordinates.setText(
                f"Z {physical[0]:.3f} um | Y {physical[1]:.3f} um | X {physical[2]:.3f} um"
                + (" | Missing/excluded section" if not present else "")
            )
        finally:
            self._syncing = False

    def dispose(self) -> None:
        """Discard pending previews and release the embedded viewers."""
        self._generation += 1
        self._syncing = True
        self.volume = None
        self.labels = None
        self._pending_preview = None
        for worker in self._workers:
            worker.quit()
        for view in self._all_views():
            view.viewer.layers.clear()
            view.widget.close()

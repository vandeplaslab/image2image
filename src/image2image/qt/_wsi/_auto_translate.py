"""Estimate the translation of several modalities to a single reference modality."""

from __future__ import annotations

import typing as ty
from copy import deepcopy

from loguru import logger
from qtextra import helpers as hp
from qtextra.widgets.qt_dialog import QtDialog
from qtextra.widgets.qt_progress_report import ProgressReportStep, ProgressStepStatus, QtProgressReport
from qtpy.QtCore import Signal
from qtpy.QtGui import QCloseEvent, QShowEvent
from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget
from superqt.utils import GeneratorWorker, create_worker

if ty.TYPE_CHECKING:
    from collections.abc import Generator

    from image2image_reg.models import Modality
    from qtextra.widgets.qt_select_one import QtScrollablePickOption

EstimateResult = tuple[float, float] | Exception | None


def make_reference_picker(
    parent: QWidget | None, names: list[str], preselected: str | None = None
) -> QtScrollablePickOption:
    """Make a picker for the reference modality.

    The ``preselected`` modality, when given, is listed first, labelled as the reference and made the default button.
    """
    from qtextra.widgets.qt_select_one import QtScrollablePickOption

    names = sorted(names, key=lambda name: name != preselected)
    dialog = QtScrollablePickOption(
        parent,
        "Select the reference image. All other unlocked images will be translated to overlap it.",
        options={f"{name} (reference)" if name == preselected else name: name for name in names},
        orientation="vertical",
    )
    if preselected in names:
        for btn in dialog.findChildren(QPushButton):
            if dialog.responses.get(btn.text()) == preselected:
                btn.setDefault(True)
                btn.setFocus()
    return dialog


def iter_translation_estimates(
    modalities: list[Modality], reference: Modality
) -> Generator[tuple[int, ProgressStepStatus, EstimateResult], None, None]:
    """Estimate the translation of each modality to ``reference``, one after another.

    Yields ``(index, IN_PROGRESS, None)`` before each estimate, then either ``(index, COMPLETE, (x, y))`` or
    ``(index, FAILED, exception)``. A failure does not stop the remaining estimates.
    """
    from image2image_reg.elastix.auto_translate import estimate_translation

    for index, modality in enumerate(modalities):
        yield index, ProgressStepStatus.IN_PROGRESS, None
        try:
            translation = estimate_translation(
                modality, reference, deepcopy(modality.preprocessing), deepcopy(reference.preprocessing)
            )
        except Exception as exc:  # noqa: BLE001 - one failed image must not stop the batch
            logger.exception(f"Auto-translation of '{modality.name}' to '{reference.name}' failed: {exc}")
            yield index, ProgressStepStatus.FAILED, exc
        else:
            yield index, ProgressStepStatus.COMPLETE, translation


class AutoTranslateDialog(QtDialog):
    """Modal dialog that estimates translations to a reference and reports progress per modality."""

    # modality name, translate x, translate y
    evt_translation = Signal(str, float, float)

    def __init__(
        self,
        parent: QWidget | None,
        reference: Modality,
        modalities: list[Modality],
        skipped: list[str] | None = None,
    ) -> None:
        self.reference = reference
        self.modalities = modalities
        self.skipped = skipped or []
        self.failed: dict[str, str] = {}
        self.n_completed = 0
        self._cancelled = False
        self._worker: GeneratorWorker | None = None
        self._fitted = False
        super().__init__(parent, title="Estimate translation")
        self.setModal(True)
        self.setMinimumWidth(450)

    @property
    def is_running(self) -> bool:
        """Whether estimates are still running."""
        return self._worker is not None

    def start(self) -> None:
        """Start estimating translations in a background thread."""
        if self._worker is not None:
            return
        self._worker = create_worker(
            iter_translation_estimates,
            self.modalities,
            self.reference,
            _start_thread=True,
            _connect={"yielded": self._on_yield, "finished": self._on_finished},
        )

    def on_cancel(self) -> None:
        """Stop after the current estimate, or close the dialog once finished."""
        if self._worker is None:
            self.accept()
            return
        self._cancelled = True
        self._worker.quit()
        self.cancel_btn.setText("Cancelling...")
        self.cancel_btn.setEnabled(False)

    def reject(self) -> None:
        """Cancel rather than close while estimates are running (e.g. on Escape)."""
        if self.is_running:
            self.on_cancel()
            return
        super().reject()

    def showEvent(self, event: QShowEvent) -> None:  # type: ignore[override]
        """Fit the dialog to the progress report on first show, so it only scrolls when it doesn't fit on the screen."""
        if not self._fitted:
            self._fitted = True
            hp.fit_window_to_scroll_area(self, self._scroll_area, padding=(0, 50))
        super().showEvent(event)

    def closeEvent(self, event: QCloseEvent | None = None) -> None:  # type: ignore[override]
        """Cancel rather than close while estimates are running."""
        if self.is_running:
            self.on_cancel()
            if event is not None:
                event.ignore()
            return
        super().closeEvent(event)

    def _set_step(self, index: int, status: ProgressStepStatus, subtitle: str, active: bool = False) -> None:
        steps = self.progress_report.get_steps()
        steps[index] = ProgressReportStep(title=steps[index].title, subtitle=subtitle, status=status, active=active)
        self.progress_report.set_steps(steps)

    def _on_yield(self, output: tuple[int, ProgressStepStatus, EstimateResult]) -> None:
        index, status, result = output
        name = self.modalities[index].name
        if status == ProgressStepStatus.IN_PROGRESS:
            self._set_step(index, status, "Estimating...", active=True)
        elif status == ProgressStepStatus.COMPLETE:
            translate_x, translate_y = result  # type: ignore[misc]
            self.n_completed += 1
            self._set_step(index, status, f"x={round(translate_x)}, y={round(translate_y)}")
            self.evt_translation.emit(name, translate_x, translate_y)
        else:
            self.failed[name] = str(result)
            self._set_step(index, status, str(result))

    def _on_finished(self) -> None:
        self._worker = None
        summary = f"Aligned {self.n_completed} of {len(self.modalities)} modalities to <b>{self.reference.name}</b>."
        if self.failed:
            summary += f" {len(self.failed)} failed."
        if self._cancelled:
            summary += " Cancelled."
        self.status_label.setText(summary)
        self.cancel_btn.setText("Close")
        self.cancel_btn.setEnabled(True)

    # noinspection PyAttributeOutsideInit
    def make_panel(self) -> QVBoxLayout:
        """Make panel."""
        text = f"Estimating translation of each modality to <b>{self.reference.name}</b>."
        if self.skipped:
            text += f"<br>Skipped (locked): {', '.join(self.skipped)}"
        self.status_label = hp.make_label(self, text, wrap=True)

        self.progress_report = QtProgressReport([ProgressReportStep(title=m.name) for m in self.modalities], self)
        scroll_widget, self._scroll_area = hp.make_scroll_area(self)
        hp.make_v_layout(self.progress_report, parent=scroll_widget, stretch_after=True)

        self.cancel_btn = hp.make_btn(self, "Cancel", func=self.on_cancel)
        return hp.make_v_layout(self.status_label, self._scroll_area, self.cancel_btn, stretch_id=(1,))

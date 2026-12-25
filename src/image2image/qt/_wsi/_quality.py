"""Dialog that shows the measured quality of the registrations of an elastix project."""

from __future__ import annotations

import typing as ty
from pathlib import Path

from koyo.typing import PathLike
from qtextra import helpers as hp
from qtextra.config import THEMES
from qtextra.utils.table_config import TableConfig
from qtextra.widgets.qt_dialog import QtDialog
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor, QFont
from qtpy.QtWidgets import QAbstractItemView, QTableWidgetItem, QVBoxLayout, QWidget

if ty.TYPE_CHECKING:
    from image2image_reg.elastix.quality import RegistrationQuality

STATUS_COLORS = {"pass": "success", "warn": "warning", "fail": "error"}


def format_measure(key: str, value: float | None, signed: bool = False) -> str:
    """Return a measure of a registration as text, with a precision that suits it."""
    if value is None:
        return ""
    sign = "+" if signed else ""
    if key == "folded_fraction":
        return f"{value:{sign}.2%}"
    if key == "tissue_iou":
        return f"{value:{sign}.2f}"
    return f"{value:{sign}.3f}"


class QualityDialog(QtDialog):
    """Table of the measured quality of each registration of an elastix project, which can be measured again."""

    # emitted when the user asks to measure the quality again
    evt_measure = Signal()
    # emitted when the dialog closes (it is deleted on close)
    evt_close = Signal()

    TABLE_CONFIG = (
        TableConfig()  # type: ignore[no-untyped-call]
        .add("Metric", "metric", "str", 0, sizing="contents")
        .add("Before", "before", "str", 0, sizing="contents")
        .add("After", "after", "str", 0, sizing="contents")
        .add("Change", "change", "str", 0, sizing="contents")
        .add("Verdict", "verdict", "str", 0, sizing="contents")
        .add("Interpretation", "interpretation", "str", 0, sizing="stretch")
    )

    def __init__(self, parent: QWidget | None, project_dir: PathLike):
        self.project_dir = Path(project_dir)
        super().__init__(parent, title=f"Registration quality: {self.project_dir.stem}")
        self.setMinimumSize(900, 450)
        self.refresh()

    def refresh(self) -> None:
        """Read the quality of the registrations from the project and show it."""
        from image2image_reg.workflows.elastix import ElastixReg

        results = ElastixReg.read_quality(self.project_dir)
        self.populate(results)

    def populate(self, results: list[tuple[str, str, RegistrationQuality | None]]) -> None:
        """Show one section per registration: its overall status, then a row per measure."""
        from image2image_reg.elastix.quality import describe_quality

        hp.clear_table(self.table)
        self.measure_btn.setEnabled(bool(results))
        if not results:
            self.info_label.setText("This project has not been registered yet, so there is nothing to show.")
            return
        n_missing = sum(quality is None for _, _, quality in results)
        text = "Measures of each registration, taken on thumbnails of the pre-processed images."
        if n_missing:
            text += f" <b>{n_missing}</b> registration(s) were made before the quality was measured: click Measure."
        self.info_label.setText(text)

        for source, target, quality in results:
            if quality is None:
                self._add_header(f"{source} » {target}: not measured", None)
                self._add_row(["", "", "", "", "", "Not measured yet: click Measure."])
                continue
            reasons = f" ({'; '.join(quality['reasons'])})" if quality["reasons"] else ""
            self._add_header(f"{source} » {target}: {quality['status']}{reasons}", quality["status"])
            for row in describe_quality(quality):
                change = format_measure(row["key"], row["change"], signed=True)
                if row["improved"] is not None:
                    change += " (better)" if row["improved"] else " (worse)"
                index = self._add_row(
                    [
                        row["name"],
                        format_measure(row["key"], row["before"]),
                        format_measure(row["key"], row["after"]),
                        change,
                        row["status"] or "n/a",
                        row["interpretation"],
                    ],
                    tooltips={0: row["description"], 5: row["interpretation"]},
                )
                self._color_status(index, self.TABLE_CONFIG.verdict, row["status"])

    def on_measure(self) -> None:
        """Ask to measure the quality again."""
        self.evt_measure.emit()

    def set_measuring(self, measuring: bool) -> None:
        """Show whether the quality is being measured."""
        self.measure_btn.setEnabled(not measuring)
        self.measure_btn.setText("Measuring..." if measuring else "Measure")

    def _add_header(self, text: str, status: str | None) -> None:
        """Add a row that spans the table with the registration and its overall status."""
        index = self._add_row([text])
        self.table.setSpan(index, 0, 1, self.table.columnCount())
        item = self.table.item(index, 0)
        font = QFont(item.font())
        font.setBold(True)
        item.setFont(font)
        item.setToolTip(text)
        self._color_status(index, 0, status)

    def _add_row(self, values: list[str], tooltips: dict[int, str] | None = None) -> int:
        """Add a row of read-only text and return its index."""
        index = self.table.rowCount()
        self.table.insertRow(index)
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if tooltips and column in tooltips:
                item.setToolTip(tooltips[column])
            self.table.setItem(index, column, item)
        return index

    def _color_status(self, index: int, column: int, status: str | None) -> None:
        """Color the text of a cell by the status it shows."""
        if status in STATUS_COLORS:
            self.table.item(index, column).setForeground(QColor(THEMES.get_theme_color(STATUS_COLORS[status])))

    # noinspection PyAttributeOutsideInit
    def make_panel(self) -> QVBoxLayout:
        """Make panel."""
        self.info_label = hp.make_label(self, "", wrap=True)
        self.table = hp.make_table(self, self.TABLE_CONFIG)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)

        self.measure_btn = hp.make_btn(
            self,
            "Measure",
            tooltip="Measure the quality of each registration again from its saved transforms. The images are"
            " pre-processed again (or read from the cache), but they are not registered again.",
            func=self.on_measure,
        )
        self.close_btn = hp.make_btn(self, "Close", func=self.close)
        return hp.make_v_layout(
            self.info_label,
            self.table,
            hp.make_h_layout(self.measure_btn, self.close_btn, stretch_before=True, spacing=2),
            stretch_id=(1,),
        )

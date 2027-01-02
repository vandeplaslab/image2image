"""Interactive independent registration validation and deformation analysis."""

from __future__ import annotations

import json
import re
from functools import partial
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any

import numpy as np
import qtextra.helpers as hp
from qtextra.config import THEMES
from qtextra.utils.table_config import TableConfig
from qtextra.widgets.qt_toolbar_mini import QtMiniToolbar
from qtextraplot._mpl.views import ViewMplLine
from qtextraplot._napari.image.wrapper import NapariImageView
from qtpy.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, Qt, QTimer, Signal
from qtpy.QtGui import QCloseEvent, QDropEvent, QImage, QKeySequence, QPixmap, QShortcut, QUndoCommand, QUndoStack
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QBoxLayout,
    QComboBox,
    QDialog,
    QFileDialog,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenuBar,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QWidget,
)
from superqt.utils import create_worker

import image2image.constants as constants
from image2image.config import SingleAppConfig
from image2image.enums import ELASTIX_PROJECT_SUFFIXES
from image2image.models.validation import (
    GRID_BYTES_PER_PIXEL,
    MAX_GRID_PIXELS,
    CandidateAnalysis,
    ImageGeometry,
    MaskCorrespondence,
    PairAnalysis,
    StudyAnalysis,
    StudyImage,
    ValidationAnalysis,
    ValidationCandidate,
    ValidationImage,
    ValidationLandmark,
    ValidationPair,
    ValidationSession,
    ValidationStudy,
    image_key,
    image_name,
)
from image2image.qt._dialog_base import Window
from image2image.qt._validate_trials import LocalizationTrials
from image2image.utils.validation import (
    AnalysisCancelled,
    ValidationTransform,
    adopt_validation_calibration,
    analysis_grid,
    analyze_validation_session,
    analyze_validation_study,
    direction_vectors,
    discover_validation_candidates,
    export_validation_landmarks,
    import_validation_landmarks,
    inspect_validation_image,
    landmark_errors,
    landmark_exclusions,
    landmark_warnings,
    landmarks_csv_reversed,
    load_validation_study,
    load_validation_transform,
    merge_landmarks,
    open_validation_reader,
    require_same_pair,
    sample_image,
    save_validation_study,
    validation_contrast_limits,
    validation_image_pyramid,
)
from image2image.utils.validation_auto import TemplateMatch, match_through_transform
from image2image.utils.validation_pairs import (
    STUDY_SETTINGS,
    ImageKey,
    PairStatus,
    add_study_pair,
    find_pair,
    has_evidence,
    is_analyzable,
    is_registered,
    pair_keys,
    pair_status,
    registered_moving_keys,
    reusable_points,
    set_image_geometry,
    study_image_labels,
    swap_session,
)
from image2image.utils.validation_report import (
    DIRECTION_SOURCES,
    comparison_rows,
    direction_colors,
    direction_text,
    direction_wheel,
    export_validation_study_report,
    localization_rows,
    normalize_image,
    plot_direction_bias,
)

IDENTITY = ValidationCandidate(id="aligned-images", name="Already aligned images", kind="aligned", path="")
LANDMARK_COLUMNS = ["Use", "ID", "X (fixed)", "Y (fixed)", "X (moving)", "Y (moving)", "Note", "Source", "Error (um)"]
PAIR_STATUS = {
    "registered": ("Registered", "Compared through an imported registration."),
    "aligned": ("Already aligned", "Compared directly in calibrated physical space, assuming the images are aligned."),
    "unregistered": (
        "No registration",
        "One of these images needs a registration to be aligned, but none is stored for this pair and direction.",
    ),
    "incomplete": ("No image pair", "Choose a fixed and a moving image, then use Add pair."),
}
RESULT_MODES = {
    "overlap": "Image overlap",
    "validation_errors": "Validation errors",
    "mask_disagreement": "Mask disagreement",
    "area_change": "Area change (log2)",
    "signed_jacobian": "Signed Jacobian",
    "nonpositive_jacobian": "Nonpositive Jacobian",
    "residual_shift": "Residual shift map",
    "residual_direction": "Residual direction map",
    "automatic_landmarks": "Automatic landmarks",
}
DEFORMATION_MODES = ("area_change", "signed_jacobian", "nonpositive_jacobian")
PAIR_TEXT_LENGTH = 40  # Longest pair name and state, in characters, that is sure to fit in the closed pair picker.
TAB_LAYOUT = {"spacing": 4, "margin": 4}  # Shared by every tab, so that their contents line up.


def format_xy(values: tuple[float, float]) -> str:
    """Format an XY pair for display, without the digits of binary rounding."""
    return f"{values[0]:.6g} x {values[1]:.6g}"


class SortableItem(QTableWidgetItem):
    """Table item sorted by a value, or by its text with numbers in counting order (section 2 before section 10)."""

    def __init__(self, text: str, value: Any = None) -> None:
        super().__init__(text)
        self.value = value

    def _key(self) -> Any:
        if self.value is not None:
            return self.value
        return [int(part) if part.isdecimal() else part for part in re.split(r"(\d+)", self.text().casefold())]

    def __lt__(self, other: SortableItem) -> bool:
        """Order items of one column, which all have a value or all have none."""
        return self._key() < other._key()


class WheelGuard(QObject):
    """Let the wheel scroll a page without changing the number boxes and drop-downs already on it."""

    def __init__(self, page: QWidget) -> None:
        super().__init__(page)
        for control in (*page.findChildren(QAbstractSpinBox), *page.findChildren(QComboBox)):
            control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            control.installEventFilter(self)

    def eventFilter(self, _watched: QObject, event: QEvent) -> bool:
        """Leave wheel events unaccepted, which makes Qt offer them to the parent widget."""
        if event.type() != QEvent.Type.Wheel:
            return False
        event.ignore()
        return True


class LandmarkCommand(QUndoCommand):
    """Undoable replacement of one pair's landmark list."""

    def __init__(
        self,
        window: ImageValidationWindow,
        pair_id: str,
        before: list[ValidationLandmark],
        after: list[ValidationLandmark],
        text: str,
        sync_layers: bool = True,
    ) -> None:
        super().__init__(text)
        self.window, self.pair_id = window, pair_id
        self.before = [point.model_copy() for point in before]
        self.after = [point.model_copy() for point in after]
        self._sync_layers = sync_layers

    def redo(self) -> None:
        """Apply the new landmarks; only the first application may skip layer synchronization."""
        self.window._apply_landmarks(self.pair_id, self.after, self._sync_layers)
        self._sync_layers = True

    def undo(self) -> None:
        """Restore the previous landmarks."""
        self.window._apply_landmarks(self.pair_id, self.before, True)


class ValidateConfig(SingleAppConfig):
    """Window preferences kept separate from registration app configuration."""

    USER_CONFIG_FILENAME = "config.validate.json"


class ImageValidationWindow(Window):
    """Compare frozen registrations using a separate set of validation annotations."""

    APP_NAME = "validate"
    progress_changed = Signal(int, str)

    def __init__(
        self,
        parent: QWidget | None = None,
        run_check_version: bool = True,
        project_dir: str | Path | None = None,
        **_kwargs: Any,
    ) -> None:
        self.CONFIG = ValidateConfig(_auto_load=True)
        self.study = ValidationStudy()
        self._pair_index = 0
        self.session = self.study.pairs[0].session
        # Images in the Fixed and Moving cards: those of the open pair, until others are chosen for a new pair.
        self._chosen: list[ImageKey | None] = [None, None]
        self.analysis: ValidationAnalysis | None = None
        self._results: dict[str, ValidationAnalysis] = {}
        self._failures: dict[str, str] = {}
        self._directories: dict[str, TemporaryDirectory] = {}
        self._readers: list[Any | None] = [None, None]
        self._view_keys: list[tuple | None] = [None, None]
        self._display_states: dict[tuple, dict[str, Any]] = {}
        self._camera_states: dict[str, list[tuple[Any, float]]] = {}
        self._selected_candidates: dict[str, str] = {}
        # Preferred choices, kept while a pair or registration does not offer them.
        self._result_mode = "overlap"
        self._direction_source = "independent"
        self._fit_result_view = False
        self._generation = 0
        self._updating = False
        self._syncing = False
        self._selecting_layer = False
        self._dirty = False
        self._closing = False
        self._pending_pair: tuple[float, float] | None = None
        self._adding_pair = False
        self._reuse: list[tuple[ValidationLandmark, tuple[float, float]]] = []
        self._reuse_index = 0
        self._workers: list[Any] = []
        self._cancel = Event()
        self._result_directory: TemporaryDirectory | None = None
        self._session_path: Path | None = None
        self._mask_readers: list[Any | None] = [None, None]
        self._transforms: dict[tuple, ValidationTransform] = {}
        self._transform_errors: dict[tuple, str] = {}
        self._transform_workers: list[Any] = []
        self._assist_workers: list[Any] = []
        self._detect_cancel = Event()
        self._suggestion: TemplateMatch | None = None
        self._assist_generation = 0
        self._accept_shortcuts = []
        self._trials = LocalizationTrials(self)
        super().__init__(
            parent, "image2image: Registration Validation and Deformation Analysis", run_check_version=run_check_version
        )
        self.resize(1550, 950)
        if project_dir:
            self._try(partial(self.open_path, project_dir))

    @staticmethod
    def _setup_config() -> None:
        """Use reader-local configuration for validation inputs."""

    def setup_events(self, state: bool = True) -> None:
        """Connect worker progress to the Qt thread."""
        if state:
            self.progress_changed.connect(self._show_progress)
            THEMES.evt_theme_changed.connect(self._apply_fonts)

    def _apply_fonts(self) -> None:
        """Use one readable theme-based body size for controls, messages, and viewer annotations."""
        size = max(11, THEMES.get_font_size())
        font = self.font()
        font.setPointSize(size)
        self.setFont(font)
        self.centralWidget().setStyleSheet(
            "QLabel, QAbstractButton, QComboBox, QLineEdit, QAbstractSpinBox, QAbstractItemView, "
            "QHeaderView, QHeaderView::section, QTabBar, QTabBar::tab, QGroupBox {"
            f"font-size: {size}pt;"
            "}"
        )
        self.menuBar().setStyleSheet(f"font-size: {size}pt;")
        self.statusBar().setStyleSheet(f"font-size: {size}pt;")
        for tabs in self.findChildren(QTabWidget):
            tabs.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
        for view in (*self.views, self.result_view):
            view.viewer.canvas.overlays.scale_bar.font_size = size
            view.viewer.canvas.overlays.text.font_size = size
        if "Validation error (um)" in self.result_view.viewer.layers:
            layer = self.result_view.viewer.layers["Validation error (um)"]
            layer.text.size = size
            layer.face_colorbar.font_size = size

    def dropEvent(self, event: QDropEvent) -> None:
        """Import local images, registrations, projects, or a saved validation study."""
        from image2image_io.readers import GEOJSON_EXTENSIONS, POINTS_EXTENSIONS, sanitize_read_path

        hp.update_property(self.centralWidget(), "drag", False)
        event.ignore()
        if not self.allow_drop or self._workers or self._closing:
            return
        urls = event.mimeData().urls()
        if not urls or any(not url.isLocalFile() for url in urls):
            return
        paths = [Path(url.toLocalFile()) for url in urls]
        registrations = [path for path in paths if path.name.endswith((".i2r.json", ".i2r.toml"))]
        studies = [path for path in paths if path.name.endswith(".i2validate.json")]
        projects = [path for path in paths if path.suffix.lower() in ELASTIX_PROJECT_SUFFIXES and path.is_dir()]
        if registrations or studies or projects:
            if registrations and len(paths) != 1:
                self._set_status("Drop only one fiducial registration file at a time.")
                return
            if studies and len(paths) != 1:
                self._set_status("Drop only one validation study at a time.")
                return
            if projects and len(projects) != len(paths):
                self._set_status("Drop registration projects separately from images and studies.")
                return
            if studies and not self._may_discard():
                return
            for path in paths:
                self._try(partial(self.open_path, path))
            event.acceptProposedAction()
            return
        if any(
            path.suffix.lower() in GEOJSON_EXTENSIONS + POINTS_EXTENSIONS
            or sanitize_read_path(path, raise_on_error=False) is None
            for path in paths
        ):
            self._set_status("Drop supported images, a fiducial registration, Elastix projects, or a validation study.")
            return
        self._try(partial(self._add_images, paths))
        event.acceptProposedAction()

    def _try(self, function: Any) -> Any:
        try:
            return function()
        except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
            self._set_status(str(exc))
            hp.warn_pretty(self, str(exc), "Validation input")
            return None

    @staticmethod
    def _table(parent: QWidget, headings: list[str], editable: bool = True) -> QTableWidget:
        config = TableConfig()
        for index, heading in enumerate(headings):
            config.add(heading, str(index), sizing="contents")
        table = hp.make_table(parent, config)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.horizontalHeader().setStretchLastSection(True)
        if not editable:
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        return table

    @staticmethod
    def _fit_names(table: QTableWidget, *columns: int) -> None:
        """Share the free width between filename columns, so that the other columns stay visible."""
        table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        table.setWordWrap(False)
        table.verticalHeader().hide()
        table.horizontalHeader().setStretchLastSection(False)
        for column in columns:
            table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)

    @staticmethod
    def _make_sortable(table: QTableWidget) -> None:
        """Sort a table by the column whose header is clicked, keeping the original order until then."""
        table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)

    def _add_table(self, layout: QBoxLayout, table: QTableWidget, empty: str, stretch: int = 0) -> QLabel:
        """Add a table that gives its place to a message, which is returned, while it has no rows."""
        label = self._message_label(table.parentWidget(), empty)
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        layout.addWidget(table, stretch)
        layout.addWidget(label, stretch)

        def update(*_args: Any) -> None:
            table.setVisible(table.rowCount() > 0)
            label.setVisible(table.rowCount() == 0)

        table.model().rowsInserted.connect(update)
        table.model().rowsRemoved.connect(update)
        update()
        return label

    @staticmethod
    def _set_choices(combo: QComboBox, choices: dict[str, str], selected: str) -> None:
        """Offer choices by key and show the selected one, or the first when it is not offered."""
        with hp.qt_signals_blocked(combo):
            if [combo.itemData(index) for index in range(combo.count())] != list(choices):
                combo.clear()
                for key, text in choices.items():
                    combo.addItem(text, key)
            combo.setCurrentIndex(max(combo.findData(selected), 0))

    @staticmethod
    def _set_message(label: QLabel, text: str, title: str = "") -> None:
        if not title:
            breaks = [(text.find(separator), separator) for separator in (". ", "\n") if separator in text]
            if breaks:
                index, separator = min(breaks)
                title, text = text[:index], text[index + len(separator) :]
            else:
                title, text = text, ""
        body = escape(text).replace("\n", "<br>")
        label.setText(f"<b>{escape(title)}</b>" + (f"<br>{body}" if body else ""))

    def _message_label(self, parent: QWidget, text: str) -> QLabel:
        label = hp.make_label(
            parent,
            wrap=True,
            selectable=True,
            text_format=Qt.TextFormat.RichText,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        self._set_message(label, text)
        return label

    def _set_status(self, text: str, title: str = "") -> None:
        """Show a message in the status bar, led by its title (which usually carries the outcome) when given."""
        self.statusbar.showMessage(f"{title}: {text}" if title else text)

    def _setup_ui(self) -> None:
        self.undo_stack = QUndoStack(self)
        widget = QWidget(self)
        layout = hp.make_v_layout(parent=widget)
        layout.addLayout(
            hp.make_h_layout(
                hp.make_btn(widget, "New study", func=self.new_session),
                hp.make_btn(widget, "Open study...", func=self.choose_session),
                hp.make_btn(widget, "Save study...", func=self.choose_save),
            )
        )
        layout.addWidget(hp.make_h_line(widget))
        self.tabs = QTabWidget(widget)
        self.tabs.addTab(self._make_inputs(), "Inputs")
        self.tabs.addTab(self._make_landmarks(), "Landmarks")
        self.tabs.addTab(self._make_masks(), "Region overlap (optional)")
        self.tabs.addTab(self._make_results(), "Analysis")
        self.tabs.setMinimumWidth(520)
        self.view_stack = QStackedWidget(widget)
        raw = QWidget(widget)
        raw_layout = hp.make_v_layout(parent=raw, spacing=1, margin=1)
        self.native_splitter = QSplitter(Qt.Orientation.Vertical, raw)
        raw_layout.addWidget(self.native_splitter)
        self.views: list[NapariImageView] = []
        self.coordinate_labels: list[QLabel] = []
        self.point_layers: list[Any] = []
        for index, name in enumerate(("Fixed", "Moving")):
            panel = QWidget(raw)
            box = hp.make_v_layout(parent=panel)
            coordinates = hp.make_label(panel, "X: -- um, Y: -- um")
            self.coordinate_labels.append(coordinates)
            box.addLayout(
                hp.make_h_layout(
                    hp.make_label(panel, f"{name} image - native physical coordinates (um)"),
                    coordinates,
                    stretch_id=0,
                )
            )
            view = NapariImageView(
                panel, add_toolbars=True, disable_new_layers=True, allow_crosshair=False, allow_extraction=False
            )
            view.viewer.canvas.overlays.scale_bar.visible = True
            view.widget.setAcceptDrops(False)
            box.addWidget(view.widget)
            view.viewer.mouse_drag_callbacks.append(partial(self._pair_click, index))
            view.viewer.scene.camera.events.zoom.connect(partial(self._sync_zoom, index))
            view.viewer.scene.camera.events.center.connect(partial(self._sync_zoom, index))
            view.viewer.layers.selection.events.active.connect(partial(self._select_native_layer, index))
            view.viewer.cursor.events.position.connect(partial(self._cursor_changed, index))
            self.views.append(view)
            self.native_splitter.addWidget(panel)
        self.view_stack.addWidget(raw)
        result_panel = QWidget(widget)
        result_layout = hp.make_v_layout(parent=result_panel)
        self.result_coordinates = hp.make_label(result_panel, "X: -- um, Y: -- um")
        result_layout.addWidget(self.result_coordinates)
        self.result_view = NapariImageView(
            result_panel, add_toolbars=True, disable_new_layers=True, allow_crosshair=False, allow_extraction=False
        )
        self.result_view.viewer.cursor.events.position.connect(partial(self._cursor_changed, None))
        self.result_view.viewer.canvas.overlays.scale_bar.visible = True
        self.result_view.widget.setAcceptDrops(False)
        self.validation_legend = hp.make_group_box(result_panel, "Independent landmark errors (um, moving frame)")
        self.validation_summary = self._message_label(self.validation_legend, "")
        self.error_labels = hp.make_checkbox(
            self.validation_legend, "Show landmark IDs and errors", value=True, func=self._error_labels_changed
        )
        hp.make_v_layout(
            self.validation_summary,
            hp.make_label(
                self.validation_legend,
                "Point color shows positional error in um; use the colorbar at the upper right of the image. "
                "Smaller errors mean closer agreement at those landmarks. "
                "Cyan arrows run from the observed moving point to the position predicted by the registration, "
                "at their actual physical length. The background is the native moving image for context. "
                "Errors are measured only at the landmarks; no accuracy is inferred between them and no "
                "universal pass/fail threshold is applied.",
                wrap=True,
            ),
            self.error_labels,
            parent=self.validation_legend,
            margin=6,
            spacing=3,
        )
        self.validation_legend.hide()
        result_layout.addWidget(self.validation_legend)
        self.direction_legend = hp.make_group_box(result_panel, "Residual direction (fixed frame)")
        wheel = (direction_wheel(72) * 255).astype(np.uint8)
        wheel_label = QLabel(self.direction_legend)
        wheel_label.setPixmap(
            QPixmap.fromImage(QImage(wheel.data, 72, 72, 72 * 4, QImage.Format.Format_RGBA8888).copy())
        )
        self.direction_legend_text = hp.make_label(self.direction_legend, "", wrap=True)
        hp.make_h_layout(
            wheel_label, self.direction_legend_text, parent=self.direction_legend, stretch_id=(1,), margin=6, spacing=6
        )
        self.direction_legend.hide()
        result_layout.addWidget(self.direction_legend)
        result_layout.addWidget(self.result_view.widget)
        self.view_stack.addWidget(result_panel)
        splitter = QSplitter(Qt.Orientation.Horizontal, widget)
        splitter.addWidget(self.view_stack)
        splitter.addWidget(self.tabs)
        splitter.setSizes([1000, 550])
        layout.addWidget(splitter, 1)
        # self.status = self._message_label(
        #     widget, "Load aligned images or import a registration, add evidence, then analyze."
        # )
        # layout.addWidget(self.status)
        self.setCentralWidget(widget)
        self._make_icon()
        self._make_statusbar()
        self.tutorial_btn.hide()
        menubar = QMenuBar(self)
        for menu in (self._make_tools_menu(), self._make_apps_menu(), self._make_help_menu()):
            menubar.addAction(menu.menuAction())
        self.setMenuBar(menubar)
        self.tabs.currentChanged.connect(self._tab_changed)
        self._make_shortcuts()
        self._update_result_visibility()
        self._apply_fonts()
        self._refresh_inputs()

    def _make_statusbar(self) -> None:
        """Make status bar."""
        super()._make_statusbar()
        self.synchronize_zoom = hp.make_checkbox(
            self,
            "Sync views",
            tooltip="Show corresponding locations in both images. With a registration selected, views are linked"
            " through it; otherwise through calibrated physical coordinates. Disable for independent navigation.",
            value=True,
            func=self._link_views_changed,
        )
        self.synchronize_zoom.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)

        self.statusbar.insertPermanentWidget(0, self.synchronize_zoom)
        self.statusbar.insertPermanentWidget(1, hp.make_v_line())

    def _make_shortcuts(self) -> None:
        for sequence, func in (
            (QKeySequence.StandardKey.Undo, self.undo_stack.undo),
            (QKeySequence.StandardKey.Redo, self.undo_stack.redo),
            (QKeySequence("Ctrl+Shift+Z"), self.undo_stack.redo),
            # route through the toolbar so the checked tool always reflects the active mode
            (QKeySequence("A"), lambda: self.add_btn.click()),
            (QKeySequence("1"), lambda: self.pan_btn.click()),
            (QKeySequence("2"), lambda: self.add_btn.click()),
            (QKeySequence("3"), lambda: self.edit_landmarks.click()),
        ):
            QShortcut(sequence, self, activated=func)
        # Enabled only while relevant, so editors keep Esc and Return otherwise.
        self._cancel_shortcut = QShortcut(QKeySequence("Esc"), self, activated=self.cancel_pair)
        self._accept_shortcuts = [
            QShortcut(QKeySequence(key), self, activated=self.accept_suggestion) for key in ("Return", "Enter")
        ]
        self._skip_shortcut = QShortcut(QKeySequence("S"), self, activated=self.skip_reused_point)
        self._skip_shortcut.setEnabled(False)
        self._cancel_shortcut.setEnabled(False)
        for shortcut in self._accept_shortcuts:
            shortcut.setEnabled(False)
        for sequence in (QKeySequence.StandardKey.Delete, QKeySequence("Backspace")):
            QShortcut(
                sequence, self.landmark_table, activated=self.delete_pair, context=Qt.ShortcutContext.WidgetShortcut
            )

    def _make_inputs(self) -> QWidget:
        widget, scroll = hp.make_scroll_area(self, horizontal=Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout = hp.make_v_layout(parent=widget, **TAB_LAYOUT)
        layout.addWidget(hp.make_h_line_with_text("Images", widget))
        self.edit_image_btn = hp.make_qta_btn(
            widget,
            "edit",
            tooltip="Update spacing and origin (um) of the selected image, in every pair using it.",
            size_preset="small",
            func=self.edit_image_geometry,
        )
        self.group_btn = hp.make_btn(
            widget,
            "Set group...",
            tooltip="Group the selected images, for example by slide, to sort and recognize them in the list.",
            func=self.choose_group,
        )
        self.remove_image_btn = hp.make_qta_btn(
            widget,
            "delete",
            tooltip="Remove the selected images from the study. Source files are preserved.",
            size_preset="small",
            func=self.remove_images,
        )
        self.load_btn = hp.make_btn(
            widget,
            "Load images...",
            tooltip="Load one or more images. Choose which of them to compare under Image pairs.",
            func=self.choose_images,
        )
        layout.addLayout(
            hp.make_h_layout(
                self.load_btn, self.group_btn, self.edit_image_btn, self.remove_image_btn, stretch_id=0, spacing=1
            )
        )
        layout.addLayout(
            hp.make_h_layout(
                hp.make_btn(
                    widget,
                    "Add fiducial registration (.i2r)...",
                    func=self.choose_register,
                    tooltip="Add a landmark registration saved by the Fiducials App, with its images and their pair.",
                ),
                hp.make_btn(
                    widget,
                    "Add image2image-reg project...",
                    func=self.choose_elastix,
                    tooltip="Add every registration path of a completed image2image-reg (Elastix) project, "
                    "with its images and their pairs.",
                ),
                spacing=1,
            )
        )
        self.image_table = self._table(widget, ["Image", "Group", "Spacing XY (um)", "Size XY (px)"], False)
        self.image_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_table.setMinimumHeight(130)
        self._fit_names(self.image_table, 0)
        self._make_sortable(self.image_table)
        self.image_table.itemSelectionChanged.connect(self._update_actions)
        self._add_table(layout, self.image_table, "No images yet. Load images, or drop them here.", 1)
        layout.addWidget(hp.make_h_line_with_text("Image pairs", widget))
        self.image_combos: list[QComboBox] = []
        self.image_labels: list[QLabel] = []
        self.channels: list[QComboBox] = []
        for index, name in enumerate(("Fixed", "Moving")):
            group = hp.make_group_box(widget, name, is_flat=False)
            combo = hp.make_combobox(
                group,
                tooltip=f"Choose the {name.lower()} image of a new pair, then use Add pair. An image can be fixed in "
                "one pair and moving in another.",
                func_index=partial(self._image_chosen, index),
            )
            combo.setPlaceholderText("No image")
            label = hp.make_label(group, "No image", wrap=True, selectable=True, text_format=Qt.TextFormat.PlainText)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            channel = hp.make_combobox(group, func_index=partial(self._channel_changed, index))
            self.image_combos.append(combo)
            self.image_labels.append(label)
            self.channels.append(channel)
            hp.make_v_layout(combo, label, channel, parent=group)
            layout.addWidget(group)
        self.add_pair_btn = hp.make_btn(
            widget,
            "Add pair",
            tooltip="List the images chosen above as a pair, and open it.",
            func=self.add_image_pair,
        )
        layout.addWidget(self.add_pair_btn)
        self.pair_table = self._table(widget, ["Moving", "Fixed", "Status", "Landmarks", "Analyzed"], False)
        self.pair_table.setMinimumHeight(180)
        self._fit_names(self.pair_table, 0, 1)
        self._make_sortable(self.pair_table)
        self.pair_table.itemSelectionChanged.connect(self._pair_row_selected)
        self.pair_message = self._add_table(layout, self.pair_table, "No image pairs yet.", 2)
        self.swap_btn = hp.make_btn(widget, "Swap fixed and moving", func=self.swap_pair)
        self.remove_pair_btn = hp.make_btn(
            widget,
            "Remove pair",
            tooltip="Remove the selected pair with its annotations and results. Its images stay in the study.",
            func=self.remove_image_pair,
        )
        layout.addLayout(hp.make_h_layout(self.swap_btn, self.remove_pair_btn, spacing=1))
        self.registration_combo = hp.make_combobox(
            widget, tooltip="Registration of the selected pair.", func_index=self._registration_selected
        )
        self.remove_registration_btn = hp.make_qta_btn(
            widget,
            "delete",
            tooltip="Remove this registration from the study. Its files are preserved.",
            size_preset="small",
            func=self.remove_candidate,
        )
        self.align_btn = hp.make_btn(
            widget,
            "Compare as aligned",
            tooltip="Compare this pair directly in calibrated physical space, although no registration is stored for "
            "it. Use this only if the images are already aligned.",
            func=self.compare_as_aligned,
        )
        layout.addLayout(
            hp.make_h_layout(
                hp.make_label(widget, "Registration"),
                self.registration_combo,
                self.remove_registration_btn,
                self.align_btn,
                stretch_id=1,
                spacing=1,
            )
        )
        self.evidence_label = self._message_label(widget, "")
        layout.addWidget(self.evidence_label)
        WheelGuard(widget)  # Scrolling past a drop-down must not open another pair.
        return scroll

    def _make_landmarks(self) -> QWidget:
        widget = QWidget(self)
        layout = hp.make_v_layout(parent=widget, **TAB_LAYOUT)
        self.units = hp.make_combobox(widget, ["px", "um"], func=self._units_changed)
        self.reuse_btn = hp.make_btn(
            widget,
            "Reuse points...",
            func=self.reuse_points,
            tooltip="Reuse points already placed on an image shared with another pair. "
            "Click only their counterparts in the other image.",
        )
        layout.addWidget(hp.make_h_line_with_text("Import landmarks"))
        layout.addLayout(
            hp.make_h_layout(
                hp.make_btn(widget, "Import CSV...", func=self.choose_landmarks),
                hp.make_btn(widget, "Export CSV...", func=self.choose_landmark_export),
                hp.make_label(widget, "CSV units"),
                self.units,
                self.reuse_btn,
                spacing=1,
                margin=1,
            )
        )

        # Automatic landmark detection controls
        sep = hp.make_h_line_with_text("Automatic landmarks")
        sep.setHelpText(constants.ASSIST_HELP)
        layout.addWidget(sep)
        self.assist_template = hp.make_double_spin_box(
            widget, minimum=0, maximum=1e5, value=0, n_decimals=1, suffix=" um", special_value="Auto"
        )
        self.assist_search = hp.make_double_spin_box(
            widget, minimum=0, maximum=1e5, value=0, n_decimals=1, suffix=" um", special_value="Auto"
        )
        self.detect_btn = hp.make_btn(
            widget,
            "Detect landmarks",
            func=self.detect_landmarks,
            tooltip="Find matching image features through the selected registration and add them to the table "
            "as automatic landmarks for review.",
        )
        self.detect_count = hp.make_int_spin_box(widget, minimum=1, maximum=1000, value=50, step_size=5)
        auto_layout = hp.make_form_layout(margin=1)
        auto_layout.addRow(hp.make_label(widget, "Template size"), self.assist_template)
        auto_layout.addRow(hp.make_label(widget, "Search radius"), self.assist_search)
        auto_layout.addRow(hp.make_label(widget, "Max detections"), self.detect_count)
        auto_layout.addRow(
            hp.make_h_layout(
                self.detect_btn,
                hp.make_btn(
                    widget, "Remove automatic", func=self.remove_automatic, tooltip="Delete every automatic landmark."
                ),
                stretch_id=(0, 1),
            )
        )
        layout.addLayout(auto_layout)

        # Manual landmark editing controls
        layout.addWidget(hp.make_h_line_with_text("Manual landmarks"))
        toolbar = QtMiniToolbar(self, Qt.Orientation.Horizontal, add_spacer=False, icon_size="normal")
        self.pan_btn = toolbar.add_qta_tool(
            "pan_zoom",
            self.cancel_pair,
            tooltip="Switch to zoom-only mode. Press <b>1</b> on your keyboard to activate...",
            checkable=True,
        )
        self.add_btn = toolbar.add_qta_tool(
            "add",
            self.begin_pair,
            tooltip="Add landmark to each image. Press <b>2</b> on your keyboard to activate...",
            checkable=True,
        )
        self.edit_landmarks = toolbar.add_qta_tool(
            "select_points",
            self._landmark_edit_mode,
            tooltip="Move landmark in either image. Press <b>3</b> on your keyboard to activate...",
            checkable=True,
        )
        hp.make_radio_btn_group(self, [self.pan_btn, self.add_btn, self.edit_landmarks])
        self.pan_btn.setChecked(True)
        # the tools are exclusive, so switching mode programmatically only unchecks the others; react to that here
        self.add_btn.toggled.connect(self._landmark_edit_mode)
        self.edit_landmarks.toggled.connect(self._landmark_edit_mode)
        toolbar.add_qta_tool(
            "remove_single",
            self.delete_pair,
            tooltip="Remove landmark from each image.",
        )
        self.assist = toolbar.add_widget(
            hp.make_checkbox(
                widget,
                "Suggest the moving point by template matching",
                value=False,
                tooltip="After a fixed click, search near the selected registration's prediction for the same image "
                "content. Press Enter to accept the suggestion (stored as assisted) or click the moving image to place "
                "the point yourself (stored as manual).",
            )
        )
        toolbar.add_spacer()
        toolbar.add_widget(
            hp.make_help_label(
                widget,
                constants.LANDMARK_TABLE_HELP,
            )
        )

        layout.addWidget(toolbar)

        # Table of landmarks
        self.landmark_table = self._table(widget, LANDMARK_COLUMNS)
        self.landmark_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.landmark_table.itemChanged.connect(self._landmark_edited)
        self.landmark_table.itemSelectionChanged.connect(self.focus_landmark)
        self._add_table(
            layout,
            self.landmark_table,
            "No landmarks yet. Add them with the tools above, import a CSV, or detect them automatically.",
        )

        layout.addWidget(hp.make_label(widget, self.session.independence_note, wrap=True))

        # Localization (click) error trials
        sep = hp.make_h_line_with_text("Localization error")
        sep.setHelpText(constants.LOCALIZATION_HELP)
        layout.addWidget(sep)
        self.trial_count = hp.make_int_spin_box(
            widget, minimum=1, maximum=200, value=10, tooltip="Number of re-clicks or decoy trials per run."
        )
        layout.addLayout(
            hp.make_h_layout(
                hp.make_label(widget, "Trials"),
                self.trial_count,
                hp.make_btn(
                    widget,
                    "Re-click landmarks",
                    func=lambda: self._trials.start_reclick(self.trial_count.value()),
                    tooltip="Click a random subset of manual landmarks again with their markers hidden. The spread "
                    "of repeat clicks measures how precisely you locate landmarks.",
                ),
                hp.make_btn(
                    widget,
                    "Calibrate clicking",
                    func=lambda: self._trials.start_decoys(self.trial_count.value()),
                    tooltip="Find marked features in a copy of the same image shifted by a hidden amount. The error "
                    "against the known answer measures click error (a lower bound for cross-modal pairs).",
                ),
                hp.make_btn(
                    widget,
                    "Clear",
                    func=self.clear_localization,
                    tooltip="Remove all re-clicks and decoy trials of this image pair.",
                ),
                stretch_id=(2, 3),
                spacing=1,
                margin=1,
            )
        )
        self.localization_label = hp.make_label(widget, "", wrap=True)
        layout.addWidget(self.localization_label)
        return widget

    def _refresh_localization_label(self) -> None:
        """Summarize the localization evidence collected for the selected pair."""
        repeated = [point for point in self.session.landmarks if point.repeats]
        decoys = [decoy for decoy in self.session.decoys if decoy.clicked is not None]
        self.localization_label.setText(
            f"Re-clicks: {sum(len(p.repeats) for p in repeated)} on {len(repeated)} landmark(s). "
            f"Decoys: {sum(d.image == 'fixed' for d in decoys)} fixed, {sum(d.image == 'moving' for d in decoys)} "
            "moving. Analyze to estimate localization error."
        )

    def clear_localization(self) -> None:
        """Remove re-clicks and decoy trials from the selected image pair."""
        if not self.session.decoys and not any(point.repeats for point in self.session.landmarks):
            return
        if not hp.confirm(self, "Remove all re-clicks and decoy trials from this image pair?"):
            return
        self.session.decoys = []
        self._set_landmarks(
            [point.model_copy(update={"repeats": []}) for point in self.session.landmarks], "Clear re-clicks"
        )
        self._refresh_localization_label()

    def _make_masks(self) -> QWidget:
        widget = QWidget(self)
        layout = hp.make_v_layout(parent=widget, **TAB_LAYOUT)
        layout.addWidget(
            hp.make_label(
                widget,
                constants.MASKS_HELP,
                wrap=True,
            )
        )
        self.mask_labels = []
        for index, name in enumerate(("Fixed", "Moving")):
            label = hp.make_label(widget, "No mask", wrap=True)
            self.mask_labels.append(label)
            layout.addLayout(
                hp.make_h_layout(hp.make_btn(widget, f"{name} mask...", func=partial(self.choose_mask, index)), label)
            )

        self.mask_table = self._table(widget, ["Region", "Fixed label", "Moving label"])
        self.mask_table.itemChanged.connect(self._mask_edited)
        self._add_table(
            layout,
            self.mask_table,
            "No label pairs yet. Load both masks to pair their matching labels, or use Add label pair.",
        )
        layout.addLayout(
            hp.make_h_layout(
                hp.make_btn(widget, "Add label pair", func=self.add_mask_pair),
                hp.make_btn(widget, "Delete label pair", func=self.delete_mask_pair),
                hp.make_btn(widget, "Clear masks", func=self.clear_masks),
            )
        )
        return widget

    def _make_pair_bar(self, parent: QWidget) -> QWidget:
        """Make the pair picker shared by every tab except Inputs, which lists the pairs in full."""
        bar = QWidget(parent)
        self.pair_combo = hp.make_combobox(
            bar, tooltip="Image pair shown in this tab, as moving -> fixed.", func_index=self._pair_chosen
        )
        self.pair_combo.setPlaceholderText("Choose an image pair")
        self.pair_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.previous_pair_btn = hp.make_qta_btn(
            bar,
            "chevron_left",
            tooltip="Previous image pair",
            size_preset="small",
            func=lambda: self.pair_combo.setCurrentIndex(self.pair_combo.currentIndex() - 1),
        )
        self.next_pair_btn = hp.make_qta_btn(
            bar,
            "chevron_right",
            tooltip="Next image pair",
            size_preset="small",
            func=lambda: self.pair_combo.setCurrentIndex(self.pair_combo.currentIndex() + 1),
        )
        # Names too long for the closed picker, which would hide the fixed image and the state.
        self.pair_label = hp.make_label(bar, "", wrap=True, selectable=True)
        hp.make_v_layout(
            hp.make_h_layout(
                hp.make_label(bar, "Image pair"),
                self.pair_combo,
                self.previous_pair_btn,
                self.next_pair_btn,
                stretch_id=(1,),
                spacing=2,
            ),
            self.pair_label,
            parent=bar,
            spacing=2,
            margin=0,
        )
        return bar

    def _make_results(self) -> QWidget:
        page = QWidget(self)
        page_layout = hp.make_v_layout(parent=page, **TAB_LAYOUT)
        self.pair_bar = self._make_pair_bar(page)  # Moves to the open tab, see _tab_changed.
        page_layout.addWidget(self.pair_bar)
        widget, scroll = hp.make_scroll_area(page, horizontal=Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page_layout.addWidget(scroll, 1)
        layout = hp.make_v_layout(parent=widget, spacing=TAB_LAYOUT["spacing"], margin=0)

        layout.addWidget(hp.make_h_line_with_text("Analysis settings"))
        self.downsample = hp.make_int_spin_box(widget, minimum=1, maximum=10000, value=1, func=self._resolution_changed)
        self.max_grid = hp.make_double_spin_box(
            widget,
            minimum=0.1,
            maximum=MAX_GRID_PIXELS / 1e6,
            value=4.0,
            step_size=1.0,
            n_decimals=1,
            suffix=" MP",
            func=self._max_grid_changed,
            tooltip="Largest common analysis grid, in megapixels. Applies to every image pair. Larger grids are finer "
            f"but need roughly {GRID_BYTES_PER_PIXEL} bytes per pixel per registration candidate during analysis.",
        )
        self.grid_label = hp.make_label(widget, "", wrap=True, alignment=Qt.AlignmentFlag.AlignHCenter)
        processing_layout = hp.make_form_layout(margin=1)
        processing_layout.addRow(
            hp.make_label(widget, "Requested analysis downsample"),
            hp.make_h_layout(
                self.downsample,
                hp.make_help_label(widget, constants.DOWNSAMPLE_HELP),
                stretch_id=(0,),
                spacing=1,
                margin=1,
            ),
        )
        processing_layout.addRow(hp.make_label(widget, "Max grid size"), self.max_grid)
        processing_layout.addRow(self.grid_label)
        layout.addLayout(processing_layout)

        # Automatic analysis controls
        layout.addWidget(hp.make_h_line_with_text("Automatic landmark analysis"))
        self.auto_residual_map = hp.make_checkbox(
            widget,
            "",
            value=False,
            func=self._automatic_changed,
            tooltip="Tile-wise phase correlation between the fixed and registered moving images.",
        )
        self.auto_tile = hp.make_double_spin_box(
            widget,
            minimum=0,
            maximum=1e6,
            value=0,
            n_decimals=1,
            func=self._automatic_changed,
            suffix=" um",
            special_value="Auto",
        )
        auto_layout = hp.make_form_layout(margin=1)
        self.matcher_jitter = hp.make_int_spin_box(
            widget,
            minimum=0,
            maximum=50,
            value=0,
            special_value="Off",
            func=self._automatic_changed,
            tooltip="Re-match each assisted and automatic landmark this many times with random jitter to measure "
            "template-matching precision. Applies to every image pair.",
        )
        auto_layout.addRow(hp.make_label(widget, "Tile size"), self.auto_tile)
        auto_layout.addRow(hp.make_label(widget, "Matcher jitter"), self.matcher_jitter)
        auto_layout.addRow(
            hp.make_label(widget, "Residual shift map"),
            hp.make_h_layout(
                self.auto_residual_map, hp.make_help_label(widget, constants.AUTOMATIC_HELP), spacing=1, stretch_id=(0,)
            ),
        )
        layout.addLayout(auto_layout)

        # Execute and cancel buttons
        self.run_btn = hp.make_btn(
            widget, "Analyze pair", func=self.start_analysis, tooltip="Analyze the selected image pair."
        )
        self.run_all_btn = hp.make_btn(
            widget,
            "Analyze all",
            func=self.start_analysis_all,
            tooltip="Analyze pairs with a registration, landmarks or masks that have no current results. "
            "Hold Shift to analyze them all again.",
        )
        self.cancel_btn = hp.make_btn(widget, "Cancel", func=self.cancel_analysis, disabled=True)
        layout.addLayout(hp.make_h_layout(self.run_btn, self.run_all_btn, self.cancel_btn, spacing=1, margin=1))

        self.summary_title = hp.make_h_line_with_text("Independent landmark accuracy (um, moving frame)")
        self.summary_title.setHelpText(constants.LANDMARK_HELP)
        layout.addWidget(self.summary_title)
        self.summary_table = self._table(
            widget,
            [
                "Candidate",
                "Used/eligible",
                "Mean (um)",
                "Median (um)",
                "RMS (um)",
                "P95 (um)",
                "Max (um)",
                "Auto median (um)",
                "Shift map median (um)",
            ],
            False,
        )
        self.summary_table.setMaximumHeight(220)
        self.summary_table.setSizeAdjustPolicy(QAbstractItemView.SizeAdjustPolicy.AdjustToContents)
        self.summary_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.summary_table)
        self.result_candidate = hp.make_combobox(widget, func_index=self.show_result)
        self.summary_table.itemSelectionChanged.connect(
            lambda: self.result_candidate.setCurrentIndex(self.summary_table.currentRow())
        )
        self.result_mode = hp.make_combobox(widget, func_index=self._diagnostic_changed)
        self.diagnostic_help = hp.make_help_label(widget, constants.DIAGNOSTIC_HELP["overlap"])
        layout.addWidget(self.result_candidate)
        layout.addLayout(hp.make_h_layout(self.result_mode, self.diagnostic_help, stretch_id=0))
        self.result_detail = self._message_label(widget, "Analyze to see results.")
        layout.addWidget(self.result_detail)
        self.error_table = self._table(
            widget,
            [
                "ID",
                "Source",
                "dX (um)",
                "dY (um)",
                "Error (um)",
                "Click noise (um)",
                "Within noise",
                "Exclusion",
                "Warning",
            ],
            False,
        )
        self.result_details = details = QTabWidget(widget)
        details.setMinimumHeight(240)
        details.addTab(self._measurement_panel(widget, self.error_table, constants.LANDMARK_HELP), "Landmark residuals")
        self.fitting_table = self._table(widget, ["Statistic", "Value"], False)
        details.addTab(
            self._measurement_panel(widget, self.fitting_table, constants.FITTING_HELP),
            "Fitting residuals",
        )
        self.overlap_table = self._table(
            widget, ["Region", "Dice", "IoU", "Fixed area (um2)", "Moving area (um2)", "Joint coverage", "Note"], False
        )
        details.addTab(
            self._measurement_panel(widget, self.overlap_table, constants.OVERLAP_HELP),
            "Region overlap",
        )
        self.deformation_table = self._table(widget, ["Statistic", "Value"], False)
        details.addTab(
            self._measurement_panel(widget, self.deformation_table, constants.DEFORMATION_HELP),
            "Deformation",
        )
        self.automatic_table = self._table(widget, ["Statistic", "Residual shift map", "Automatic landmarks"], False)
        details.addTab(
            self._measurement_panel(widget, self.automatic_table, constants.AUTOMATIC_HELP),
            "Automatic",
        )
        details.addTab(self._make_direction_panel(widget), "Direction bias")
        self.localization_table = self._table(widget, ["Statistic", "Independent", "Automatic"], False)
        details.addTab(
            self._measurement_panel(widget, self.localization_table, constants.LOCALIZATION_HELP),
            "Localization",
        )
        layout.addWidget(details, 1)
        self.missing_label = self._message_label(widget, "")
        layout.addWidget(self.missing_label)
        layout.addStretch()  # Keeps the controls together while there are no results.
        page_layout.addWidget(hp.make_h_line_with_text("Export"))
        self.export_btn = hp.make_btn(page, "Export report...", func=self.choose_export, disabled=True)
        self.report_include_paths = hp.make_checkbox(
            page,
            "Include source directory paths in reports",
            value=False,
            tooltip="Enable to retain full source paths. Otherwise HTML, PDF, JSON, CSV and figure labels retain "
            "filenames only. The exported study copy will need its source files located again.",
        )
        page_layout.addWidget(self.report_include_paths)
        page_layout.addWidget(self.export_btn)

        WheelGuard(page)  # Changing a setting discards results, so scrolling past one must not change it.
        return page

    def _make_direction_panel(self, parent: QWidget) -> QWidget:
        """Residual target plot and rose diagram for one evidence source of the selected candidate."""
        panel = QWidget(parent)
        self.direction_source = hp.make_combobox(panel, func_index=self._direction_source_changed)
        self.direction_label = self._message_label(panel, "")
        self.direction_view = ViewMplLine(panel, x_label="", y_label="", facecolor="white", figsize=(8, 4))
        self.direction_view.widget.setMinimumHeight(260)
        layout = hp.make_v_layout(parent=panel, spacing=2, margin=0)
        layout.addLayout(
            hp.make_h_layout(
                self.direction_source, hp.make_help_label(panel, constants.DIRECTION_HELP), stretch_id=(0,), spacing=1
            )
        )
        layout.addWidget(self.direction_label)
        layout.addWidget(self.direction_view.widget, 1)
        return panel

    def _direction_source_changed(self, _index: int = 0) -> None:
        self._direction_source = self.direction_source.currentData()
        self._show_direction()

    def _show_direction(self) -> None:
        """Draw the directional summary of the selected candidate and evidence source."""
        self.direction_view.figure.clear()
        source = self.direction_source.currentData()
        if self.analysis is None or source is None:
            return
        result = self.analysis.candidates[self.result_candidate.currentIndex()]
        stats = result.direction[source]
        arrays = None
        if source == "shift_tiles" and result.map_path is not None:
            with np.load(result.map_path) as stored:
                arrays = {key: stored[key] for key in ("shift_valid", "shift_x_um", "shift_y_um") if key in stored}
        self._set_message(self.direction_label, direction_text(stats), DIRECTION_SOURCES[source])
        figure = self.direction_view.figure.figure
        target = figure.add_subplot(1, 2, 1)
        rose = figure.add_subplot(1, 2, 2, projection="polar")
        plot_direction_bias(target, rose, *direction_vectors(result, source, arrays), stats)
        figure.tight_layout()
        self.direction_view.figure.repaint()

    @staticmethod
    def _measurement_panel(parent: QWidget, table: QTableWidget, help_text: str) -> QWidget:
        panel = QWidget(parent)
        table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        hp.make_h_layout(
            table,
            hp.make_help_label(panel, help_text),
            parent=panel,
            stretch_id=(0,),
            spacing=1,
            margin=0,
            widget_alignment={1: Qt.AlignmentFlag.AlignTop},
        )
        return panel

    def _diagnostic_changed(self, _index: int = 0) -> None:
        self._result_mode = self.result_mode.currentData()
        self.show_result()

    @property
    def _pair_id(self) -> str:
        return self.study.pairs[self._pair_index].id

    def _clear_result_widgets(self, message: str) -> None:
        self.analysis = None
        self._result_directory = None
        for table in (
            self.summary_table,
            self.error_table,
            self.fitting_table,
            self.overlap_table,
            self.deformation_table,
            self.automatic_table,
            self.localization_table,
        ):
            table.setRowCount(0)
        self.result_view.viewer.layers.clear()
        self.validation_legend.hide()
        self.direction_legend.hide()
        self.validation_summary.clear()
        with hp.qt_signals_blocked(self.result_candidate):
            self.result_candidate.clear()
        self._set_choices(self.direction_source, {}, "")
        self._show_direction()
        self._set_message(self.result_detail, message)
        self._update_result_visibility()
        self.export_btn.setEnabled(bool(self._results or self._failures))
        self._update_pair_progress()

    def _update_result_visibility(self) -> None:
        """Show result controls and the result viewer only with results, and the native images otherwise."""
        available = self.analysis is not None
        for widget in (
            self.summary_title,
            self.summary_table,
            self.result_candidate,
            self.result_mode,
            self.diagnostic_help,
            self.result_details,
            self.missing_label,
        ):
            widget.setVisible(available)
        self._update_view_stack()

    def _update_view_stack(self) -> None:
        shown = self.analysis is not None and self.tabs.currentIndex() == 3
        self.view_stack.setCurrentIndex(int(shown))
        if shown and self._fit_result_view:
            self._fit_result_view = False
            QTimer.singleShot(0, self._reset_result_view)  # The viewer has its size only once it is shown.

    def _reset_result_view(self) -> None:
        if not self._closing:
            self.result_view.viewer.reset_view()

    def _drop_result(self, pair_id: str) -> None:
        self._results.pop(pair_id, None)
        self._failures.pop(pair_id, None)
        directory = self._directories.pop(pair_id, None)
        if directory is not None and directory not in self._directories.values():
            if self._result_directory is directory:
                self.result_view.viewer.layers.clear()
            directory.cleanup()

    def _clear_study_results(self) -> None:
        for pair_id in list(self._directories):
            self._drop_result(pair_id)
        self._results.clear()
        self._failures.clear()
        self._clear_result_widgets("Analyze to see results.")

    def invalidate(self, pair_id: str | None = None) -> None:
        """Cancel obsolete work and prevent stale measurements of a pair, by default the selected one, from being used."""
        if self._updating:
            return
        self._generation += 1
        self._cancel.set()
        self._dirty = True
        self._drop_result(pair_id or self._pair_id)
        if pair_id not in (None, self._pair_id):
            self._update_pair_progress()
            return
        self._clear_result_widgets("Inputs changed. Use Analyze pair or Analyze all to update results.")

    def _pair_status(self, pair: ValidationPair | None = None) -> PairStatus:
        """Return how a pair, by default the selected one, is compared."""
        return pair_status(pair or self.study.pairs[self._pair_index], registered_moving_keys(self.study))

    def _pair_label(self, pair: ValidationPair, labels: dict[tuple[str, str], str] | None = None) -> str:
        """Name a pair in mapping order, using labels that stay unique within the study."""
        labels = labels or study_image_labels(self.study)
        fixed, moving = (labels.get(key, "No image") for key in pair_keys(pair))
        return f"{moving} -> {fixed}"

    def _select_pair(self, index: int) -> None:
        if self._updating or index < 0 or index == self._pair_index:
            return
        self._show_pair(index)

    def _set_pair(self, index: int) -> None:
        """Make a pair current and show its images in the Fixed and Moving cards."""
        self._pair_index = index
        self.session = self.study.pairs[index].session
        self._chosen = list(pair_keys(self.study.pairs[index]))

    def _show_pair(self, index: int) -> None:
        """Display a pair with its own annotations and results."""
        self._set_pair(index)
        self._adding_pair, self._pending_pair = False, None
        self.pan_btn.setChecked(True)
        self._refresh_inputs()
        self._load_views()
        self._display_analysis()
        if not self.session.landmarks and self.reuse_btn.isEnabled():
            self._set_status(
                "Use Reuse points... in Landmarks to continue from them.", "Points on a shared image exist"
            )

    def _pair_row_selected(self) -> None:
        rows = self.pair_table.selectionModel().selectedRows()
        if rows:
            self._open_pair(self.pair_table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole))

    def _pair_chosen(self, row: int) -> None:
        if row >= 0:
            self._open_pair(self.pair_combo.itemData(row))

    def _open_pair(self, pair_id: str) -> None:
        if not self._updating:
            self._select_pair(next(i for i, pair in enumerate(self.study.pairs) if pair.id == pair_id))

    def _chosen_image(self, index: int) -> ValidationImage | None:
        """Return the image in the Fixed (0) or Moving (1) card."""
        return next((e.image for e in self.study.images if image_key(e.image) == self._chosen[index]), None)

    def _image_chosen(self, index: int, row: int) -> None:
        """Choose an image for a new pair; the open pair does not change."""
        if self._updating or row < 0:
            return
        self._chosen[index] = image_key(self.study.images[row].image)
        labels = study_image_labels(self.study)
        for card in range(2):
            self._refresh_image_card(card, labels)
        self._update_actions()

    def add_image_pair(self) -> None:
        """List the images in the Fixed and Moving cards as a pair, and open it."""
        fixed, moving = self._chosen_image(0), self._chosen_image(1)
        if self._workers or fixed is None or moving is None:
            return
        keys = image_key(fixed), image_key(moving)
        reverse = find_pair(self.study, *keys[::-1])
        pair = find_pair(self.study, *keys) or reverse
        if pair is None:
            pair = add_study_pair(self.study, fixed, moving)
            self._dirty = True
            self._set_status("Place landmarks in Landmarks, or load masks in Region overlap.", "Image pair added")
        self._show_pair(next(i for i, item in enumerate(self.study.pairs) if item.id == pair.id))
        if pair is reverse:
            self._set_status(
                "The registration of these images applies in the opposite direction, so that pair was opened."
                if is_registered(pair.session)
                else "These images are already paired in the opposite direction. Use Swap fixed and moving to turn the pair."
            )

    def remove_image_pair(self) -> None:
        """Remove the selected pair with its annotations; its images and source files are kept."""
        if self._workers or not self.remove_pair_btn.isEnabled():
            return
        self._trials.stop()  # Completed trials count as annotations that would be lost.
        pair, index = self.study.pairs[self._pair_index], self._pair_index
        if (has_evidence(pair.session) or pair.id in self._results) and not hp.confirm(
            self,
            f"Remove {escape(self._pair_label(pair))} with its registrations, annotations and results? "
            "Source files are not changed.",
        ):
            return
        self._drop_undo(pair.id)
        self._drop_result(pair.id)
        self._set_pairs([item for item in self.study.pairs if item.id != pair.id])
        self._show_pair(min(index, len(self.study.pairs) - 1))

    def _set_pairs(self, pairs: list[ValidationPair]) -> None:
        """Replace the pair list; an empty one keeps a placeholder with the study-wide settings."""
        settings = {name: getattr(self.session, name) for name in STUDY_SETTINGS}
        self.study.pairs = pairs or [ValidationPair(session=ValidationSession(**settings))]
        self._dirty = True

    def _turn_pair(self, pair: ValidationPair) -> None:
        """Swap the roles of a pair with its annotations; results and undo steps of the old direction are dropped."""
        # Completed trials belong to the old direction, so store them before the roles change.
        self._trials.stop()
        swap_session(pair.session)
        self._drop_undo(pair.id)
        self._drop_result(pair.id)
        self._camera_states.pop(pair.id, None)
        self._dirty = True

    def _drop_undo(self, pair_id: str) -> None:
        """Clear the undo history if any of its steps would restore old coordinates of this pair."""
        if any(self.undo_stack.command(i).pair_id == pair_id for i in range(self.undo_stack.count())):
            self.undo_stack.clear()

    def swap_pair(self) -> None:
        """Exchange the fixed and moving image of the selected pair, with its landmarks and masks."""
        if self._workers or not self.swap_btn.isEnabled():
            return
        self._turn_pair(self.study.pairs[self._pair_index])
        self._show_pair(self._pair_index)
        self._reset_native_views()
        self._set_status("Landmarks and masks were swapped with the images. Analyze to update results.")

    def compare_as_aligned(self) -> None:
        """Compare the selected pair directly, although one of its images has a registration elsewhere."""
        if self._workers or self._pair_status() != "unregistered":
            return
        self.invalidate()
        self.session.candidates = [IDENTITY.model_copy()]
        self._refresh_inputs()
        self._ensure_transform()
        self._refresh_landmarks(sync_layers=False)

    def reuse_points(self) -> None:
        """Place counterparts for points that another pair already has on a shared image."""
        sources = reusable_points(self.study, self.study.pairs[self._pair_index])
        if not sources:
            self._set_status("No other pair has points on these images.")
            return
        labels = [
            f"{len(source.points)} point(s) on the {source.role} image, from {self._pair_label(source.pair)}"
            for source in sources
        ]
        chosen = 0
        if len(sources) > 1:
            name, ok = QInputDialog.getItem(self, "Reuse points", "Points to reuse", labels, editable=False)
            if not ok:
                return
            chosen = labels.index(name)
        self.begin_pair()
        if not self._adding_pair:
            return
        self._reuse = list(sources[chosen].points)
        self._reuse_index = 0 if sources[chosen].role == "fixed" else 1
        self._show_reused_point()

    def _show_reused_point(self) -> None:
        """Mark the next reused point and wait for its counterpart in the other image."""
        point, xy = self._reuse[0]
        self._clear_pending()
        self._show_pending(self._reuse_index, xy)
        self.views[self._reuse_index].viewer.scene.camera.center = (0, xy[1], xy[0])
        self._skip_shortcut.setEnabled(True)
        if self._reuse_index == 0:
            self._pending_pair = xy
            if self.assist.isChecked():
                self._suggest(xy)
                return
        other = "moving" if self._reuse_index == 0 else "fixed"
        self._set_status(
            f"Click landmark {point.id} in the {other} image. Press S to skip it or Esc to stop. "
            f"{len(self._reuse)} point(s) left."
        )

    def skip_reused_point(self) -> None:
        """Continue with the next reused point, for example when the tissue is missing from the other image."""
        if self._reuse:
            self._reuse.pop(0)
            self._continue_reuse()

    def _continue_reuse(self) -> None:
        if self._reuse:
            self._show_reused_point()
        else:
            self.cancel_pair()
            self._set_status("No points are left to reuse.")

    def _registration_selected(self, index: int) -> None:
        if self._updating or index < 0:
            return
        candidate_id = self.registration_combo.itemData(index)
        self._selected_candidates[self._pair_id] = candidate_id
        self._ensure_transform()
        self._refresh_landmarks(sync_layers=False)
        if self.analysis is not None:
            selected = next((i for i, result in enumerate(self.analysis.candidates) if result.id == candidate_id), -1)
            self.result_candidate.setCurrentIndex(selected)

    def choose_images(self) -> None:
        """Load one or more images into the study."""
        if self._workers:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Load images")
        self._try(partial(self._add_images, paths))

    def _add_images(self, paths: list[str] | list[Path]) -> None:
        """Add images from a file selection or drop."""
        if not paths:
            return
        known = {image_key(entry.image): entry.image for entry in self.study.images}
        added: list[StudyImage] = []
        issues: list[str] = []
        reused = 0
        for path in paths:
            try:
                image = inspect_validation_image(path)
            except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
                issues.append(f"{Path(path).name}: {exc}")
                continue
            key = image_key(image)
            if key in known:
                if known[key].fingerprint and known[key].fingerprint != image.fingerprint:
                    issues.append(f"{image.path} changed. Remove it from the study before loading it again.")
                else:
                    reused += 1
                continue
            if not self._confirm_calibration(image):
                return  # Cancel aborts the whole batch; unreadable or changed images are skipped instead.
            known[key] = image
            added.append(StudyImage(image=image))
        if added:
            self.study.images = [*self.study.images, *added]
            self._dirty = True
            self._refresh_inputs()
        self._set_status(
            "\n".join(issues) or "Choose a fixed and a moving image, then use Add pair to compare them.",
            f"Loaded {len(added)} new image(s)"
            + (f"; {reused} already loaded" if reused else "")
            + (f"; skipped {len(issues)}" if issues else ""),
        )

    def _selected_images(self) -> list[StudyImage]:
        """Return the selected images in loading order, whatever the order of the table."""
        rows = self.image_table.selectionModel().selectedRows()
        keys = {tuple(self.image_table.item(index.row(), 0).data(Qt.ItemDataRole.UserRole)) for index in rows}
        return [entry for entry in self.study.images if image_key(entry.image) in keys]

    def choose_group(self) -> None:
        """Ask for the group of the selected images."""
        if self._workers or not self._selected_images():
            return
        groups = sorted({entry.group for entry in self.study.images} - {""})
        name, ok = QInputDialog.getItem(
            self, "Image group", "Group name, for example Slide 1. Leave empty for no group.", ["", *groups]
        )
        if ok:
            self.set_image_group(name)

    def set_image_group(self, name: str) -> None:
        """Assign the selected images to a group."""
        entries = self._selected_images()
        for entry in entries:
            entry.group = name.strip()
        self._dirty = True
        self._refresh_inputs()
        self._set_status(f"{len(entries)} image(s) assigned to {name.strip() or 'no group'}.")

    def remove_images(self) -> None:
        """Remove the selected images and their pairs without changing source files."""
        entries = self._selected_images()
        if self._workers or not entries:
            return
        keys = {image_key(entry.image) for entry in entries}
        removed = [pair for pair in self.study.pairs if keys & set(pair_keys(pair))]
        lost = [pair for pair in removed if has_evidence(pair.session) or pair.id in self._results]
        if lost:
            rows = [f"{escape(self._pair_label(pair))} ({len(pair.session.landmarks)} landmarks)" for pair in lost[:10]]
            if len(lost) > len(rows):
                rows.append(f"and {len(lost) - len(rows)} more")
            if not hp.confirm(
                self, f"This also removes {len(lost)} pair(s) with annotations or results:<br>" + "<br>".join(rows)
            ):
                return
        self.undo_stack.clear()
        for pair in removed:
            self._drop_result(pair.id)
        pair_id = self._pair_id
        self._set_pairs([pair for pair in self.study.pairs if not keys & set(pair_keys(pair))])
        self.study.images = [entry for entry in self.study.images if image_key(entry.image) not in keys]
        index = next((i for i, pair in enumerate(self.study.pairs) if pair.id == pair_id), None)
        if index is None:
            self._show_pair(0)
        else:
            self._pair_index = index
            self._refresh_inputs()
        self._set_status(f"Removed {len(keys)} image(s) and {len(removed)} pair(s).")

    def edit_image_geometry(self) -> None:
        """Edit physical calibration and keep annotations anchored to their native image pixels."""
        entries = self._selected_images()
        if len(entries) != 1 or self._workers:
            return
        image = entries[0].image
        updated = image.model_copy(deep=True)
        if not self._confirm_calibration(updated, force=True) or updated.geometry == image.geometry:
            return
        # Completed trials use the old calibration, so store them before it changes.
        self._trials.stop()
        self.undo_stack.clear()
        affected = set_image_geometry(self.study, image, updated.geometry)
        for pair_id in affected:
            self._drop_result(pair_id)
        self._dirty = True
        if self._pair_id not in affected:
            self._refresh_inputs()
            return
        self.invalidate()
        self._refresh_inputs()
        self._load_views()
        self._reset_native_views()

    def _refresh_inputs(self) -> None:
        self._updating = True
        try:
            labels = study_image_labels(self.study)
            self._refresh_image_table(labels)
            for index in range(2):
                self._refresh_image_card(index, labels)
            self._refresh_pair_table(labels)
            self.registration_combo.clear()
            for candidate in self.session.candidates:
                self.registration_combo.addItem(candidate.name, candidate.id)
                self.registration_combo.setItemData(
                    self.registration_combo.count() - 1, candidate.path, Qt.ItemDataRole.ToolTipRole
                )
            status = self._pair_status()
            if self.session.candidates:
                self.registration_combo.setCurrentIndex(
                    max(self.registration_combo.findData(self._selected_candidates.get(self._pair_id)), 0)
                )
            else:
                self.registration_combo.addItem("Already aligned images" if status == "aligned" else "None")
            self._update_actions()
            self.downsample.setValue(self.session.downsample)
            self.units.setCurrentText(self.session.landmark_units)
            self.auto_residual_map.setChecked(self.session.auto_residual_map)
            self.auto_tile.setValue(self.session.auto_tile_um or 0)
            self.matcher_jitter.setValue(self.session.matcher_jitter)
            self.max_grid.setValue(self.session.max_pixels / 1e6)
            self.grid_label.setText(self._grid_text())
            for index, mask in enumerate((self.session.fixed_mask, self.session.moving_mask)):
                self.mask_labels[index].setText(
                    "No mask"
                    if mask is None
                    else f"{Path(mask.path).name}\nSpacing XY {format_xy(mask.geometry.spacing)} um; "
                    f"origin XY {format_xy(mask.geometry.origin)} um"
                )
                self.mask_labels[index].setToolTip(mask.path if mask else "")
            evidence = (
                f"{sum(point.enabled for point in self.session.landmarks)} enabled validation landmarks; "
                f"{len(self.session.mask_pairs)} region correspondence(s)."
            )
            title, description = PAIR_STATUS[status]
            if status == "unregistered":
                evidence = "Add its registration, or use Compare as aligned if the images already match."
            self._set_message(self.evidence_label, f"{description} {evidence}", title)
        finally:
            self._updating = False
        self._refresh_landmarks()
        self._refresh_masks()

    def _refresh_image_table(self, labels: dict[ImageKey, str]) -> None:
        table = self.image_table
        selected = {image_key(entry.image) for entry in self._selected_images()}
        table.setSortingEnabled(False)
        table.setRowCount(len(self.study.images))
        for row, entry in enumerate(self.study.images):
            geometry, key = entry.image.geometry, image_key(entry.image)
            height, width = geometry.shape
            for column, item in enumerate(
                (
                    SortableItem(labels[key]),
                    SortableItem(entry.group),
                    SortableItem(format_xy(geometry.spacing), geometry.spacing),
                    SortableItem(f"{width} x {height}", width * height),
                )
            ):
                item.setToolTip(entry.image.path)
                table.setItem(row, column, item)
            table.item(row, 0).setData(Qt.ItemDataRole.UserRole, key)
        table.setSortingEnabled(True)
        # Rows were refilled in loading order, so select the same images again rather than the same rows.
        selection = QItemSelection()
        for row in range(table.rowCount()):
            if tuple(table.item(row, 0).data(Qt.ItemDataRole.UserRole)) in selected:
                index = table.model().index(row, 0)
                selection.select(index, index)
        flags = QItemSelectionModel.SelectionFlag
        table.selectionModel().select(selection, flags.ClearAndSelect | flags.Rows)

    def _refresh_image_card(self, index: int, labels: dict[ImageKey, str]) -> None:
        combo, image, other = self.image_combos[index], self._chosen_image(index), self._chosen[1 - index]
        with hp.qt_signals_blocked(combo):
            combo.clear()
            for row, entry in enumerate(self.study.images):
                combo.addItem(labels[image_key(entry.image)], row)
                combo.setItemData(row, entry.image.path, Qt.ItemDataRole.ToolTipRole)
                if image_key(entry.image) == other:
                    combo.model().item(row).setEnabled(False)  # An image cannot be compared with itself.
            combo.setCurrentIndex(
                next((row for row, entry in enumerate(self.study.images) if entry.image is image), -1)
            )
        self.image_labels[index].setText(
            "No image"
            if image is None
            else f"Extent XY: {image.geometry.shape[1] * image.geometry.spacing[0]:.6g} x "
            f"{image.geometry.shape[0] * image.geometry.spacing[1]:.6g} um; "
            f"origin XY: {format_xy(image.geometry.origin)} um; calibration: {image.calibration_source}"
        )
        self.image_labels[index].setToolTip(image.path if image else "Choose a calibrated image.")
        self._refresh_channels(index, image)

    def _refresh_pair_table(self, labels: dict[ImageKey, str]) -> None:
        """List complete pairs, those with a registration first."""
        moving_keys = registered_moving_keys(self.study)
        order = list(PAIR_STATUS)
        rows = [(pair, pair_status(pair, moving_keys)) for pair in self.study.pairs]
        rows = [(pair, status) for pair, status in rows if status != "incomplete" or has_evidence(pair.session)]
        rows.sort(key=lambda row: order.index(row[1]))
        self.pair_table.setSortingEnabled(False)
        self.pair_table.setRowCount(len(rows))
        for row, (pair, status) in enumerate(rows):
            fixed, moving = (labels.get(key, "No image") for key in pair_keys(pair))
            text, tooltip = PAIR_STATUS[status]
            registrations = sum(candidate.kind != "aligned" for candidate in pair.session.candidates)
            if registrations > 1:
                text += f" ({registrations})"
            for column, value in enumerate((moving, fixed, text, "", "")):
                item = SortableItem(value)
                item.setToolTip(tooltip if column == 2 else value)
                self.pair_table.setItem(row, column, item)
            self.pair_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, pair.id)
            if pair.id == self._pair_id:
                self.pair_table.selectRow(row)
        if not any(pair.id == self._pair_id for pair, _status in rows):
            self.pair_table.clearSelection()
        self._set_message(
            self.pair_message,
            "No image pairs yet. Load at least two images, or add a registration with its images."
            if len(self.study.images) < 2
            else "No image pairs yet. Choose a fixed and a moving image above, then use Add pair.",
        )
        self._update_pair_progress()

    def _update_pair_progress(self) -> None:
        """Update landmark counts, analysis outcomes and the pair picker without rebuilding the pair list."""
        pairs = {pair.id: pair for pair in self.study.pairs}
        labels, moving_keys = study_image_labels(self.study), registered_moving_keys(self.study)
        table = self.pair_table
        table.setSortingEnabled(False)
        for row in range(table.rowCount()):
            pair = pairs.get(table.item(row, 0).data(Qt.ItemDataRole.UserRole))
            if pair is None:
                continue
            outcome = "Yes" if pair.id in self._results else "Failed" if pair.id in self._failures else ""
            count = table.item(row, 3)
            count.value = len(pair.session.landmarks)
            count.setText(str(count.value or ""))
            table.item(row, 4).setText(outcome)
        table.setSortingEnabled(True)
        # Landmarks can be added to any listed pair. The later tabs skip pairs that have nothing to show yet, except
        # the open one, so that it can receive its first mask or be analyzed.
        only_used = self.tabs.currentIndex() > 1
        names: dict[str, str] = {}
        states: dict[str, str] = {}
        for row in range(table.rowCount()):
            pair = pairs.get(table.item(row, 0).data(Qt.ItemDataRole.UserRole))
            if pair is None:
                continue
            if pair.id in self._results:
                state = "analyzed"
            elif pair.id in self._failures:
                state = "failed"
            elif pair_status(pair, moving_keys) == "unregistered":
                state = "no registration"
            else:
                state = "not analyzed"
            used = has_evidence(pair.session) or state in ("analyzed", "failed")
            if used or not only_used or pair.id == self._pair_id:
                names[pair.id], states[pair.id] = self._pair_label(pair, labels), state
        combo = self.pair_combo
        with hp.qt_signals_blocked(combo):
            if [combo.itemData(row) for row in range(combo.count())] != list(names):
                combo.clear()
                for pair_id in names:
                    combo.addItem("", pair_id)
            for row, (pair_id, name) in enumerate(names.items()):
                combo.setItemText(row, f"{name} ({states[pair_id]})")
                combo.setItemData(row, name, Qt.ItemDataRole.ToolTipRole)
            combo.setCurrentIndex(combo.findData(self._pair_id))
        self.pair_bar.setVisible(bool(names))
        self.previous_pair_btn.setEnabled(combo.currentIndex() > 0)
        self.next_pair_btn.setEnabled(combo.currentIndex() < combo.count() - 1)
        text = combo.currentText()
        self.pair_label.setText(text.replace(" -> ", " ->\n"))
        self.pair_label.setVisible(len(text) > PAIR_TEXT_LENGTH)

    def _update_actions(self) -> None:
        """Enable study-changing actions that apply to the selection and are safe while no analysis runs."""
        idle = not self._workers
        selected = len(self.image_table.selectionModel().selectedRows())
        self.load_btn.setEnabled(idle)
        self.group_btn.setEnabled(idle and selected > 0)
        self.remove_image_btn.setEnabled(idle and selected > 0)
        self.edit_image_btn.setEnabled(idle and selected == 1)
        complete = self.session.fixed is not None and self.session.moving is not None
        chosen = self._chosen_image(0) is not None and self._chosen_image(1) is not None
        self.add_pair_btn.setEnabled(idle and chosen and find_pair(self.study, *self._chosen) is None)
        self.remove_pair_btn.setEnabled(idle and (complete or has_evidence(self.session)))
        registered = is_registered(self.session)
        self.swap_btn.setEnabled(idle and not registered and complete)
        self.swap_btn.setToolTip(
            "A registered pair keeps the direction of its registration."
            if registered
            else "Exchange both images with their landmarks and masks. Existing results are cleared."
        )
        self.registration_combo.setEnabled(len(self.session.candidates) > 1)
        self.remove_registration_btn.setEnabled(idle and bool(self.session.candidates))
        self.align_btn.setEnabled(idle and self._pair_status() == "unregistered")

    def _refresh_channels(self, index: int, image: ValidationImage | None) -> None:
        combo = self.channels[index]
        with hp.qt_signals_blocked(combo):
            combo.clear()
            if image is not None:
                if image.is_rgb:
                    combo.addItem("RGB", "rgb")
                for channel, name in enumerate(image.channel_names or ["0"]):
                    combo.addItem(name, channel)
                display = image.display_channel if image.display_channel is not None else image.channel
                combo.setCurrentIndex(combo.findData(display))
                combo.setToolTip("Native display only. Registered overlap uses the saved scalar analysis channel.")
            combo.setEnabled(image is not None)

    def open_path(self, path: str | Path) -> None:
        """Open a saved study or import every registration path with its images."""
        if str(path).endswith(".i2validate.json"):
            study, changes = load_validation_study(path)
            if not all(self._confirm_calibration(entry.image) for entry in study.images):
                return
            self.invalidate()
            self._clear_study_results()
            self.study = study
            self._set_pair(0)
            self._selected_candidates.clear()
            self._session_path = Path(path)
            self._dirty = False
            self._refresh_inputs()
            self._load_views()
            self.undo_stack.clear()
            self._set_status("\n".join(changes) if changes else "Study loaded. Analyze to compute current results.")
            return
        issues: list[str] = []
        choices = discover_validation_candidates(path, errors=issues)
        if not choices:
            self._set_status("\n".join(issues) or "No registration paths were found.", "No registrations imported")
            return
        # The import can turn a pair, so store completed trials in the live study before it is copied.
        self._trials.stop()
        staged = self.study.model_copy(deep=True)
        settings = {name: getattr(self.session, name) for name in STUDY_SETTINGS}
        added: list[tuple[str, str]] = []
        turned: list[str] = []
        for candidate, fixed, moving in choices:
            pool = {image_key(entry.image): entry.image for entry in staged.images}
            keys = image_key(fixed), image_key(moving)
            if keys[0] == keys[1]:
                issues.append(f"{candidate.name}: the fixed and moving image are the same.")
                continue
            for key, image in zip(keys, (fixed, moving), strict=True):
                adopt_validation_calibration(image, pool.get(key))
            session = ValidationSession(fixed=pool.get(keys[0], fixed), moving=pool.get(keys[1], moving), **settings)
            try:
                require_same_pair(session, fixed, moving, allow_user_calibration=True)
            except ValueError:
                issues.append(f"{candidate.name}: its image calibration differs from the images already loaded.")
                continue
            pair = find_pair(staged, *keys)
            if pair is not None and any(
                c.path == candidate.path and c.source == candidate.source for c in pair.session.candidates
            ):
                issues.append(f"{candidate.name}: already loaded; skipped duplicate.")
                continue
            if not all(self._confirm_calibration(image) for image in (session.fixed, session.moving)):
                return
            if pair is None:
                pair = find_pair(staged, *keys[::-1])
                if pair is not None and not is_registered(pair.session):
                    swap_session(pair.session)
                    turned.append(pair.id)
                else:
                    pair = add_study_pair(staged, session.fixed, session.moving)
            pair.session.candidates = [*pair.session.candidates, candidate]
            added.append((pair.id, candidate.id))
        if added:
            previous = self.study.pairs[self._pair_index]
            # Validate the full staged import before changing the live study or its results.
            staged = ValidationStudy.model_validate(staged.model_dump())
            self._generation += 1
            self._cancel.set()
            for pair_id, candidate_id in added:
                self._drop_result(pair_id)
                self._selected_candidates[pair_id] = candidate_id
            for pair_id in turned:
                self._drop_undo(pair_id)
                self._camera_states.pop(pair_id, None)
            # An imported registration can show that other pairs of its moving image are not aligned after all.
            moving_keys = registered_moving_keys(staged)
            for pair in staged.pairs:
                if pair_status(pair, moving_keys) == "unregistered":
                    self._drop_result(pair.id)
            self.study = staged
            self._dirty = True
            target_id = previous.id if any(pair_id == previous.id for pair_id, _ in added) else added[0][0]
            self._show_pair(next(i for i, pair in enumerate(staged.pairs) if pair.id == target_id))
        notes = list(issues)
        if turned:
            notes.append(f"Fixed and moving were exchanged in {len(turned)} pair(s) to match the registration.")
        self._set_status(
            "\n".join(notes)
            or "Add independent landmarks or corresponding masks, then use Analyze pair or Analyze all.",
            f"Imported {len(added)} registration path(s); {len(issues)} skipped or failed",
        )

    def choose_register(self) -> None:
        """Choose a saved landmark registration."""
        path, _ = QFileDialog.getOpenFileName(self, "Add fiducial registration", "", "Register (*.i2r.json *.i2r.toml)")
        if path:
            self._try(partial(self.open_path, path))

    def choose_elastix(self) -> None:
        """Choose a completed Elastix project directory."""
        path = QFileDialog.getExistingDirectory(self, "Add completed image2image-reg project")
        if path:
            self._try(partial(self.open_path, path))

    def choose_session(self) -> None:
        """Replace the current study after preserving unsaved annotations."""
        if not self._may_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open validation study", "", "Validation (*.i2validate.json)")
        if path:
            self._try(partial(self.open_path, path))

    def choose_save(self) -> bool:
        """Save editable evidence and transform references, without embedding image data."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save validation study",
            str(self._session_path or "validation-study.i2validate.json"),
            "Validation (*.i2validate.json)",
        )
        if not path:
            return False
        saved = self._try(partial(save_validation_study, path, self.study))
        if saved:
            self._session_path, self._dirty = saved, False
            self._set_status(f"Saved {saved}")
        return bool(saved)

    def _may_discard(self) -> bool:
        if not self._dirty:
            return True
        choice = QMessageBox.question(
            self,
            "Unsaved validation annotations",
            "Save this study before closing it?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        return choice == QMessageBox.StandardButton.Discard or (
            choice == QMessageBox.StandardButton.Save and self.choose_save()
        )

    def new_session(self) -> None:
        """Start a fresh comparison without silently discarding annotations."""
        if self._may_discard():
            self.invalidate()
            self._clear_study_results()
            self.study = ValidationStudy()
            self._set_pair(0)
            self._display_states.clear()
            self._camera_states.clear()
            self._selected_candidates.clear()
            self._session_path = None
            self._dirty = False
            self.undo_stack.clear()
            self._refresh_inputs()
            self._load_views()

    def remove_candidate(self) -> None:
        """Remove the selected registration without touching its source files."""
        candidate = self._active_candidate()
        if candidate is None or self._workers:
            return
        if not hp.confirm(self, f"Remove {candidate.name} from this pair? Its files are not changed."):
            return
        self.invalidate()
        self.session.candidates = [c for c in self.session.candidates if c.id != candidate.id]
        self._selected_candidates.pop(self._pair_id, None)
        self._refresh_inputs()
        self._ensure_transform()
        self._refresh_landmarks(sync_layers=False)

    def _channel_changed(self, index: int, channel: int) -> None:
        if self._updating or channel < 0:
            return
        image = self._chosen_image(index)
        if image:
            image.display_channel = self.channels[index].itemData(channel)
            self._dirty = True
            if image is not self.session.fixed and image is not self.session.moving:
                return  # Chosen for a new pair, so it is not displayed yet.
            self._load_views()
            self._refresh_inputs()
            if self.analysis is not None and self.result_mode.currentIndex() == 1:
                camera = self.result_view.viewer.scene.camera
                center, zoom = tuple(camera.center), camera.zoom
                self.show_result()
                camera.center, camera.zoom = center, zoom

    def _resolution_changed(self, value: int) -> None:
        if not self._updating:
            self.session.downsample = value
            self.invalidate()
            self._refresh_inputs()

    def _max_grid_changed(self, value: float) -> None:
        """Apply the grid cap to every image pair, so study results stay comparable."""
        if self._updating:
            return
        for pair in self.study.pairs:
            pair.session.max_pixels = max(9, round(value * 1e6))
            if pair.id != self._pair_id:
                self._drop_result(pair.id)
        self.invalidate()
        self.grid_label.setText(self._grid_text())

    def _grid_text(self) -> str:
        """Describe the analysis grid and its approximate peak memory per candidate."""
        cap = f"The common analysis grid is capped at {self.session.max_pixels / 1e6:.3g} megapixels."
        if not self.session.fixed:
            return cap
        grid = analysis_grid(self.session)
        pixels = grid.shape[0] * grid.shape[1]
        memory = pixels * GRID_BYTES_PER_PIXEL / 1024**3
        text = (
            f"Analysis grid XY {grid.shape[1]} x {grid.shape[0]} px; spacing XY {format_xy(grid.spacing)} um; "
            f"about {memory:.2g} GB peak memory per candidate. Landmark precision is independent of downsampling."
        )
        if pixels > 16_000_000:
            text += " Large grids are slow and memory intensive."
        return text

    def _automatic_changed(self, _value: Any = None) -> None:
        """Apply automatic-evidence settings to every image pair, so study results stay comparable."""
        if self._updating:
            return
        settings = {
            "auto_residual_map": self.auto_residual_map.isChecked(),
            "auto_tile_um": self.auto_tile.value() or None,
            "matcher_jitter": self.matcher_jitter.value(),
        }
        for pair in self.study.pairs:
            for key, value in settings.items():
                setattr(pair.session, key, value)
            if pair.id != self._pair_id:
                self._drop_result(pair.id)
        self.invalidate()

    def _units_changed(self, value: str) -> None:
        if not self._updating:
            self.session.landmark_units = value
            self._dirty = True

    def _load_views(self) -> None:
        self._trials.stop()
        cameras = []
        previous_pair = next((key[0] for key in self._view_keys if key is not None), None)
        for index, view in enumerate(self.views):
            cameras.append((tuple(view.viewer.scene.camera.center), view.viewer.scene.camera.zoom))
            if self._view_keys[index] is not None and "Image" in view.viewer.layers:
                layer = view.viewer.layers["Image"]
                self._display_states[self._view_keys[index]] = {
                    "contrast_limits": tuple(layer.contrast_limits),
                    "gamma": layer.gamma,
                    "colormap": layer.colormap,
                    "opacity": layer.opacity,
                }
        if previous_pair is not None:
            self._camera_states[previous_pair] = cameras
        self._updating = True
        try:
            for view in self.views:
                view.viewer.layers.clear()
            self.point_layers.clear()
            for index, image in enumerate((self.session.fixed, self.session.moving)):
                view = self.views[index]
                key = None
                if image and Path(image.path).exists():
                    key = (
                        self._pair_id,
                        index,
                        image.path,
                        image.display_channel if image.display_channel is not None else image.channel,
                        image.fingerprint,
                        image.geometry.spacing,
                        image.geometry.origin,
                        image.geometry.shape,
                        json.dumps(image.reader_kws, sort_keys=True),
                    )
                    previous = self._view_keys[index]
                    if self._readers[index] is not None and (
                        previous is None
                        or previous[2] != image.path
                        or previous[4] != image.fingerprint
                        or previous[-2:] != key[-2:]
                    ):
                        self._readers[index].close()
                        self._readers[index] = None
                    reader = self._readers[index]
                    if reader is None:
                        reader = open_validation_reader(image)
                        self._readers[index] = reader
                    image.is_rgb = bool(reader.is_rgb)
                    if image.is_rgb:
                        image.channel_names = ["R", "G", "B"]
                    rgb = key[3] == "rgb" and image.is_rgb
                    arrays = validation_image_pyramid(reader, image.channel if rgb else int(key[3]), rgb=rgb)
                    limits = validation_contrast_limits(arrays)
                    settings = self._display_states.get(key)
                    if (
                        settings is None
                        and previous is not None
                        and previous[:5] == key[:5]
                        and previous[-2:] == key[-2:]
                    ):
                        settings = self._display_states.get(previous)
                    settings = settings or {"contrast_limits": limits}
                    layer = view.viewer.add_image(
                        arrays if len(arrays) > 1 else arrays[0],
                        multiscale=len(arrays) > 1,
                        rgb=rgb,
                        name="Image",
                        scale=image.geometry.spacing[::-1],
                        translate=image.geometry.origin[::-1],
                        units=("um", "um"),
                        **settings,
                    )
                    self._refresh_channels(index, self._chosen_image(index))
                elif self._readers[index] is not None:
                    self._readers[index].close()
                    self._readers[index] = None
                self._view_keys[index] = key
                layer = view.viewer.add_points(
                    np.empty((0, 2)),
                    name="Validation landmarks",
                    size=6 * max(image.geometry.spacing) if image else 6,
                    canvas_size_limits=(6, 40),
                    units=("um", "um"),
                )
                layer.mode = "select"
                layer.events.data.connect(partial(self._points_moved, index))
                layer.selected_data.events.active.connect(partial(self._point_selected, index))
                self.point_layers.append(layer)
                view.viewer.reset_view()
        finally:
            self._updating = False
        self._clear_pending()
        self._refresh_landmarks()
        self._load_mask_overlays()
        self._landmark_edit_mode()
        self._ensure_transform()
        if self._reuse:
            self._show_reused_point()
        if self._pair_id in self._camera_states:
            self._syncing = True
            try:
                for view, (center, zoom) in zip(self.views, self._camera_states[self._pair_id], strict=True):
                    view.viewer.scene.camera.center, view.viewer.scene.camera.zoom = center, zoom
            finally:
                self._syncing = False
            self._link_views_changed()
        else:
            QTimer.singleShot(0, self._reset_native_views)

    def _load_mask_overlays(self) -> None:
        for index, mask in enumerate((self.session.fixed_mask, self.session.moving_mask)):
            viewer = self.views[index].viewer
            if "Region labels" in viewer.layers:
                viewer.layers.remove("Region labels")
            if self._mask_readers[index] is not None:
                self._mask_readers[index].close()
                self._mask_readers[index] = None
            if mask is not None and Path(mask.path).exists():
                try:
                    reader = open_validation_reader(mask)
                    self._mask_readers[index] = reader
                    levels = validation_image_pyramid(reader, mask.channel, labels=True)
                except (OSError, ValueError) as exc:
                    self._set_status(f"Cannot display mask: {exc}")
                    continue
                viewer.add_labels(
                    levels if len(levels) > 1 else levels[0],
                    multiscale=len(levels) > 1,
                    name="Region labels",
                    opacity=0.35,
                    scale=mask.geometry.spacing[::-1],
                    translate=mask.geometry.origin[::-1],
                    units=("um", "um"),
                    visible=self.tabs.currentIndex() == 2,
                )
            self._select_native_layer(index)

    def _reset_native_views(self) -> None:
        if self._closing:
            return
        self._syncing = True
        try:
            for view in self.views:
                view.viewer.reset_view()
            zoom = min(view.viewer.scene.camera.zoom for view in self.views)
            images = (self.session.fixed, self.session.moving)
            loaded = [
                index for index, image in enumerate(images) if image is not None and self._readers[index] is not None
            ]
            if loaded:
                zoom = min(self.views[index].viewer.scene.camera.zoom for index in loaded)
            center = self.views[loaded[0] if loaded else 0].viewer.scene.camera.center
            for view in self.views:
                view.viewer.scene.camera.zoom = zoom
                if self.synchronize_zoom.isChecked():
                    view.viewer.scene.camera.center = center
        finally:
            self._syncing = False
        if self._active_candidate() is not None:
            self._link_views_changed()

    def _set_landmarks(self, landmarks: list[ValidationLandmark], text: str, sync_layers: bool = True) -> None:
        """Replace the selected pair's landmarks through the undo stack."""
        self.undo_stack.push(LandmarkCommand(self, self._pair_id, self.session.landmarks, landmarks, text, sync_layers))

    def _apply_landmarks(self, pair_id: str, landmarks: list[ValidationLandmark], sync_layers: bool = True) -> None:
        pair = next((pair for pair in self.study.pairs if pair.id == pair_id), None)
        if pair is None:
            return
        pair.session.landmarks = [point.model_copy() for point in landmarks]
        self.invalidate(pair_id)
        if pair_id == self._pair_id:
            self._refresh_landmarks(sync_layers)

    def _live_errors(self) -> dict[str, dict[str, Any]]:
        """Measure landmark residuals with the cached registration, without dense maps."""
        transform = self._current_transform()
        if transform is None or not self.session.landmarks or self.session.fixed is None or not self.session.moving:
            return {}
        try:
            exclusions = landmark_exclusions(self.session, [transform])
            rows, _ = landmark_errors(
                transform, self.session.landmarks, exclusions, landmark_warnings(self.session, [transform])
            )
        except (ValueError, RuntimeError):
            return {}
        return {row["id"]: row for row in rows}

    def _refresh_landmarks(self, sync_layers: bool = True) -> None:
        errors = self._live_errors()
        self._updating = True
        try:
            self.landmark_table.setRowCount(len(self.session.landmarks))
            for row, point in enumerate(self.session.landmarks):
                use = QTableWidgetItem()
                use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                use.setCheckState(Qt.CheckState.Checked if point.enabled else Qt.CheckState.Unchecked)
                self.landmark_table.setItem(row, 0, use)
                self.landmark_table.setItem(row, 1, QTableWidgetItem(point.id))
                for col, value in enumerate((*point.fixed, *point.moving), 2):
                    item = QTableWidgetItem(f"{value:.4f}")
                    item.setData(Qt.ItemDataRole.UserRole, float(value))
                    item.setToolTip(repr(float(value)))
                    self.landmark_table.setItem(row, col, item)
                self.landmark_table.setItem(row, 6, QTableWidgetItem(point.note))
                live = errors.get(point.id, {})
                source = point.source + (f" ({point.score:.2f})" if point.score is not None else "")
                error = (
                    f"{live['error_um']:.4g}"
                    if live.get("error_um") is not None
                    else live.get("excluded", "") or ("" if errors else "No registration loaded")
                )
                for col, value in ((7, source), (8, error)):
                    item = QTableWidgetItem(value)
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    item.setToolTip(live.get("warning", ""))
                    self.landmark_table.setItem(row, col, item)
            for index, layer in enumerate(self.point_layers if sync_layers else []):
                layer.data = np.asarray(
                    [p.fixed[::-1] if index == 0 else p.moving[::-1] for p in self.session.landmarks]
                ).reshape(-1, 2)
            for index, layer in enumerate(self.point_layers):
                layer.face_color = [
                    ("cyan" if p.source == "automatic" else "lime") if p.enabled else "gray"
                    for p in self.session.landmarks
                ] or "lime"
                labels = [p.id for p in self.session.landmarks]
                if index == 1 and errors:
                    labels = [
                        f"{p.id}: {errors[p.id]['error_um']:.3g} um"
                        if errors.get(p.id, {}).get("error_um") is not None
                        else p.id
                        for p in self.session.landmarks
                    ]
                layer.text = {"string": labels, "color": "white", "size": 10}
        finally:
            self._updating = False
        self._refresh_localization_label()
        self._update_pair_progress()
        self.reuse_btn.setEnabled(bool(reusable_points(self.study, self.study.pairs[self._pair_index])))

    def _landmark_edited(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        row, col = item.row(), item.column()
        if not 0 <= row < len(self.session.landmarks) or col > 6:
            return
        point = self.session.landmarks[row]
        try:
            if col == 0:
                update: dict[str, Any] = {"enabled": item.checkState() == Qt.CheckState.Checked}
            elif col == 1:
                update = {"id": item.text().strip()}
            elif col == 6:
                update = {"note": item.text()}
            else:
                value = float(item.text())
                target = "fixed" if col < 4 else "moving"
                coordinates = list(getattr(point, target))
                coordinates[(col - 2) % 2] = value
                update = {target: tuple(coordinates)}
            edited = ValidationLandmark.model_validate({**point.model_dump(), **update})
            landmarks = [edited if i == row else p for i, p in enumerate(self.session.landmarks)]
            ValidationSession(landmarks=landmarks)  # check identifiers before recording the edit
        except ValueError as exc:
            self._set_status(f"Invalid landmark edit: {exc}")
            self._refresh_landmarks()
            return
        self._set_landmarks(landmarks, "Edit landmark")

    def _points_moved(self, index: int, _event: Any = None) -> None:
        if self._updating:
            return
        action = getattr(_event, "action", None)
        if action in ("changing", "adding", "removing"):
            return
        data = self.point_layers[index].data
        if action == "removed":
            removed = {int(i) for i in getattr(_event, "data_indices", ())}
            if len(data) + len(removed) == len(self.session.landmarks):
                landmarks = [p for i, p in enumerate(self.session.landmarks) if i not in removed]
                self._set_landmarks(landmarks, "Delete landmark")
                return
        if len(data) != len(self.session.landmarks):
            if len(data) > len(self.session.landmarks):
                self._set_status("Use Add landmark to add points to both images.")
            self._refresh_landmarks()
            return
        pairs = [p.model_copy() for p in self.session.landmarks]
        for point, yx in zip(pairs, data, strict=True):
            setattr(point, "fixed" if index == 0 else "moving", tuple(float(v) for v in yx[::-1]))
        self._set_landmarks(pairs, "Move landmark", sync_layers=False)

    def _point_selected(self, index: int, _event: Any = None) -> None:
        if not self._updating and self.point_layers[index].selected_data:
            self.landmark_table.selectRow(min(self.point_layers[index].selected_data))

    def focus_landmark(self) -> None:
        """Focus both native views on the same independent anatomical landmark."""
        if self._updating:
            return
        row = self.landmark_table.currentRow()
        if 0 <= row < len(self.session.landmarks):
            self._updating = True
            try:
                point = self.session.landmarks[row]
                coordinates = (point.fixed, point.moving)
                for view, layer, xy in zip(self.views, self.point_layers, coordinates, strict=True):
                    view.viewer.scene.camera.center = (0, xy[1], xy[0])
                    layer.selected_data = {row}
            finally:
                self._updating = False

    def _active_candidate(self) -> ValidationCandidate | None:
        candidates = self.session.candidates
        if not candidates:
            return None
        selected = self._selected_candidates.get(self._pair_id)
        return next((c for c in candidates if c.id == selected), candidates[0])

    def _transform_key(self) -> tuple | None:
        if self.session.fixed is None or self.session.moving is None:
            return None
        candidate = self._active_candidate()
        if candidate is None:
            if self._pair_status() == "unregistered":
                return None
            candidate = IDENTITY
        return (
            self._pair_id,
            candidate.id,
            candidate.fingerprint,
            self.session.fixed.geometry.model_dump_json(),
            self.session.moving.geometry.model_dump_json(),
        )

    def _current_transform(self) -> ValidationTransform | None:
        """Return the selected registration for navigation and live errors, if loaded."""
        key = self._transform_key()
        if key is None:
            return None
        if key[1] == IDENTITY.id:
            return self._transforms.setdefault(key, ValidationTransform(IDENTITY, matrix=np.eye(3)))
        return self._transforms.get(key)

    def _ensure_transform(self) -> None:
        """Load the selected registration once in the background; views stay physically linked meanwhile."""
        key = self._transform_key()
        candidate = self._active_candidate()
        if key is None or candidate is None or key in self._transforms or key in self._transform_errors:
            self._update_link_label()
            return
        if any(getattr(worker, "_validation_key", None) == key for worker in self._transform_workers):
            return
        session = self.session.model_copy(deep=True)
        worker = create_worker(
            load_validation_transform, candidate.model_copy(), session, _start_thread=False, _ignore_errors=True
        )
        worker._validation_key = key
        worker.returned.connect(partial(self._transform_loaded, key))
        worker.errored.connect(partial(self._transform_failed, key))
        worker.finished.connect(partial(self._worker_finished, self._transform_workers, worker))
        self._transform_workers.append(worker)
        self._update_link_label()
        worker.start()

    def _transform_loaded(self, key: tuple, transform: ValidationTransform) -> None:
        if self._closing:
            return
        self._transforms[key] = transform
        if key == self._transform_key():
            self._update_link_label()
            self._refresh_landmarks(sync_layers=False)
            self._link_views_changed()

    def _transform_failed(self, key: tuple, error: Exception) -> None:
        if self._closing:
            return
        self._transform_errors[key] = str(error)
        if key == self._transform_key():
            self._update_link_label()
            self._refresh_landmarks(sync_layers=False)

    def _worker_finished(self, workers: list[Any], worker: Any) -> None:
        if worker in workers:
            workers.remove(worker)
        if self._closing and not self._workers and not self._transform_workers and not self._assist_workers:
            self.close()

    def _update_link_label(self) -> None:
        candidate = self._active_candidate()
        key = self._transform_key()
        if candidate is None:
            text = "Link views in physical coordinates"
        elif key in self._transforms:
            text = f"Link views through {candidate.name}"
        elif key in self._transform_errors:
            text = "Link views in physical coordinates (registration unavailable)"
            self.synchronize_zoom.setToolTip(self._transform_errors[key])
        else:
            text = f"Link views through {candidate.name} (loading...)"
        self.synchronize_zoom.setText(text)

    def _linked_camera(self, index: int) -> tuple[tuple[float, float], float] | None:
        """Map one view's center and zoom to the other view through the selected registration."""
        source = self.views[index].viewer.scene.camera
        xy = np.array([source.center[-1], source.center[-2]], dtype=float)
        transform = self._current_transform() if self._active_candidate() is not None else None
        if transform is None:
            return (float(xy[0]), float(xy[1])), source.zoom
        try:
            if index == 0:
                fixed_xy, target = xy, transform.map_points(xy[None])[0]
            else:
                initial = np.array(self.views[0].viewer.scene.camera.center[-1:-3:-1], dtype=float)
                fixed_xy = target = transform.inverse_points(xy[None], initial[None])[0]
            step = 4 * max(self.session.fixed.geometry.spacing)
            scale = float(np.sqrt(abs(np.linalg.det(transform.jacobian_at(fixed_xy[None], step)[0]))))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return None
        if not np.isfinite(target).all() or not np.isfinite(scale) or scale <= 0:
            return None
        scale = 1.0 if abs(scale - 1) < 1e-6 else scale
        zoom = source.zoom / scale if index == 0 else source.zoom * scale
        return (float(target[0]), float(target[1])), zoom

    def _sync_zoom(self, index: int, _event: Any = None) -> None:
        if (
            self._syncing
            or self._updating
            or self._trials.active
            or len(self.views) != 2
            or not self.synchronize_zoom.isChecked()
        ):
            return
        linked = self._linked_camera(index)
        if linked is None:
            return
        (x, y), zoom = linked
        self._syncing = True
        try:
            camera = self.views[1 - index].viewer.scene.camera
            camera.zoom = zoom
            camera.center = (*camera.center[:-2], y, x)
        finally:
            self._syncing = False

    def _link_views_changed(self, _state: int = 0) -> None:
        if self.synchronize_zoom.isChecked():
            self._sync_zoom(0 if self.session.fixed is not None else 1)

    def _select_native_layer(self, index: int, _event: Any = None) -> None:
        if self._updating or self._selecting_layer or index >= len(self.point_layers):
            return
        viewer = self.views[index].viewer
        editing = self._adding_pair or self.edit_landmarks.isChecked()
        layer = self.point_layers[index] if editing else viewer.layers["Image"] if "Image" in viewer.layers else None  # noqa: SIM401 - LayerList is not a mapping.
        if viewer.layers.selection.active is not layer:
            self._selecting_layer = True
            try:
                viewer.layers.selection.active = layer
            finally:
                self._selecting_layer = False

    def _landmark_edit_mode(self, _state: int = 0) -> None:
        if not self.add_btn.isChecked():
            self._adding_pair = False
            self._reuse = []
            self._clear_pending()
        for layer in self.point_layers:
            layer.mode = "pan_zoom" if self._adding_pair else "select"
        if hasattr(self, "_cancel_shortcut"):
            self._cancel_shortcut.setEnabled(self._adding_pair)
        for index in range(len(self.views)):
            self._select_native_layer(index)

    def _show_pending(self, index: int, xy: tuple[float, float] | None, name: str = "Pending landmark") -> None:
        viewer = self.views[index].viewer
        if name in viewer.layers:
            viewer.layers.remove(name)
        if xy is None:
            return
        image = self.session.fixed if index == 0 else self.session.moving
        self._updating = True
        try:
            viewer.add_points(
                np.array([xy[::-1]]),
                name=name,
                size=6 * max(image.geometry.spacing) if image else 6,
                canvas_size_limits=(8, 40),
                face_color="transparent",
                border_color="yellow" if name == "Pending landmark" else "cyan",
                border_width=0.3,
                units=("um", "um"),
            )
        finally:
            self._updating = False
        self._select_native_layer(index)

    def _clear_pending(self) -> None:
        self._pending_pair, self._suggestion = None, None
        self._assist_generation += 1
        if hasattr(self, "_skip_shortcut"):
            self._skip_shortcut.setEnabled(False)
        for shortcut in self._accept_shortcuts:
            shortcut.setEnabled(False)
        for index in range(len(self.views)):
            for name in ("Pending landmark", "Suggested landmark"):
                if name in self.views[index].viewer.layers:
                    self.views[index].viewer.layers.remove(name)

    def _cursor_changed(self, index: int | None, _event: Any = None) -> None:
        view = self.result_view if index is None else self.views[index]
        label = self.result_coordinates if index is None else self.coordinate_labels[index]
        y, x = view.viewer.cursor.position[-2:]
        label.setText(f"X: {x:.6g} um, Y: {y:.6g} um")

    def on_panzoom(self) -> None:
        """Disable adding/removing landmarks and activate the pan/zoom mode."""
        # self.edit_landmarks.setChecked(False)

    def begin_pair(self) -> None:
        """Start adding landmarks; no transformed location is inserted as evidence without confirmation."""
        if not self.session.fixed or not self.session.moving:
            self._set_status("Add an image pair in Inputs before annotating.")
            self.pan_btn.setChecked(True)
            return
        self.add_btn.setChecked(True)
        self._adding_pair = True
        self._reuse = []
        self._clear_pending()
        self.tabs.setCurrentIndex(1)
        self._landmark_edit_mode()
        self._set_status(
            "Click the independent landmark in the fixed image, then its counterpart in moving. Press Esc to stop."
        )

    def cancel_pair(self) -> None:
        """Stop adding landmarks and discard an incomplete pair, or stop localization trials."""
        if self._trials.active:
            self._trials.stop()
            return
        if self._adding_pair:
            self._adding_pair = False
            self.pan_btn.setChecked(True)
            self._landmark_edit_mode()
            self._set_status("Stopped adding landmarks.")

    def _pair_click(self, index: int, _viewer: Any, event: Any) -> None:
        if self._trials.active:
            if event.type == "mouse_press" and event.button == 1:
                self._trials.click(index, tuple(float(v) for v in event.position[-2:][::-1]))
            return
        if not self._adding_pair or event.type != "mouse_press" or event.button != 1:
            return
        xy = tuple(float(v) for v in event.position[-2:][::-1])
        image = self.session.fixed if index == 0 else self.session.moving
        if image is None or not image.geometry.contains(np.array(xy)):
            self._set_status("Click inside the image to place a landmark.")
            return
        if self._reuse:
            if index == self._reuse_index:
                self._set_status("This point is already placed here. Click its counterpart in the other image.")
                return
            placed = self._reuse[0][1]
            self._add_landmark(
                ValidationLandmark(fixed=placed, moving=xy)
                if self._reuse_index == 0
                else ValidationLandmark(fixed=xy, moving=placed)
            )
        elif index == 0:
            self._clear_pending()
            self._pending_pair = xy
            self._show_pending(0, xy)
            if self.assist.isChecked():
                self._suggest(xy)
            else:
                self._set_status("Now click the corresponding landmark in the moving image.")
        elif self._pending_pair is not None:
            self._add_landmark(ValidationLandmark(fixed=self._pending_pair, moving=xy))
        else:
            self._set_status("Click the fixed image first.")

    def _add_landmark(self, landmark: ValidationLandmark) -> None:
        self._clear_pending()
        if self._reuse:
            # The same identifier marks the same feature across pairs.
            source, _xy = self._reuse.pop(0)
            landmark = landmark.model_copy(update={"id": source.id, "note": source.note})
            self._set_landmarks([*self.session.landmarks, landmark], "Reuse point")
            self._continue_reuse()
            return
        self._set_landmarks([*self.session.landmarks, landmark], "Add landmark")
        self.landmark_table.selectRow(len(self.session.landmarks) - 1)
        self._landmark_edit_mode()
        self._set_status(
            f"Landmark {landmark.id} added ({landmark.source}). Click the next fixed landmark or press Esc."
        )

    def _assist_sizes(self) -> tuple[float, float]:
        spacing = max(self.session.fixed.geometry.spacing)
        return (
            self.assist_template.value() or 48 * spacing,
            self.assist_search.value() or 24 * spacing,
        )

    def _suggest(self, fixed_xy: tuple[float, float]) -> None:
        """Search the moving image for the fixed content near the registration's prediction."""
        transform = self._current_transform()
        if transform is None:
            self._set_status(
                "This pair has no registration to search through; click the moving image to place the point."
                if self._pair_status() == "unregistered"
                else "The registration is still loading; click the moving image to place the point."
            )
            return
        template_um, search_um = self._assist_sizes()
        fixed, moving = self.session.fixed.model_copy(), self.session.moving.model_copy()
        generation = self._assist_generation

        def run() -> TemplateMatch:
            readers = [open_validation_reader(fixed), open_validation_reader(moving)]
            try:
                return match_through_transform(
                    readers[0].get_channel(fixed.channel, split_rgb=True),
                    fixed.geometry,
                    readers[1].get_channel(moving.channel, split_rgb=True),
                    moving.geometry,
                    transform,
                    fixed_xy,
                    template_um,
                    search_um,
                )
            finally:
                for reader in readers:
                    reader.close()

        worker = create_worker(run, _start_thread=False, _ignore_errors=True)
        worker.returned.connect(partial(self._suggestion_ready, generation))
        worker.errored.connect(lambda exc: self._set_status(f"Suggestion failed: {exc}"))
        worker.finished.connect(partial(self._worker_finished, self._assist_workers, worker))
        self._assist_workers.append(worker)
        self._set_status("Searching the moving image for the clicked content...")
        worker.start()

    def _suggestion_ready(self, generation: int, match: TemplateMatch) -> None:
        if generation != self._assist_generation or self._closing or self._pending_pair is None:
            return
        if not match.ok or match.reason or match.score is None or match.score < 0.5:
            reason = match.reason or (f"correlation {match.score:.2f} is below 0.5" if match.score is not None else "")
            self._set_status(f"No reliable suggestion ({reason}). Click the moving image to place the point.")
            return
        self._suggestion = match
        for shortcut in self._accept_shortcuts:
            shortcut.setEnabled(True)
        self._show_pending(1, match.moving_xy, "Suggested landmark")
        self._updating = True
        try:
            self.views[1].viewer.scene.camera.center = (0, match.moving_xy[1], match.moving_xy[0])
        finally:
            self._updating = False
        self._set_status(
            f"Suggested moving point, correlation {match.score:.2f}. Press Enter to accept, "
            "or click the moving image to place it yourself."
        )

    def accept_suggestion(self) -> None:
        """Store the template-matching suggestion as an assisted landmark."""
        if self._suggestion is None or self._pending_pair is None:
            return
        match = self._suggestion
        self._add_landmark(
            ValidationLandmark(fixed=self._pending_pair, moving=match.moving_xy, source="assisted", score=match.score)
        )

    def detect_landmarks(self) -> None:
        """Propose automatic landmarks through the selected registration; they are added for review."""
        if not self.session.fixed or not self.session.moving:
            self._set_status("Add an image pair in Inputs before detecting landmarks.")
            return
        if self._assist_workers:
            return
        transform = self._current_transform()
        if transform is None:
            self._set_status(
                "This pair has no registration. Add one, or use Compare as aligned in Inputs."
                if self._pair_status() == "unregistered"
                else "The registration is still loading. Try again in a moment."
            )
            return
        from image2image.utils.validation_auto import detect_landmarks

        template_um, search_um = self._assist_sizes()
        session, pair_id = self.session.model_copy(deep=True), self._pair_id
        self._detect_cancel = Event()
        worker = create_worker(
            detect_landmarks,
            session,
            transform,
            max_points=self.detect_count.value(),
            template_um=template_um,
            search_um=search_um,
            cancel=self._detect_cancel,
            progress=lambda text: self.progress_changed.emit(self._generation, text),
            _start_thread=False,
            _ignore_errors=True,
        )
        worker.returned.connect(partial(self._landmarks_detected, pair_id, session))
        worker.errored.connect(
            lambda exc: self._set_status(
                "Detection cancelled." if isinstance(exc, AnalysisCancelled) else f"Detection failed: {exc}"
            )
        )
        worker.finished.connect(partial(self._worker_finished, self._assist_workers, worker))
        worker.finished.connect(lambda: self.detect_btn.setEnabled(True))
        self._assist_workers.append(worker)
        self.detect_btn.setEnabled(False)
        self._set_status("Detecting landmarks...")
        worker.start()

    def _landmarks_detected(
        self, pair_id: str, before: ValidationSession, result: tuple[list[ValidationLandmark], dict]
    ) -> None:
        """Add detected landmarks, unless the pair they were measured on has changed since."""
        if self._closing:
            return

        def inputs(session: ValidationSession) -> tuple:
            images = [(image_key(image), image.geometry) for image in (session.fixed, session.moving) if image]
            return images, [point.id for point in session.landmarks]

        landmarks, summary = result
        if pair_id != self._pair_id or inputs(self.session) != inputs(before):
            self._set_status("Images or landmarks changed during detection; detect again to add automatic landmarks.")
            return
        if not landmarks:
            self._set_status(summary.get("reason") or "No reliable matches were found.", "No landmarks detected")
            return
        self._set_landmarks([*self.session.landmarks, *landmarks], "Detect landmarks")
        outliers = sum(not point.enabled for point in landmarks)
        self._set_status(
            "Review them in the table and viewers: Del removes selected rows and Ctrl+Z removes them all. "
            "Automatic landmarks are reported separately from manual and assisted ones.",
            f"Added {len(landmarks)} automatic landmarks ({outliers} outliers unticked)",
        )

    def remove_automatic(self) -> None:
        """Delete every automatic landmark of the selected image pair."""
        kept = [point for point in self.session.landmarks if point.source != "automatic"]
        if len(kept) != len(self.session.landmarks):
            self._set_landmarks(kept, "Remove automatic landmarks")

    def delete_pair(self) -> None:
        """Remove the selected landmarks from both native views."""
        rows = {index.row() for index in self.landmark_table.selectionModel().selectedRows()}
        if not rows and self.landmark_table.currentRow() >= 0:
            rows = {self.landmark_table.currentRow()}
        if rows:
            landmarks = [p for i, p in enumerate(self.session.landmarks) if i not in rows]
            self._set_landmarks(landmarks, "Delete landmark" if len(rows) == 1 else "Delete landmarks")

    def choose_landmarks(self) -> None:
        """Import paired CSV annotations, retaining existing pairs with distinct IDs."""
        path, _ = QFileDialog.getOpenFileName(self, "Import independent landmarks", "", "Landmarks (*.csv)")
        if path:

            def load() -> None:
                swap = landmarks_csv_reversed(path, self.session)
                if swap and not hp.confirm(
                    self,
                    "This file lists the images in the opposite order. Import it with its fixed and moving "
                    "coordinates exchanged?",
                ):
                    return
                points = import_validation_landmarks(path, self.session, self.session.landmark_units, swap=swap)
                landmarks, renames = merge_landmarks(self.session.landmarks, points)
                self._set_landmarks(landmarks, "Import landmarks")
                message = f"Imported {len(points)} landmark(s)."
                if renames:
                    message += " Renamed duplicate IDs: " + ", ".join(f"{a} to {b}" for a, b in renames.items()) + "."
                self._set_status(message)

            self._try(load)

    def choose_landmark_export(self) -> None:
        """Export all paired coordinates using the CSV unit selector."""
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export landmarks ({self.session.landmark_units})", "landmarks.csv", "CSV (*.csv)"
        )
        if path:
            self._try(partial(export_validation_landmarks, path, self.session))

    def choose_mask(self, index: int) -> None:
        """Load a label mask and explicitly confirm its physical geometry."""
        path, _ = QFileDialog.getOpenFileName(self, "Choose integer-label mask")
        if not path:
            return
        mask = self._try(partial(inspect_validation_image, path))
        if mask is None:
            return
        image = self.session.fixed if index == 0 else self.session.moving
        if image and mask.geometry.shape == image.geometry.shape:
            mask.geometry = image.geometry.model_copy()
        if self._confirm_calibration(mask, force=True):
            self._try(partial(self.set_mask, index, mask))

    def _confirm_calibration(self, image: ValidationImage, force: bool = False) -> bool:
        if image.calibration_confirmed and not force:
            return True
        dlg = QDialog(self)
        dlg.setWindowTitle("Confirm physical calibration")
        form = hp.make_form_layout(parent=dlg)
        form.addRow(
            hp.make_label(dlg, f"{Path(image.path).name}\nConfirm the native physical geometry in um.", wrap=True)
        )
        controls = []
        for name, value in zip(
            ("Spacing X (um)", "Spacing Y (um)", "Origin X (um)", "Origin Y (um)"),
            (*image.geometry.spacing, *image.geometry.origin),
            strict=True,
        ):
            control = hp.make_double_spin_box(
                dlg, minimum=0.000001 if name.startswith("Spacing") else -1e9, maximum=1e9, value=value, n_decimals=6
            )
            controls.append(control)
            form.addRow(name, control)
        form.addRow(
            hp.make_h_layout(
                hp.make_btn(dlg, "Use geometry", func=dlg.accept), hp.make_btn(dlg, "Cancel", func=dlg.reject)
            )
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        values = [c.value() for c in controls]
        image.geometry = ImageGeometry(shape=image.geometry.shape, spacing=tuple(values[:2]), origin=tuple(values[2:]))
        image.calibration_source, image.calibration_confirmed = "user", True
        return True

    def set_mask(self, index: int, mask: ValidationImage) -> None:
        """Attach a calibrated mask and initialize matching labels from the analysis preview."""
        reader = open_validation_reader(mask)
        try:
            array = reader.get_channel(mask.channel, split_rgb=True)
            if array.ndim != 2 or array.dtype.kind not in "bui":
                raise ValueError("Masks must be 2D nonnegative integer labels.")
        finally:
            reader.close()
        self.invalidate()
        setattr(self.session, "fixed_mask" if index == 0 else "moving_mask", mask)
        image = self.session.fixed if index == 0 else self.session.moving
        others = [
            (pair, pair_keys(pair).index(image_key(image)))
            for pair in self.study.pairs
            if image is not None and pair.id != self._pair_id and image_key(image) in pair_keys(pair)
        ]
        if others and hp.confirm(self, f"Use this mask in the other {len(others)} pair(s) with {image_name(image)}?"):
            for pair, role in others:
                setattr(pair.session, "fixed_mask" if role == 0 else "moving_mask", mask.model_copy(deep=True))
                self._drop_result(pair.id)
        else:
            others = []

        def sampled_labels(image: ValidationImage) -> set[int]:
            if not Path(image.path).exists():
                return set()  # Analysis reports the missing file.
            grid = analysis_grid(ValidationSession(fixed=image, max_pixels=250_000))
            pixels, _ = sample_image(image, grid, labels=True)
            return {int(v) for v in np.unique(pixels) if v > 0}

        labels = sampled_labels(mask)
        for session, role in ((self.session, index), *((pair.session, role) for pair, role in others)):
            other = session.moving_mask if role == 0 else session.fixed_mask
            if other is not None:
                session.mask_pairs = [
                    MaskCorrespondence(name=str(v), fixed_label=v, moving_label=v)
                    for v in sorted(labels & sampled_labels(other))
                ]
        self._refresh_inputs()
        self._load_mask_overlays()
        self._set_status(
            "Mask loaded. Default label pairs use sampled labels; add small or missing regions explicitly."
        )

    def _refresh_masks(self) -> None:
        self._updating = True
        try:
            self.mask_table.setRowCount(len(self.session.mask_pairs))
            for row, pair in enumerate(self.session.mask_pairs):
                for col, value in enumerate((pair.name, pair.fixed_label, pair.moving_label)):
                    self.mask_table.setItem(row, col, QTableWidgetItem(str(value)))
        finally:
            self._updating = False

    def _mask_edited(self, _item: QTableWidgetItem) -> None:
        if self._updating:
            return
        try:
            self.session.mask_pairs = [
                MaskCorrespondence(
                    name=self.mask_table.item(row, 0).text(),
                    fixed_label=int(self.mask_table.item(row, 1).text()),
                    moving_label=int(self.mask_table.item(row, 2).text()),
                )
                for row in range(self.mask_table.rowCount())
            ]
            self.invalidate()
        except ValueError as exc:
            self._set_status(f"Invalid label pair: {exc}")
        self._refresh_masks()

    def add_mask_pair(self) -> None:
        """Add an editable positive label correspondence."""
        label = max([p.fixed_label for p in self.session.mask_pairs] or [0]) + 1
        self.session.mask_pairs = [
            *self.session.mask_pairs,
            MaskCorrespondence(name=str(label), fixed_label=label, moving_label=label),
        ]
        self.invalidate()
        self._refresh_masks()

    def delete_mask_pair(self) -> None:
        """Remove the selected anatomical correspondence."""
        row = self.mask_table.currentRow()
        if row >= 0:
            self.session.mask_pairs = [p for i, p in enumerate(self.session.mask_pairs) if i != row]
            self.invalidate()
            self._refresh_masks()

    def clear_masks(self) -> None:
        """Clear mask evidence without deleting input files."""
        if (self.session.fixed_mask or self.session.moving_mask) and not hp.confirm(
            self, "Clear both masks and their label pairs for this image pair? Mask files are not changed."
        ):
            return
        self.session.fixed_mask = self.session.moving_mask = None
        self.session.mask_pairs = []
        self.invalidate()
        self._refresh_inputs()
        self._load_mask_overlays()

    def start_analysis(self) -> None:
        """Analyze a frozen input snapshot outside the Qt thread."""
        self._start_analysis(all_pairs=False)

    def start_analysis_all(self) -> None:
        """Analyze pairs with evidence sequentially, with independent outcomes."""
        self._start_analysis(all_pairs=True)

    def _start_analysis(self, all_pairs: bool) -> None:
        if self._workers:
            return
        pairs = [self.study.pairs[self._pair_index]]
        if all_pairs:
            moving_keys = registered_moving_keys(self.study)
            pairs = [pair for pair in self.study.pairs if is_analyzable(pair, pair_status(pair, moving_keys))]
            if not pairs:
                self._set_status(
                    "No pair has a registration, landmarks or masks. Use Analyze pair for the selected pair."
                )
                return
        elif self._pair_status() == "unregistered":
            self._set_status("This pair has no registration. Add one, or use Compare as aligned in Inputs.")
            return
        force = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        if all_pairs and not force:
            pairs = [pair for pair in pairs if pair.id not in self._results]
            if not pairs:
                self._set_status("Every image pair has current results. Hold Shift and click Analyze all to repeat.")
                return
        for pair in pairs:
            for image in (pair.session.fixed, pair.session.moving):
                if image is not None and not self._confirm_calibration(image):
                    return
        self._generation += 1
        for pair in pairs:
            self._drop_result(pair.id)
        self._clear_result_widgets("Analyzing available evidence...")
        generation = self._generation
        self._cancel = Event()
        directory = TemporaryDirectory(prefix="i2validate-")
        snapshot = (
            ValidationStudy(pairs=[pair.model_copy(deep=True) for pair in pairs])
            if all_pairs
            else self.session.model_copy(deep=True)
        )
        worker = create_worker(
            analyze_validation_study if all_pairs else analyze_validation_session,
            snapshot,
            directory.name,
            self._cancel,
            lambda text: self.progress_changed.emit(generation, text),
            _start_thread=False,
            _ignore_errors=True,
        )
        if all_pairs:
            worker.returned.connect(partial(self.accept_study_analysis, generation, directory))
        else:
            worker.returned.connect(partial(self.accept_analysis, generation, directory, pair_id=self._pair_id))
        worker.errored.connect(partial(self._analysis_error, generation, pair_id=None if all_pairs else self._pair_id))
        worker.finished.connect(partial(self._analysis_finished, worker, directory))
        self._workers.append(worker)
        self.run_btn.setEnabled(False)
        self.run_all_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self._update_actions()
        self._set_status(
            "Loading registration definitions..." if self.session.candidates else "Analyzing aligned images..."
        )
        worker.start()

    def accept_analysis(
        self, generation: int, directory: TemporaryDirectory, result: ValidationAnalysis, pair_id: str | None = None
    ) -> None:
        """Publish only results belonging to the current input generation."""
        if generation != self._generation or self._cancel.is_set() or self._closing:
            return
        pair_id = pair_id or self._pair_id
        self._results[pair_id] = result
        self._directories[pair_id] = directory
        self.export_btn.setEnabled(True)
        if pair_id == self._pair_id:
            self._display_analysis()
            self.tabs.setCurrentIndex(3)
        else:
            self._update_pair_progress()
        self._set_status("Analysis complete. Results describe the supplied evidence and sampled spatial resolution.")

    def accept_study_analysis(self, generation: int, directory: TemporaryDirectory, result: StudyAnalysis) -> None:
        """Publish a completed study only if its input generation is still current."""
        if generation != self._generation or self._cancel.is_set() or self._closing:
            return
        for pair in result.pairs:
            if pair.analysis is not None:
                self._results[pair.pair_id] = pair.analysis
                self._directories[pair.pair_id] = directory
            else:
                self._failures[pair.pair_id] = pair.error
        measured = [pair.pair_id for pair in result.pairs if pair.analysis is not None]
        if measured and self._pair_id not in {*self._results, *self._failures}:
            # The selected pair was skipped, so open one that has something to show.
            self._show_pair(next(i for i, pair in enumerate(self.study.pairs) if pair.id == measured[0]))
        else:
            self._display_analysis()
        self.tabs.setCurrentIndex(3)
        failures = sum(bool(pair.error) for pair in result.pairs)
        self._set_status(
            f"Study analysis complete: {len(result.pairs) - failures} pair(s) completed, {failures} failed."
        )

    def _display_analysis(self) -> None:
        self._clear_result_widgets(
            self._failures.get(self._pair_id, "Analyze this pair to see available measurements.")
        )
        self.analysis = self._results.get(self._pair_id)
        self._result_directory = self._directories.get(self._pair_id)
        if self.analysis is None:
            return
        self._fit_result_view = True
        self._update_result_visibility()
        rows = comparison_rows(self.analysis)
        eligible = any(values["validation_eligible"] for values in rows)
        self._fill_table(
            self.summary_table,
            [
                (
                    values["candidate"],
                    f"{values['validation_count']}/{values['validation_eligible']}" if eligible else None,
                    values["validation_mean_um"],
                    values["validation_median_um"],
                    values["validation_rms_um"],
                    values["validation_p95_um"],
                    values["validation_maximum_um"],
                    values["automatic_median_um"],
                    values["residual_map_median_um"],
                )
                for values in rows
            ],
        )
        measured = any(not self.summary_table.isColumnHidden(col) for col in range(1, self.summary_table.columnCount()))
        self.summary_title.setVisible(measured)
        self.summary_table.setVisible(measured)
        with hp.qt_signals_blocked(self.result_candidate):
            self.result_candidate.clear()
            for candidate in self.analysis.candidates:
                self.result_candidate.addItem(candidate.name, candidate.id)
            selected = self.result_candidate.findData(self._selected_candidates.get(self._pair_id))
            self.result_candidate.setCurrentIndex(max(selected, 0))
        self.result_candidate.setVisible(len(self.analysis.candidates) > 1)
        self.show_result()

    def _analysis_error(self, generation: int, error: Exception, pair_id: str | None = None) -> None:
        if generation == self._generation and not self._closing:
            self._set_status(
                "Analysis cancelled." if isinstance(error, AnalysisCancelled) else f"Analysis failed: {error}"
            )
            if pair_id and not isinstance(error, AnalysisCancelled):
                self._failures[pair_id] = str(error)
                if pair_id == self._pair_id:
                    self._display_analysis()
                else:
                    self._update_pair_progress()

    def _analysis_finished(self, worker: Any, directory: TemporaryDirectory) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        if directory not in self._directories.values():
            directory.cleanup()
        self.run_btn.setEnabled(True)
        self.run_all_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._update_actions()
        if self._cancel.is_set() and not self._closing:
            self._set_status("Analysis cancelled. Inputs are ready for a new run.")
        if self._closing and not self._transform_workers and not self._assist_workers:
            self.close()

    def cancel_analysis(self) -> None:
        """Request cancellation at the next bounded processing step."""
        self._cancel.set()
        self._generation += 1
        self._set_status("Cancelling analysis...")

    def _show_progress(self, generation: int, text: str) -> None:
        if generation == self._generation and not self._closing:
            self._set_status(text)

    @staticmethod
    def _format(value: Any) -> str:
        return "Unavailable" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)

    def _tab_changed(self, index: int) -> None:
        if index:
            self.tabs.widget(index).layout().insertWidget(0, self.pair_bar)
        self._update_pair_progress()  # The tabs offer different pairs.
        self._update_view_stack()
        if index != 1:
            self.pan_btn.setChecked(True)
        for view in self.views:
            if "Region labels" in view.viewer.layers:
                view.viewer.layers["Region labels"].visible = index == 2

    def _error_labels_changed(self, checked: bool) -> None:
        viewer = self.result_view.viewer
        if "Validation error (um)" in viewer.layers:
            viewer.layers["Validation error (um)"].text.visible = checked

    def _show_error_summary(self, result: CandidateAnalysis) -> None:
        evaluated = int(result.validation.get("count", 0))
        eligible = int(result.validation.get("eligible", 0))
        total = len(self._rows(result, automatic=False))
        counts = (
            f"{evaluated}/{eligible} eligible landmarks evaluated; {total} supplied, {total - eligible} excluded, "
            f"{eligible - evaluated} not evaluated."
        )
        statistics = "; ".join(
            f"{label}: {self._format(result.validation.get(key))} um"
            for key, label in (
                ("mean", "Mean"),
                ("median", "Median"),
                ("rms", "RMS"),
                ("p95", "P95"),
                ("maximum", "Max"),
            )
        )
        self._set_message(self.validation_summary, counts + "\n" + statistics, "Measured positional errors")
        self.validation_legend.show()

    def _add_native_moving(self, viewer: Any) -> None:
        """Show the native moving image as context for moving-frame point measurements."""
        image = self.session.moving
        if image is None or self._readers[1] is None:
            return
        display = image.display_channel if image.display_channel is not None else image.channel
        rgb = display == "rgb" and image.is_rgb
        levels = validation_image_pyramid(self._readers[1], image.channel if rgb else int(display), rgb=rgb)
        viewer.add_image(
            levels if len(levels) > 1 else levels[0],
            multiscale=len(levels) > 1,
            rgb=rgb,
            name="Native moving",
            scale=image.geometry.spacing[::-1],
            translate=image.geometry.origin[::-1],
            units=("um", "um"),
            contrast_limits=validation_contrast_limits(levels),
        )

    def _add_point_errors(self, viewer: Any, points: list[dict[str, Any]], name: str, maximum: float) -> float:
        """Draw moving-frame residual points and arrows; return the shared color limit."""
        grid = self.analysis.grid
        data = np.array([[p["moving_y"], p["moving_x"]] for p in points])
        errors = np.array([p["error_um"] for p in points])
        error_limit = maximum if maximum > 0 else 1.0
        layer = viewer.add_points(
            data,
            name=name,
            features={"error_um": errors, "landmark_id": [point["id"] for point in points]},
            face_color="error_um",
            face_colormap="magma",
            face_contrast_limits=(0, error_limit),
            size=6 * max(grid.spacing),
            canvas_size_limits=(6, 40),
            units=("um", "um"),
            text={
                "string": "{landmark_id}: {error_um:.4g} um",
                "visible": self.error_labels.isChecked(),
                "size": max(11, THEMES.get_font_size()),
                "color": "white",
                "anchor": "upper_left",
                "translation": (4 * max(grid.spacing), 4 * max(grid.spacing)),
            },
        )
        layer.face_colorbar.visible = True
        layer.face_colorbar.position = "top_right"
        layer.face_colorbar.font_size = max(11, THEMES.get_font_size())
        vectors = np.stack((data, np.array([[p["dy_um"], p["dx_um"]] for p in points])), axis=1)
        viewer.add_vectors(
            vectors,
            name="Residual G(fixed)-moving",
            edge_color="cyan",
            units=("um", "um"),
            vector_style="arrow",
            length=1,
            blending="translucent_no_depth",
        )
        return error_limit

    @staticmethod
    def _rows(result: CandidateAnalysis, *, automatic: bool) -> list[dict[str, Any]]:
        """Residual rows for automatic landmarks, or for manual and assisted (independent) landmarks."""
        return [row for row in result.landmarks if (row.get("source") == "automatic") == automatic]

    def _shared_maximum(self, *, automatic: bool) -> float:
        """Largest finite error for this pair, so candidates share one color scale."""
        return max(
            [
                p["error_um"]
                for c in self.analysis.candidates
                for p in self._rows(c, automatic=automatic)
                if p["error_um"] is not None
            ]
            or [1]
        )

    def _missing_measurements(self, result: CandidateAnalysis) -> dict[str, str]:
        """Return why each kind of measurement has no values; measured kinds are left out."""
        missing = {}
        if not result.validation.get("count"):
            points = self._rows(result, automatic=False)
            excluded = " ".join(dict.fromkeys(point["excluded"] for point in points if point["excluded"]))
            missing["Landmark accuracy"] = (
                "add held-out landmark pairs in Landmarks."
                if not points
                else f"all landmarks are excluded. {excluded}"
                if not result.validation.get("eligible")
                else "the transform could not evaluate the eligible landmarks."
            )
        if not result.fitting.get("count"):
            missing["Fitting residuals"] = result.fitting.get("reason") or "no fitting landmarks are stored."
        if not result.masks:
            missing["Region overlap"] = result.mask_reason or "load both masks and pair their labels."
        # An identity mapping has no deformation to describe.
        if self._is_aligned(result) or not result.deformation.get("valid_count"):
            missing["Deformation"] = "the registration has no valid samples inside the moving image."
        if not result.residual_map.get("valid_tiles"):
            missing["Residual shift map"] = (
                result.residual_map.get("reason") or "no reliable tiles were found."
                if self.analysis.session.auto_residual_map
                else "tick Residual shift map and analyze again."
            )
        if not result.automatic.get("count"):
            missing["Automatic landmarks"] = (
                result.automatic.get("reason") or "none could be measured."
                if result.automatic
                else "use Detect landmarks in Landmarks."
            )
        if not self._direction_choices(result):
            missing["Direction bias"] = "at least 3 residuals are needed."
        manual, matcher = (result.localization.get(key) or {} for key in ("manual", "matcher"))
        if not any(summary.get(key) for summary in (manual, matcher) for key in ("sigma_fixed_xy", "sigma_moving_xy")):
            missing["Localization"] = (
                matcher.get("reason") or "re-click landmarks or calibrate clicking in Landmarks, or set Matcher jitter."
            )
        return missing

    def _is_aligned(self, result: CandidateAnalysis) -> bool:
        """Return whether images were compared directly, with a stored or an implied identity mapping."""
        kinds = {candidate.id: candidate.kind for candidate in self.analysis.session.candidates}
        return kinds.get(result.id, "aligned") == "aligned"

    @staticmethod
    def _direction_choices(result: CandidateAnalysis) -> dict[str, str]:
        """Evidence sources with enough residuals for a directional summary."""
        return {
            key: text
            for key, text in DIRECTION_SOURCES.items()
            if result.direction.get(key, {}).get("verdict", "unavailable") != "unavailable"
        }

    def _show_available(self, result: CandidateAnalysis) -> None:
        """Offer only the images, plots and tables that have values, and explain the others in one message."""
        missing = self._missing_measurements(result)
        unavailable = {
            "validation_errors": "Landmark accuracy" in missing,
            "mask_disagreement": "Region overlap" in missing,
            **dict.fromkeys(DEFORMATION_MODES, "Deformation" in missing),
            "residual_shift": "Residual shift map" in missing,
            "residual_direction": "Residual shift map" in missing,
            "automatic_landmarks": "Automatic landmarks" in missing,
        }
        if not result.deformation.get("nonpositive_fraction"):
            unavailable["nonpositive_jacobian"] = True  # The map would be blank; the table reports the zero.
        modes = {key: text for key, text in RESULT_MODES.items() if not unavailable.get(key)}
        self._set_choices(self.result_mode, modes, self._result_mode)
        self.diagnostic_help.setToolTip(constants.DIAGNOSTIC_HELP[self.result_mode.currentData()])
        self._set_choices(self.direction_source, self._direction_choices(result), self._direction_source)
        shown = (
            bool(result.landmarks),
            "Fitting residuals" not in missing,
            "Region overlap" not in missing,
            "Deformation" not in missing,
            not {"Residual shift map", "Automatic landmarks"} <= set(missing),
            "Direction bias" not in missing,
            "Localization" not in missing,
        )
        for index, visible in enumerate(shown):
            self.result_details.setTabVisible(index, visible)
        self.result_details.setVisible(any(shown))
        if self._is_aligned(result):
            missing = {key: text for key, text in missing.items() if key not in ("Fitting residuals", "Deformation")}
        self.missing_label.setVisible(bool(missing))
        self._set_message(
            self.missing_label, "\n".join(f"{name}: {reason}" for name, reason in missing.items()), "Not measured"
        )

    def show_result(self, _index: int = 0) -> None:
        """Display calibrated diagnostics for the selected candidate without interpolating landmark errors."""
        if self.analysis is None or self.result_candidate.currentIndex() < 0:
            return
        result = self.analysis.candidates[self.result_candidate.currentIndex()]
        self._selected_candidates[self._pair_id] = result.id
        with hp.qt_signals_blocked(self.registration_combo):
            self.registration_combo.setCurrentIndex(max(self.registration_combo.findData(result.id), 0))
        with hp.qt_signals_blocked(self.summary_table):
            self.summary_table.selectRow(self.result_candidate.currentIndex())
        self._ensure_transform()
        self._show_available(result)
        if result.map_path is None:
            return
        viewer = self.result_view.viewer
        viewer.layers.clear()
        self.validation_legend.hide()
        self.direction_legend.hide()
        grid = self.analysis.grid
        kwargs = {"scale": grid.spacing[::-1], "translate": grid.origin[::-1], "units": ("um", "um")}
        mode = self.result_mode.currentData()
        with np.load(result.map_path) as arrays:
            legend = ""
            if mode == "overlap":
                fixed, moving = normalize_image(arrays["fixed_image"]), normalize_image(arrays["registered_image"])
                viewer.add_image(fixed, colormap="magenta", blending="additive", name="Fixed", **kwargs)
                viewer.add_image(moving, colormap="green", blending="additive", name="Registered moving", **kwargs)
                legend = "Magenta: fixed; green: registered moving; gray: agreement."
            elif mode == "validation_errors":
                self._show_error_summary(result)
                self._add_native_moving(viewer)
                points = [p for p in self._rows(result, automatic=False) if p["error_um"] is not None]
                maximum = self._shared_maximum(automatic=False)
                error_limit = self._add_point_errors(viewer, points, "Validation error (um)", maximum)
                legend = (
                    f"Point color: positional error from 0 to {error_limit:.4g} um; "
                    "the color range is shared by registration candidates for this pair. "
                    "Cyan arrows: observed moving point to predicted position."
                )
                if maximum == 0:
                    legend += " All measured errors are zero; the 0 to 1 um scale is for display."
            elif mode == "mask_disagreement":
                disagreement = np.zeros((*grid.shape, 3), dtype=np.float32)
                for pair in self.analysis.session.mask_pairs:
                    a, b = arrays["fixed_mask"] == pair.fixed_label, arrays["moving_mask"] == pair.moving_label
                    disagreement[a & b] = (0.3, 0.8, 0.3)
                    disagreement[a & ~b] = (1, 0, 1)
                    disagreement[b & ~a] = (0, 0.7, 1)
                viewer.add_image(disagreement, rgb=True, name="Mask correspondence", **kwargs)
                legend = "Green: agreement; magenta: fixed only; cyan: moving only.\n" + "\n".join(
                    f"{p['name']}: Dice {self._format(p['dice'])}, IoU {self._format(p['iou'])}; {p['reason']}"
                    for p in result.masks
                )
            elif mode == "residual_shift":
                legend = self._show_residual_map(viewer, arrays, result, kwargs)
            elif mode == "residual_direction":
                legend = self._show_residual_direction(viewer, arrays, result, kwargs)
            elif mode == "automatic_landmarks":
                self._add_native_moving(viewer)
                points = [p for p in self._rows(result, automatic=True) if p["error_um"] is not None]
                error_limit = self._add_point_errors(
                    viewer, points, "Automatic error (um)", self._shared_maximum(automatic=True)
                )
                legend = (
                    f"{len(points)} automatic landmarks; point color 0 to {error_limit:.4g} um. Moving frame. "
                    f"{result.automatic.get('outliers', 0)} unticked outliers are not shown. "
                    "Image-similarity evidence, reported separately from manual and assisted landmarks."
                )
            else:
                key = {
                    "area_change": "log2_area_ratio",
                    "signed_jacobian": "jacobian",
                    "nonpositive_jacobian": "nonpositive",
                }[mode]
                data = arrays[key]
                finite = data[np.isfinite(data)]
                limit = max(float(np.max(np.abs(finite))), 0.1) if finite.size else 1
                limits = (
                    (-limit, limit)
                    if mode == "area_change"
                    else (float(finite.min()), float(finite.max()) + 1e-9)
                    if finite.size
                    else (0, 1)
                )
                viewer.add_image(
                    np.nan_to_num(data).astype(np.float32),
                    name=key,
                    colormap="coolwarm" if mode == "area_change" else "viridis",
                    contrast_limits=limits,
                    **kwargs,
                )
                invalid = ~np.isfinite(data) if mode != "nonpositive_jacobian" else ~arrays["valid"]
                overlay = np.zeros((*grid.shape, 4), dtype=np.float32)
                overlay[invalid] = (0.5, 0.5, 0.5, 1)
                if mode == "area_change":
                    overlay[arrays["nonpositive"]] = (0.5, 0, 0.5, 1)
                viewer.add_image(overlay, rgb=True, name="Unavailable / nonpositive", **kwargs)
                legend = (
                    f"Display range {limits[0]:.4g} to {limits[1]:.4g}. Gray: unavailable. "
                    "log2 area ratio: positive expansion, negative compression, moving to fixed. "
                    "Signed Jacobian: fixed to moving. Nonpositive values can include intended reflections. "
                    "All maps include global affine scaling."
                )
        viewer.reset_view()
        lines = [
            legend,
            result.deformation.get("reference", ""),
            f"Diagnostic grid spacing XY: {format_xy(grid.spacing)} um.",
        ]
        if result.automatic.get("count"):
            lines.insert(
                0,
                f"Automatic landmarks (reported separately): {result.automatic['count']}/{result.automatic['eligible']} "
                "evaluated.",
            )
        if result.validation.get("count"):
            lines.insert(
                0, f"Independent landmarks: {result.validation['count']}/{result.validation['eligible']} evaluated."
            )
        self._set_message(self.result_detail, "\n".join(line for line in lines if line), RESULT_MODES[mode])
        self._fill_table(
            self.fitting_table,
            [
                ("Fitting points", result.fitting.get("count", 0)),
                *[
                    (f"{label} (um, moving frame)", result.fitting.get(key))
                    for key, label in (
                        ("mean", "Mean"),
                        ("median", "Median"),
                        ("rms", "RMS"),
                        ("p95", "P95"),
                        ("maximum", "Maximum"),
                    )
                ],
                (
                    "Evidence",
                    result.fitting.get("reason") or "Original registration fitting landmarks; not independent accuracy",
                ),
            ],
        )
        self._fill_table(
            self.overlap_table,
            [
                (
                    row["name"],
                    row["dice"],
                    row["iou"],
                    row["fixed_area_um2"],
                    row["moving_area_um2"],
                    f"{row['joint_coverage']:.1%}",
                    row["reason"],
                )
                for row in result.masks
            ],
        )
        self._fill_table(
            self.deformation_table,
            [
                ("Source coverage", f"{result.deformation['coverage']:.1%}"),
                ("Derivative coverage", f"{result.deformation['derivative_coverage']:.1%}"),
                (
                    "Valid derivative samples",
                    f"{result.deformation['valid_count']}/{result.deformation['total_count']}",
                ),
                ("Nonpositive Jacobian fraction", result.deformation["nonpositive_fraction"]),
                *[(f"Jacobian {key}", result.deformation[key]) for key in ("minimum", "median", "p95", "maximum")],
                ("Map direction", "fixed to moving; includes global affine scaling"),
                ("Area ratio direction", "moving to fixed; sampled deformation is not independent accuracy"),
                ("Transform reference", result.deformation.get("reference", "")),
            ],
        )
        self._fill_automatic_table(result)
        self._fill_localization_table(result)
        self._show_direction()
        keys = ("id", "source", "dx_um", "dy_um", "error_um", "fle_um", "within_noise", "excluded", "warning")
        self._fill_table(self.error_table, [tuple(point.get(key, "") for key in keys) for point in result.landmarks])

    @staticmethod
    def _tile_kwargs(arrays: Any) -> dict[str, Any]:
        return {
            "scale": tuple(arrays["shift_spacing_xy_um"][::-1]),
            "translate": tuple(arrays["shift_origin_xy_um"][::-1]),
            "units": ("um", "um"),
        }

    def _show_residual_direction(self, viewer: Any, arrays: Any, result: CandidateAnalysis, kwargs: dict) -> str:
        """Color reliable shift tiles by residual direction (hue) and magnitude (brightness)."""
        viewer.add_image(normalize_image(arrays["fixed_image"]), colormap="gray", name="Fixed", **kwargs)
        rgb, limit = direction_colors(arrays["shift_x_um"], arrays["shift_y_um"], arrays["shift_valid"])
        viewer.add_image(rgb, rgb=True, name="Residual direction", opacity=0.75, **self._tile_kwargs(arrays))
        self.direction_legend_text.setText(
            f"Hue: direction of predicted minus observed position (right, down, left, up as on the wheel). "
            f"Brightness: magnitude, full at {limit:.4g} um (95th percentile); black means no shift. "
            "Gray: rejected tiles."
        )
        self.direction_legend.show()
        summary = result.residual_map
        return (
            f"Residual direction map, fixed frame. {summary.get('valid_tiles', 0)}/{summary.get('tiles', 0)} tiles "
            f"reliable. See Direction bias for a summary of the tile directions."
        )

    def _show_residual_map(self, viewer: Any, arrays: Any, result: CandidateAnalysis, kwargs: dict) -> str:
        viewer.add_image(normalize_image(arrays["fixed_image"]), colormap="gray", name="Fixed", **kwargs)
        valid = arrays["shift_valid"]
        magnitude = np.nan_to_num(arrays["shift_um"]).astype(np.float32)
        tile_kwargs = self._tile_kwargs(arrays)
        limit = float(magnitude[valid].max()) if valid.any() else 1.0
        viewer.add_image(
            magnitude,
            name="Residual shift (um)",
            colormap="magma",
            contrast_limits=(0, max(limit, 1e-6)),
            opacity=0.6,
            **tile_kwargs,
        )
        overlay = np.zeros((*valid.shape, 4), dtype=np.float32)
        overlay[~valid] = (0.5, 0.5, 0.5, 0.6)
        viewer.add_image(overlay, rgb=True, name="Rejected tiles", **tile_kwargs)
        if valid.any():
            rows, cols = np.nonzero(valid)
            origin, spacing = arrays["shift_origin_xy_um"], arrays["shift_spacing_xy_um"]
            starts = np.column_stack((origin[1] + rows * spacing[1], origin[0] + cols * spacing[0]))
            directions = np.column_stack((arrays["shift_y_um"][valid], arrays["shift_x_um"][valid]))
            viewer.add_vectors(
                np.stack((starts, directions), axis=1),
                name="Residual shift",
                edge_color="cyan",
                vector_style="arrow",
                length=1,
                units=("um", "um"),
            )
        summary = result.residual_map
        legend = (
            f"Residual shift magnitude 0 to {limit:.4g} um, fixed frame; arrows show predicted minus observed "
            f"position at physical length. {summary.get('valid_tiles', 0)}/{summary.get('tiles', 0)} tiles reliable; "
            f"gray tiles were rejected. Resolution about {self._format(summary.get('resolution_um'))} um."
        )
        if summary.get("reason"):
            legend += f" {summary['reason']}"
        return legend

    def _fill_automatic_table(self, result: CandidateAnalysis) -> None:
        shift, auto = result.residual_map, result.automatic
        # None hides a source without measurements; a measured zero is a result and stays.
        tiles, points = shift.get("valid_tiles") or None, auto.get("count") or None
        rows = [
            ("Status", tiles and (shift.get("reason") or "Measured"), points and (auto.get("reason") or "Measured")),
            ("Frame", tiles and shift.get("frame", ""), points and auto.get("frame", "")),
            (
                "Measurements",
                tiles and f"{tiles}/{shift.get('tiles', '')} tiles",
                points
                and f"{points}/{auto.get('eligible', 0)} eligible points ({auto.get('outliers', 0)} unticked outliers)",
            ),
        ]
        for key, label in (("mean", "Mean"), ("median", "Median"), ("rms", "RMS"), ("p95", "P95"), ("maximum", "Max")):
            rows.append((f"{label} (um)", tiles and shift.get(key), points and auto.get(key)))
        self._fill_table(self.automatic_table, rows)

    def _fill_localization_table(self, result: CandidateAnalysis) -> None:
        """Show localization precision by source and the resulting registration error budget."""
        manual, automatic = result.localization.get("manual") or {}, bool(result.automatic.get("count"))
        # Precision can be measured without evaluated landmarks, for example by calibrating clicks.
        independent = bool(
            result.validation.get("count")
            or manual.get("sigma_fixed_xy")
            or manual.get("sigma_moving_xy")
            or not automatic
        )
        rows = [
            (row["statistic"], row["independent"] if independent else None, row["automatic"] if automatic else None)
            for row in localization_rows(result.localization)
        ]
        empty = (None, "", "0/0")
        self._fill_table(self.localization_table, [row for row in rows if any(v not in empty for v in row[1:])])

    def _fill_table(self, table: QTableWidget, rows: list[tuple[Any, ...]]) -> None:
        """Fill a table and hide the columns that have no value in any row."""
        table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(self._format(value)))
        for column in range(table.columnCount()):
            table.setColumnHidden(column, all(values[column] in (None, "") for values in rows))

    def choose_export(self) -> None:
        """Write HTML, PDF and measurement exports using the selected path privacy option."""
        if not self._results and not self._failures:
            return
        parent = QFileDialog.getExistingDirectory(self, "Choose parent directory for report")
        if not parent:
            return
        name, ok = QInputDialog.getText(self, "Report directory", "New directory name", text="validation-report")
        if not ok or not name or Path(name).name != name:
            return
        outcomes_known = {*self._results, *self._failures}
        pairs = [pair for pair in self.study.pairs if has_evidence(pair.session) or pair.id in outcomes_known]
        outcomes = [
            PairAnalysis(pair.id, pair.name, self._results.get(pair.id), self._failures.get(pair.id, ""))
            for pair in pairs
        ]
        analysis = StudyAnalysis(self.study.model_copy(update={"pairs": pairs}).model_copy(deep=True), outcomes)
        path = self._try(
            partial(
                export_validation_study_report,
                analysis,
                Path(parent) / name,
                include_paths=self.report_include_paths.isChecked(),
            )
        )
        if path:
            self._set_status(f"Exported HTML and PDF reports to {path.parent}")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Cancel running work before disposing readers, views, and temporary maps."""
        if not self._closing and not self._may_discard():
            event.ignore()
            return
        self._closing = True
        if self._workers or self._transform_workers or self._assist_workers:
            self._detect_cancel.set()
            if self._workers:
                self.cancel_analysis()
            event.ignore()
            return
        self._updating = True
        for view in [*self.views, self.result_view]:
            view.viewer.layers.clear()
            view.close()
        for reader in (*self._readers, *self._mask_readers):
            if reader is not None:
                reader.close()
        self._readers = [None, None]
        self._mask_readers = [None, None]
        for directory in set(self._directories.values()):
            directory.cleanup()
        self._directories.clear()
        event.accept()

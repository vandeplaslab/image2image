"""Continuous A4 validation reports drawn with Matplotlib; positions are points from the top left of the page."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from image2image.models.validation import CandidateAnalysis
from image2image.utils import validation_report_content as content
from image2image.utils.validation import CHI2_2D_95
from image2image.utils.validation_report_content import METHODS, ReportMaps, ReportPair, Rows, Table

PAGE_WIDTH, PAGE_HEIGHT = 595.3, 841.9
MARGIN, TOP, BOTTOM = 48.0, 64.0, 790.0
BODY_WIDTH = PAGE_WIDTH - 2 * MARGIN
COLUMN_GAP = 22.0
FIGURE_WIDTH = 214.0

_INK, _SOFT, _LINE, _ACCENT = "#17252c", "#51646e", "#d5dfe4", "#0b6382"
_POINT, _ELLIPSE, _NOISE, _BAR, _ARROW = "#007fa8", "#c8463c", "#d3e6ee", "#8fc3d6", "#ffd166"


@lru_cache(maxsize=20_000)
def _text_width(text: str, size: float, bold: bool) -> float:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    font = FontProperties(size=size, weight="bold" if bold else "normal")
    return text_to_path.get_text_width_height_descent(text, font, ismath=False)[0]


def _wrap(text: str, width: float, size: float, bold: bool = False) -> list[str]:
    """Break text into lines that fit ``width``, splitting words such as paths only when they are too long."""
    lines = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split(" "):
            trial = f"{line} {word}" if line else word
            if _text_width(trial, size, bold) <= width:
                line = trial
                continue
            if line:
                lines.append(line)
            while len(word) > 1 and _text_width(word, size, bold) > width:
                end = next(
                    i for i in range(len(word) - 1, 0, -1) if i == 1 or _text_width(word[:i], size, bold) <= width
                )
                lines.append(word[:end])
                word = word[end:]
            line = word
        lines.append(line)
    return lines


class _Writer:
    """Place blocks below each other and start pages as needed."""

    def __init__(self, pdf: Any, title: str) -> None:
        self.pdf, self.title, self.context = pdf, title, ""
        self.page: Any = None
        self.number = 0
        self.y = TOP
        self.new_page()

    def new_page(self) -> None:
        from matplotlib.figure import Figure

        self.finish()
        self.number += 1
        self.y = TOP
        self.page = Figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72), facecolor="white")
        if self.number > 1:
            running = f"{self.title}: {self.context}" if self.context else self.title
            self.text(MARGIN, 38, _wrap(running, BODY_WIDTH, 7.5)[0], 7.5, color=_SOFT)
        self.text(PAGE_WIDTH - MARGIN, 814, str(self.number), 7.5, color=_SOFT, align="right")

    def finish(self) -> None:
        if self.page is not None:
            self.pdf.savefig(self.page, dpi=200)

    def text(
        self, x: float, y: float, text: str, size: float, *, color: str = _INK, bold: bool = False, align: str = "left"
    ) -> None:
        self.page.text(
            x / PAGE_WIDTH,
            1 - y / PAGE_HEIGHT,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="baseline",
            parse_math=False,
        )

    def rule(self, x: float, y: float, width: float, color: str = _LINE, thickness: float = 0.6) -> None:
        self.box(x, y - thickness / 2, width, thickness, color)

    def box(self, x: float, y: float, width: float, height: float, color: str) -> None:
        from matplotlib.patches import Rectangle

        self.page.add_artist(
            Rectangle(
                (x / PAGE_WIDTH, 1 - (y + height) / PAGE_HEIGHT),
                width / PAGE_WIDTH,
                height / PAGE_HEIGHT,
                transform=self.page.transFigure,
                facecolor=color,
                edgecolor="none",
            )
        )

    def dot(self, x: float, y: float, width: float, height: float, color: str) -> None:
        from matplotlib.patches import Ellipse

        center = (x + width / 2) / PAGE_WIDTH, 1 - (y + height / 2) / PAGE_HEIGHT
        size = width / PAGE_WIDTH, height / PAGE_HEIGHT
        self.page.add_artist(Ellipse(center, *size, transform=self.page.transFigure, color=color, lw=0))

    def axes(self, x: float, y: float, width: float, height: float) -> Any:
        return self.page.add_axes(
            (x / PAGE_WIDTH, 1 - (y + height) / PAGE_HEIGHT, width / PAGE_WIDTH, height / PAGE_HEIGHT)
        )

    def add(self, *blocks: _Block, gap: float = 10) -> None:
        """Draw blocks in order, keeping each start together with the next block where space allows."""
        needed = sum(block.height(BODY_WIDTH) for block in blocks[:-1]) + blocks[-1].minimum(BODY_WIDTH)
        if self.y + needed > BOTTOM and self.y > TOP and needed <= BOTTOM - TOP:
            self.new_page()
        for block in blocks:
            rest: _Block | None = block
            while rest is not None:
                part, rest = rest.split(BODY_WIDTH, BOTTOM - self.y)
                if part is None:
                    self.new_page()
                    continue
                part.draw(self, MARGIN, self.y, BODY_WIDTH)
                self.y += part.height(BODY_WIDTH)
        self.y += gap


class _Block:
    """A piece of a page. Blocks that can continue on another page override ``split``."""

    def height(self, width: float) -> float:
        raise NotImplementedError

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        raise NotImplementedError

    def minimum(self, width: float) -> float:
        """Return the smallest height worth starting on a page."""
        return self.height(width)

    def split(self, width: float, available: float) -> tuple[_Block | None, _Block | None]:
        """Return the part that fits, and the rest; an oversized block is drawn on a page of its own."""
        fits = self.height(width) <= available or available >= BOTTOM - TOP
        return (self, None) if fits else (None, self)


@dataclass
class _Text(_Block):
    text: str
    size: float = 9
    color: str = _INK
    bold: bool = False
    before: float = 0
    after: float = 5
    lines: list[str] | None = None

    def _lines(self, width: float) -> list[str]:
        return self.lines if self.lines is not None else _wrap(self.text, width, self.size, self.bold)

    def height(self, width: float) -> float:
        return self.before + 1.42 * self.size * len(self._lines(width)) + self.after

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        y += self.before + self.size
        for line in self._lines(width):
            writer.text(x, y, line, self.size, color=self.color, bold=self.bold)
            y += 1.42 * self.size

    def minimum(self, width: float) -> float:
        return min(self.height(width), self.before + 3 * 1.42 * self.size)

    def split(self, width: float, available: float) -> tuple[_Block | None, _Block | None]:
        lines = self._lines(width)
        if self.height(width) - self.after <= available:
            return self, None
        count = int((available - self.before) // (1.42 * self.size))
        if count < min(3, len(lines)):
            return None, self
        return replace(self, lines=lines[:count], after=0), replace(self, lines=lines[count:], before=0)


@dataclass
class _Table(_Block):
    """A table that repeats its header on every page; ``bars`` are 0-1 lengths drawn in the last column."""

    table: Table
    size: float = 8
    fractions: tuple[float, ...] = ()
    bars: list[float] | None = None
    emphasis: dict[tuple[int, int], tuple[str, bool]] = field(default_factory=dict)
    start: int = 0
    end: int | None = None

    def _widths(self, width: float) -> list[float]:
        if self.fractions:
            return [fraction * width for fraction in self.fractions]
        table, padding = self.table, 10
        # Headers may break between words, but cells of numeric columns stay on one line.
        natural = []
        for index, name in enumerate(table.columns):
            header = max(_text_width(word, self.size, True) for word in name.split() or [""])
            texts = [
                line for row in table.rows if index < len(row) - self._spans(row) for line in row[index].splitlines()
            ]
            natural.append(max([header, *(_text_width(text, self.size, True) for text in texts)]) + padding)
        if self.bars is not None:
            natural[-1] += 48
        flexible = [index for index in range(len(natural)) if index not in table.numeric] or [0]
        space = width - sum(value for index, value in enumerate(natural) if index not in flexible)
        total = sum(natural[index] for index in flexible)
        widths = list(natural)
        if space >= total:
            for index in flexible:
                widths[index] *= space / total
        else:
            # Narrow text columns keep their natural width; the wide ones share what is left.
            waiting = sorted(flexible, key=lambda item: natural[item])
            while waiting:
                index, share = waiting[0], max(30.0, space / len(waiting))
                widths[index] = min(natural[index], share)
                space -= widths[index]
                waiting = waiting[1:]
        scale = min(1.0, width / sum(widths))
        return [value * scale for value in widths]

    def _spans(self, row: list[str]) -> bool:
        """Return whether a short row ends with a message that spans the remaining columns."""
        return len(row) < len(self.table.columns)

    def _cells(self, row: list[str], widths: list[float], bold: bool = False) -> list[list[str]]:
        if self._spans(row):
            widths = [*widths[: len(row) - 1], sum(widths[len(row) - 1 :])]
        return [_wrap(text, space - 8, self.size, bold) for text, space in zip(row, widths, strict=True)]

    def _row_height(self, cells: list[list[str]]) -> float:
        return 1.32 * self.size * max(len(lines) for lines in cells) + 7

    def _rows(self) -> range:
        return range(self.start, len(self.table.rows) if self.end is None else self.end)

    def _header(self, widths: list[float]) -> float:
        named = any(self.table.columns)
        return self._row_height(self._cells(self.table.columns, widths, True)) if named else 0

    def _row_heights(self, widths: list[float]) -> list[float]:
        return [
            self._row_height(self._cells(self.table.rows[index], widths, self._bold(index))) for index in self._rows()
        ]

    def _bold(self, row: int) -> bool:
        return any(bold for (index, _), (_, bold) in self.emphasis.items() if index == row)

    def height(self, width: float) -> float:
        widths = self._widths(width)
        return self._header(widths) + sum(self._row_heights(widths)) + 6

    def minimum(self, width: float) -> float:
        widths = self._widths(width)
        heights = self._row_heights(widths)
        return self._header(widths) + sum(heights if len(heights) <= 12 else heights[:3])

    def split(self, width: float, available: float) -> tuple[_Block | None, _Block | None]:
        if self.height(width) - 6 <= available:
            return self, None
        widths = self._widths(width)
        used, count = self._header(widths), 0
        for height in self._row_heights(widths):
            if used + height > available:
                break
            used, count = used + height, count + 1
        if not count:
            return (self, None) if available >= BOTTOM - TOP else (None, self)
        middle = self.start + count
        return replace(self, end=middle), replace(self, start=middle)

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        widths = self._widths(width)
        if self._header(widths):
            y = self._draw_row(writer, x, y, self._cells(self.table.columns, widths, True), widths, None)
            writer.rule(x, y - 1, width, _INK, 0.9)
        for index in self._rows():
            row = self.table.rows[index]
            y = self._draw_row(writer, x, y, self._cells(row, widths, self._bold(index)), widths, index)
            writer.rule(x, y - 1, width)

    def _draw_row(
        self, writer: _Writer, x: float, y: float, cells: list[list[str]], widths: list[float], index: int | None
    ) -> float:
        for column, lines in enumerate(cells):
            color, bold = (_SOFT, True) if index is None else self.emphasis.get((index, column), (_INK, False))
            numeric, last = column in self.table.numeric, column == len(widths) - 1
            right = x + widths[column] - (0 if last else 8)
            if self.bars is not None and last and index is not None:
                writer.box(x + 4, y + 5, max(0.5, self.bars[index] * (widths[column] - 42)), 6, _BAR)
            for number, line in enumerate(lines):
                place = y + 2 + self.size + 1.32 * self.size * number
                writer.text(
                    right if numeric else x,
                    place,
                    line,
                    self.size,
                    color=color,
                    bold=bold,
                    align="right" if numeric else "left",
                )
            x += widths[column]
        return y + self._row_height(cells)


@dataclass
class _Plot(_Block):
    """Axes of a fixed size in points, drawn by a callback, with an optional caption."""

    plot: Callable[[Any], None]
    size: tuple[float, float]
    caption: str = ""

    def _caption(self, width: float) -> _Text:
        return _Text(self.caption, 7.5, _SOFT, before=4)

    def height(self, width: float) -> float:
        return self.size[1] + (self._caption(width).height(width) if self.caption else 6)

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        self.plot(writer.axes(x, y, *self.size))
        if self.caption:
            self._caption(width).draw(writer, x, y + self.size[1], width)


@dataclass
class _Key(_Block):
    """A color key; items are kind (box, dot, line or dash), color and label."""

    items: list[tuple[str, str, str]]

    def _places(self, width: float) -> list[tuple[float, float]]:
        places, x, y = [], 0.0, 0.0
        for _, _, label in self.items:
            size = 16 + _text_width(label, 7.5, False) + 12
            if x and x + size > width + 12:
                x, y = 0.0, y + 12
            places.append((x, y))
            x += size
        return places

    def height(self, width: float) -> float:
        return self._places(width)[-1][1] + 18

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        for (dx, dy), (kind, color, label) in zip(self._places(width), self.items, strict=True):
            left, middle = x + dx, y + dy + 7
            if kind == "dash":
                writer.box(left, middle - 0.6, 4.5, 1.2, color)
                writer.box(left + 7, middle - 0.6, 4.5, 1.2, color)
            else:
                shape = writer.dot if kind == "dot" else writer.box
                size = {"box": 7.0, "dot": 5.0, "line": 1.8}[kind]
                shape(
                    left + (3 if kind == "dot" else 0), middle - size / 2, 11 if kind == "line" else size, size, color
                )
            writer.text(left + 16, middle + 2.7, label, 7.5, color=_SOFT)


@dataclass
class _ColorBar(_Block):
    name: str
    low: str
    high: str

    def height(self, width: float) -> float:
        return 18

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        width = min(width, FIGURE_WIDTH)
        left, right = (_text_width(text, 7.5, False) + 6 for text in (self.low, self.high))
        writer.text(x, y + 9.5, self.low, 7.5, color=_SOFT)
        writer.text(x + width, y + 9.5, self.high, 7.5, color=_SOFT, align="right")
        axes = writer.axes(x + left, y + 4, width - left - right, 6)
        axes.imshow(np.linspace(0, 1, 256)[None], cmap=self.name, aspect="auto")
        axes.set_axis_off()


@dataclass
class _Columns(_Block):
    """A figure with details beside it. Details that are too tall for a page continue below the figure."""

    figure: list[_Block]
    details: list[_Block]
    left: float = FIGURE_WIDTH

    def _stack(self, blocks: list[_Block], width: float) -> float:
        return sum(block.height(width) for block in blocks)

    def height(self, width: float) -> float:
        right = width - self.left - COLUMN_GAP
        return max(self._stack(self.figure, self.left), self._stack(self.details, right))

    def draw(self, writer: _Writer, x: float, y: float, width: float) -> None:
        columns = (
            (x, self.left, self.figure),
            (x + self.left + COLUMN_GAP, width - self.left - COLUMN_GAP, self.details),
        )
        for start, space, blocks in columns:
            place = y
            for block in blocks:
                block.draw(writer, start, place, space)
                place += block.height(space)

    def flat(self) -> list[_Block]:
        """Return the blocks to place, side by side if they fit on one page."""
        return [self] if self.height(BODY_WIDTH) <= BOTTOM - TOP - 60 else [*self.figure, *self.details]


def write_pdf_report(
    path: Path, title: str, pairs: list[ReportPair], *, include_paths: bool, study: bool = False
) -> None:
    """Write one continuous document: an overview for a study, every image pair in turn, then the methods."""
    from matplotlib.backends.backend_pdf import PdfPages

    metadata = {"Title": title, "Author": "image2image", "Subject": "Registration validation"}
    with PdfPages(path, metadata=metadata) as pdf:
        writer = _Writer(pdf, title)
        writer.add(_Text(title, 19, bold=True, after=2), gap=0)
        if study:
            writer.add(_Text(content.study_sentence(pairs), 9.5, _SOFT), gap=8)
            writer.add(
                _heading("Landmark error by image pair"),
                _Text("Independent landmarks only. Distances are in um in each moving image.", 8.5, _SOFT),
                _Table(content.study_table(pairs)),
            )
        for pair in pairs:
            writer.context = pair.name if study else ""
            if study and pair.analysis is not None:
                writer.new_page()
            if study:
                writer.add(_Text(pair.name, 16, bold=True, before=0 if writer.y == TOP else 14, after=2), gap=0)
            if pair.analysis is None:
                writer.add(_Text(pair.message, 9.5, _SOFT))
            else:
                _write_pair(writer, pair, include_paths, study=study)
        writer.context = "Methods"
        writer.new_page()
        writer.add(_Text("Appendix: methods", 16, bold=True, after=4), gap=0)
        for name, text in METHODS.items():
            writer.add(_Text(name, 9.5, bold=True, before=4, after=1), _Text(text, 8.2, _SOFT), gap=2)
        writer.finish()


def _heading(text: str) -> _Text:
    return _Text(text, 12.5, bold=True, before=10, after=2)


def _key_value(rows: Rows) -> _Table:
    table = Table(["", ""], [list(row) for row in rows])
    return _Table(table, fractions=(0.42, 0.58), emphasis={(index, 0): (_SOFT, False) for index in range(len(rows))})


def _section(writer: _Writer, title: str, note: str, *blocks: _Block) -> None:
    placed = [part for block in blocks for part in (block.flat() if isinstance(block, _Columns) else [block])]
    start = [_heading(title), _Text(note, 8.5, _SOFT, after=7)]
    writer.add(*start, placed[0], gap=2)
    for block in placed[1:]:
        writer.add(block, gap=2)
    writer.y += 8


def _write_pair(writer: _Writer, pair: ReportPair, include_paths: bool, *, study: bool) -> None:
    analysis = pair.analysis
    fixed = content.file_name(analysis.session.fixed.path)
    writer.add(
        _Text(f"On {fixed} (fixed)" if study else content.pair_title(pair), 9.5, _SOFT, after=0),
        _Text(f"Analyzed {content.date_text(analysis.created)}.", 9.5, _SOFT),
    )
    comparison = [
        _Table(content.comparison_table(pair)),
        _Text("Distances are in um in the moving image.", 7.5, _SOFT),
    ]
    several = len(analysis.candidates) > 1
    if several:
        writer.add(_Text(content.comparison_headline(pair), 14, bold=True), *comparison)
    for candidate, maps in zip(analysis.candidates, pair.maps, strict=True):
        name = [_Text(candidate.name, 14, _ACCENT, bold=True, before=12, after=8)] if several else []
        _write_candidate(writer, pair, candidate, maps, name, [] if several else comparison)
    _section(
        writer,
        "Inputs and settings",
        f"{analysis.session.independence_note}\n{content.privacy_text(include_paths)}",
        _Table(content.input_table(analysis)),
    )
    registrations = content.registration_table(analysis)
    if registrations is not None:
        writer.add(_Text("Registrations", 9.5, bold=True, after=2), _Table(registrations))
    writer.add(_Text("Analysis settings", 9.5, bold=True, after=2), _key_value(content.setting_rows(analysis)))
    writer.add(_Text("Software", 9.5, bold=True, after=2), _key_value(list(analysis.versions.items())))


def _write_candidate(
    writer: _Writer,
    pair: ReportPair,
    candidate: CandidateAnalysis,
    maps: ReportMaps,
    name: list[_Text],
    comparison: list[_Block],
) -> None:
    overlay = _map_plot(maps, lambda axes: _show(axes, maps, maps.overlay), width=170, height=230)
    key = _Key([("box", "#d400d4", "Fixed"), ("box", "#2fbf2f", "Moving"), ("box", "#bbbbbb", "Both")])
    lead = [_Text(content.headline(candidate), 14, bold=True, after=6)]
    lead += [_Text(text) for text in content.summary_paragraphs(pair, candidate)]
    # The figure comes first in the block, so mirror the columns: text left, overlay right.
    right = 170.0
    writer.add(*name, _Columns(lead, [overlay, key], left=BODY_WIDTH - right - COLUMN_GAP))
    if comparison:
        writer.add(*comparison)
    _write_evidence(writer, candidate)
    _write_landmarks(writer, pair, candidate, maps)
    stats = candidate.direction.get("independent", {})
    if direction := content.direction_rows(stats):
        figure = _target_blocks(candidate, stats)
        _section(
            writer, "Direction of error", content.direction_sentence(stats), _Columns(figure, [_key_value(direction)])
        )
    noise = content.noise_table(candidate) if candidate.localization else None
    if noise is not None:
        note = "How much of the observed error comes from placing the landmarks (um, moving image)."
        _section(writer, "Localization noise", note, _Table(noise))
    if candidate.automatic:
        _write_automatic(writer, candidate, maps)
    if candidate.residual_map:
        _write_shift(writer, candidate, maps)
    if candidate.masks:
        figure = _map_plot(maps, lambda axes: _show(axes, maps, maps.masks))
        colors = [("box", "#4dcc4d", "Agreement"), ("box", "#ff00ff", "Fixed only"), ("box", "#00b2ff", "Moving only")]
        _section(
            writer,
            "Region overlap",
            "Corresponding regions on the fixed grid.",
            _Table(content.overlap_table(candidate)),
            figure,
            _Key(colors),
        )
    _write_deformation(writer, pair, candidate, maps)
    if candidate.fitting.get("count"):
        note = "Residuals of the landmarks used to calculate the registration. They are not independent accuracy."
        _section(writer, "Fitting residuals", note, _key_value(content.fitting_rows(candidate)))


def _write_evidence(writer: _Writer, candidate: CandidateAnalysis) -> None:
    items = content.evidence(candidate)
    rows = [[item.name, f"{item.result}\n{item.hint}".strip(), item.basis, item.status] for item in items]
    emphasis = {(index, 0): (_INK, item.measured) for index, item in enumerate(items)}
    emphasis |= {(index, 3): (_ACCENT if item.measured else _SOFT, item.measured) for index, item in enumerate(items)}
    table = _Table(
        Table(["Evidence", "Result", "Based on", "Status"], rows), fractions=(0.23, 0.39, 0.23, 0.15), emphasis=emphasis
    )
    _section(writer, "What was measured", "Each row is separate evidence. No pass or fail threshold is applied.", table)


def _write_landmarks(writer: _Writer, pair: ReportPair, candidate: CandidateAnalysis, maps: ReportMaps) -> None:
    rows = content.measured_landmarks(candidate)
    notes = []
    for title, items in (
        ("Check independence", content.landmark_cautions(candidate)),
        ("Excluded landmarks", content.excluded_landmarks(candidate)),
    ):
        if items:
            notes += [_Text(title, 9, bold=True, before=6, after=1), _key_value(items)]
    if not rows:
        if notes:
            _section(writer, "Landmark error", "No independent landmark could be measured.", *notes)
        return
    times = content.arrow_magnification(rows, maps)
    caption = (
        "Shown on the registered moving image. Arrows run from the observed to the predicted position, "
        f"drawn at {times:,} times their real length."
    )

    def draw(axes: Any) -> None:
        _show(axes, maps, maps.moving)
        _draw_arrows(axes, rows, times)

    bars = [row["error_um"] / pair.error_limit for row in rows]
    table = _Table(content.landmark_table(candidate), size=7.5, bars=bars)
    note = "Numbered from largest to smallest error. Distances are in um in the moving image."
    _section(writer, "Landmark error", note, _Columns([_map_plot(maps, draw, caption)], [table, *notes]))


def _write_automatic(writer: _Writer, candidate: CandidateAnalysis, maps: ReportMaps) -> None:
    rows = content.measured_landmarks(candidate, automatic=True)
    details: list[_Block] = [_key_value(content.automatic_rows(candidate))]
    if excluded := content.excluded_landmarks(candidate, automatic=True):
        details += [_Text("Excluded landmarks", 9, bold=True, before=6, after=1), _key_value(excluded)]
    note = "Matched by image similarity. They are not independent ground truth and are not pooled with the landmarks above."
    if rows:
        times = content.arrow_magnification(rows, maps)

        def draw(axes: Any) -> None:
            _show(axes, maps, maps.moving)
            _draw_arrows(axes, rows, times, numbered=False)

        caption = f"Shown on the registered moving image. Arrows are drawn at {times:,} times their real length."
        details = [_Columns([_map_plot(maps, draw, caption)], details)]
    _section(writer, "Automatic landmarks", note, *details)


def _write_shift(writer: _Writer, candidate: CandidateAnalysis, maps: ReportMaps) -> None:
    details: _Block = _key_value(content.shift_rows(candidate))
    if maps.shift is not None and np.isfinite(maps.shift).any():
        limit, label = content.shift_scale(maps.shift)
        positions = np.argwhere(np.isfinite(maps.shift))
        circled = len(positions) <= content.MAX_LABELS

        def draw(axes: Any) -> None:
            _show(axes, maps, maps.fixed)
            left, top, width, height = maps.shift_extent
            extent = (left, left + width, top + height, top)
            shown = np.ma.masked_invalid(maps.shift)
            axes.imshow(shown, cmap="magma", vmin=0, vmax=limit, extent=extent, interpolation="nearest")
            _set_limits(axes, maps)
            if circled:
                x = left + (positions[:, 1] + 0.5) * width / maps.shift.shape[1]
                y = top + (positions[:, 0] + 0.5) * height / maps.shift.shape[0]
                axes.scatter(x, y, s=48, facecolors="none", edgecolors="white", linewidths=0.8)

        caption = (
            "Circles mark the accepted tiles on the fixed image."
            if circled
            else "Colored tiles were accepted; the fixed image shows through elsewhere."
        )
        bar = _ColorBar("magma", "0", label)
        details = _Columns([_map_plot(maps, draw), bar, _Text(caption, 7.5, _SOFT)], [details])
    note = "Local shift between the two images, estimated tile by tile from image similarity (um, fixed image)."
    _section(writer, "Residual shift map", note, details)


def _write_deformation(writer: _Writer, pair: ReportPair, candidate: CandidateAnalysis, maps: ReportMaps) -> None:
    details: _Block = _key_value(content.deformation_rows(candidate))
    if not content.is_aligned(candidate) and np.isfinite(maps.log2_area).any():
        limit = pair.area_limit

        def draw(axes: Any) -> None:
            extent = _extent(maps)
            axes.imshow(np.full((1, 1, 3), 0.8), extent=extent, aspect="auto")
            shown = np.ma.masked_invalid(maps.log2_area)
            axes.imshow(shown, cmap="coolwarm", vmin=-limit, vmax=limit, extent=extent, interpolation="nearest")
            flags = np.zeros((*maps.nonpositive.shape, 4))
            flags[maps.nonpositive] = (0.5, 0, 0.5, 1)
            axes.imshow(flags, extent=extent, interpolation="nearest")

        caption = (
            "log2 of the moving-to-fixed area ratio: positive is expansion, negative is compression. "
            "Gray is not measured; purple is a nonpositive Jacobian."
        )
        bar = _ColorBar("coolwarm", f"-{content.number(limit)}", f"+{content.number(limit)}")
        details = _Columns([_map_plot(maps, draw), bar, _Text(caption, 7.5, _SOFT)], [details])
    _section(writer, "Deformation", content.deformation_sentence(candidate), details)


# Figures in physical fixed-frame coordinates
def _extent(maps: ReportMaps) -> tuple[float, float, float, float]:
    left, top, width, height = maps.extent
    return left, left + width, top + height, top


def _set_limits(axes: Any, maps: ReportMaps) -> None:
    left, right, bottom, top = _extent(maps)
    axes.set_xlim(left, right)
    axes.set_ylim(bottom, top)


def _show(axes: Any, maps: ReportMaps, image: np.ndarray) -> None:
    axes.imshow(image, cmap="gray", vmin=0, vmax=1, extent=_extent(maps), aspect="auto")


def _map_plot(
    maps: ReportMaps,
    draw: Callable[[Any], None],
    caption: str = "",
    width: float = FIGURE_WIDTH,
    height: float = 300,
) -> _Plot:
    """Return a physically scaled map with a scale bar that fits the given size."""
    scale = min(width / maps.extent[2], height / maps.extent[3])

    def plot(axes: Any) -> None:
        from matplotlib.patches import Rectangle

        draw(axes)
        _set_limits(axes, maps)
        axes.set_aspect("auto")
        axes.set_axis_off()
        length, label = content.scale_bar(maps.extent[2])
        right = maps.extent[0] + maps.extent[2] - 8 / scale
        bottom = maps.extent[1] + maps.extent[3] - 8 / scale
        axes.add_patch(Rectangle((right - length, bottom - 1.8 / scale), length, 1.8 / scale, color="white"))
        _label(axes, right - length / 2, bottom - 4 / scale, label, ha="center", va="bottom")

    return _Plot(plot, (maps.extent[2] * scale, maps.extent[3] * scale), caption)


def _label(axes: Any, x: float, y: float, text: str, **kwargs: Any) -> None:
    from matplotlib.patheffects import withStroke

    effects = [withStroke(linewidth=1.8, foreground="#10181c")]
    axes.text(x, y, text, fontsize=7, weight="bold", color="white", path_effects=effects, parse_math=False, **kwargs)


def _draw_arrows(axes: Any, rows: list[dict[str, Any]], times: int, *, numbered: bool = True) -> None:
    for index, row in enumerate(rows, 1):
        dx, dy = content.fixed_residual(row)
        x, y = row["fixed_x"] - dx, row["fixed_y"] - dy
        style = {
            "arrowstyle": "-|>,head_width=0.18,head_length=0.35",
            "color": _ARROW,
            "lw": 1.3,
            "shrinkA": 0,
            "shrinkB": 0,
        }
        axes.annotate("", xy=(x + times * dx, y + times * dy), xytext=(x, y), arrowprops=style)
        if numbered and len(rows) <= content.MAX_LABELS:
            from matplotlib.transforms import offset_copy

            side = -4 if dx > 0 else 4
            place = offset_copy(axes.transData, fig=axes.figure, x=side, units="points")
            _label(axes, x, y, str(index), ha="right" if dx > 0 else "left", va="center", transform=place)
    xy = np.array([np.subtract((row["fixed_x"], row["fixed_y"]), content.fixed_residual(row)) for row in rows])
    axes.scatter(*xy.T, s=11, color=_ARROW, edgecolors="#10181c", linewidths=0.7, zorder=3)


def _target_blocks(candidate: CandidateAnalysis, stats: dict[str, Any]) -> list[_Block]:
    """Plot residual vectors around zero with their RMS, spread, mean offset and localization noise."""
    rows = content.measured_landmarks(candidate)
    limit = 1.12 * max(row["error_um"] for row in rows) or 1.0
    rms = candidate.validation["rms"]
    items = [("dot", _POINT, "Landmark residual"), ("dash", _SOFT, f"RMS, {content.um(rms)}")]
    if stats.get("sigma_x"):
        items.append(("box", _NOISE, "95% localization noise"))
    items += [("line", _ELLIPSE, "95% covariance and mean offset")]

    def draw(axes: Any) -> None:
        from matplotlib.patches import Circle, Ellipse

        size = 2 * np.sqrt(CHI2_2D_95)
        if stats.get("sigma_x"):
            axes.add_patch(Ellipse((0, 0), size * stats["sigma_x"], size * stats["sigma_y"], color=_NOISE, zorder=0))
        axes.axhline(0, color=_SOFT, lw=0.7, zorder=1)
        axes.axvline(0, color=_SOFT, lw=0.7, zorder=1)
        axes.add_patch(Circle((0, 0), rms, fill=False, ls="--", color=_SOFT, lw=1))
        mean = stats["mean_dx"], stats["mean_dy"]
        if stats.get("covariance") is not None:
            values = np.clip(np.linalg.eigvalsh(np.asarray(stats["covariance"], dtype=float))[::-1], 0, None)
            axes.add_patch(
                Ellipse(mean, *(size * np.sqrt(values)), angle=stats["angle_deg"], fill=False, color=_ELLIPSE, lw=1.3)
            )
        axes.plot((0, mean[0]), (0, mean[1]), color=_ELLIPSE, lw=2.4, solid_capstyle="round")
        dx, dy = (np.array([row[key] for row in rows]) for key in ("dx_um", "dy_um"))
        axes.scatter(dx, dy, s=26, color=_POINT, edgecolors="white", linewidths=0.6, zorder=3)
        if len(rows) <= content.MAX_LABELS:
            for index, (x, y) in enumerate(zip(dx, dy, strict=True), 1):
                side = 4 if x > 0 else -4
                axes.annotate(
                    str(index),
                    (x, y),
                    (side, 0),
                    textcoords="offset points",
                    ha="left" if x > 0 else "right",
                    va="center",
                    fontsize=7,
                )
        axes.set_xlim(-limit, limit)
        axes.set_ylim(limit, -limit)
        step = content.nice_number(limit / 2.5)
        ticks = step * np.arange(-int(limit // step), int(limit // step) + 1)
        axes.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        axes.set_yticks(ticks, [""] * len(ticks))
        for tick in ticks[np.abs(ticks) > step / 2]:
            axes.text(-0.98 * limit, tick - 0.015 * limit, f"{tick:g}", fontsize=6.5, color=_SOFT, va="bottom")
        axes.grid(color=_LINE, lw=0.5)
        axes.set_axisbelow(True)
        axes.tick_params(labelsize=6.5, colors=_SOFT, length=0, pad=2)
        for spine in axes.spines.values():
            spine.set_visible(False)

    caption = "dX (um), dY down as in the image."
    return [_Plot(draw, (FIGURE_WIDTH, FIGURE_WIDTH), ""), _Text(caption, 7.5, _SOFT, before=8, after=0), _Key(items)]

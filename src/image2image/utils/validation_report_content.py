"""Wording, tables and display images of validation reports, shared by the HTML and PDF renderers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from image2image.models.validation import CandidateAnalysis, ValidationAnalysis

METHODS = {
    "Independent landmark accuracy": (
        "Residuals are G(fixed) - moving in moving-image physical coordinates (um). "
        "Error is the Euclidean length of each residual. Mean, median, RMS, 95th percentile (P95), "
        "and maximum summarize finite, included errors; RMS is the square root of the mean squared error. "
        "Disabled points, points outside either native image, and known fitting landmarks from any candidate "
        "are excluded from every candidate's validation set. Fitting-point reuse is checked in either image "
        "with a tolerance of 0.000001 um. Non-finite transformed points are also excluded. "
        "Used and eligible counts are explicit. Other validation independence is user-declared."
    ),
    "Fitting evidence and interpretation": (
        "Fitting residuals summarize the original registration landmarks separately from independent validation. "
        "Unavailable evidence is not represented as zero error. Sparse landmark measurements do not establish "
        "accuracy everywhere. No universal pass/fail threshold is applied. Measurements are not pooled across image pairs."
    ),
    "Sampling and calibration": (
        "All candidates for a pair use one fixed-image grid. The integer sampling factor is at least the requested "
        "downsample and increases as needed to respect the pixel cap. Spacing and origin are calibrated in um. "
        "Images use linear interpolation; label masks use nearest-neighbor sampling. "
        "Image fingerprints use file size and modification time; transform definitions are fingerprinted by content."
    ),
    "Region overlap": (
        "Corresponding non-background labels are compared on the sampled fixed grid. "
        "Dice = 2 * intersection / (fixed area + moving area); IoU = intersection / union. "
        "Areas are pixel counts multiplied by grid pixel area (um2). Both-empty masks are unavailable; "
        "one-empty masks score zero. Moving content outside the fixed field is clipped. "
        "Source and joint coverage are reported. Coarse sampling can miss small regions."
    ),
    "Deformation and area change": (
        "The signed Jacobian determinant describes the complete fixed-to-moving map, including global affine scaling. "
        "Derivatives use central differences in physical coordinates. Outer grid boundaries, unsupported source samples, "
        "and non-finite derivatives are excluded. For positive determinants, moving-to-fixed area ratio = 1 / determinant "
        "and log2 area ratio = -log2(determinant). Positive values indicate expansion; negative values indicate compression. "
        "The nonpositive fraction uses valid derivative samples as its denominator. Nonpositive determinants can indicate "
        "orientation reversal or singularity, including intended reflections. Deformation is not measured accuracy. "
        "Already aligned images use an identity mapping in calibrated physical space; original registration deformation is unknown."
    ),
    "Automatic evidence": (
        "Optional measurements derived from image content, reported separately from independent landmarks and "
        "never pooled with them. Both compare the fixed image with the moving image resampled through each "
        "registration on the fixed analysis grid. The residual shift map estimates per-tile shifts by phase "
        "correlation with sub-pixel refinement; tiles with incomplete coverage, low texture, post-shift correlation "
        "below 0.5, or shifts above a quarter tile are rejected, and shifts are reported in the fixed frame. "
        "Automatic landmarks are detected in the Landmarks tab and reviewed by the user: SIFT correspondences "
        "between the fixed image and the moving image registered through the selected registration, refined by "
        "normalized cross-correlation at native resolution. Outliers above the median plus 3.5 robust standard "
        "deviations are added unticked. Their residuals use the landmark definition G(fixed) - moving in the "
        "moving frame and are summarized separately; headline accuracy uses manual and assisted landmarks only, "
        "which are the independent evidence. Because detection searches near the selected registration's "
        "prediction, comparing registrations on automatic landmarks can favour the one used for detection. "
        "Both depend on image similarity and can fail or be biased for different stains or "
        "modalities, repetitive texture, or tissue damage; too few reliable measurements are reported as "
        "unavailable, not as zero error."
    ),
    "Localization error": (
        "Observed landmark residuals combine registration error with the error of locating each landmark "
        "(localization or click error). Localization precision is measured by blind repeat clicks (pooled "
        "within-landmark standard deviation; precision only), by decoy trials in which a feature is found in a copy "
        "of the same image shifted by a hidden known amount (RMS error including bias; a lower bound because there is "
        "no cross-modal ambiguity), and for assisted and automatic landmarks by re-running the template matcher with "
        "random jitter of position, template size and search start. Fixed-image precision is propagated through the "
        "local Jacobian J of the registration: expected localization covariance = J S_fixed J^T + S_moving. "
        "Corrected RMS = sqrt(max(0, observed RMS^2 - mean localization variance)) estimates the registration error "
        "alone. A residual is within localization noise when its squared Mahalanobis distance is below the 95% "
        "chi-square quantile with 2 degrees of freedom."
    ),
    "Directional bias": (
        "Residual vectors are summarized separately for independent landmarks and automatic landmarks "
        "(G(fixed) - moving, moving frame) and for reliable residual shift tiles (fixed frame); frames are never mixed. "
        "Mean bias is tested against zero with Hotelling's T-squared test. When localization noise has been measured, "
        "each axis is reported as having error when its sum of squared residuals exceeds that noise (chi-square, 5% "
        "level), giving none, horizontal, vertical or both. Otherwise the verdict uses an RMS ratio of 1.5 and cannot "
        "conclude 'none'. Oblique marks an elongated covariance with its principal axis 30 to 60 degrees from an "
        "image axis. Overlapping shift tiles are not independent, so their p-values are optimistic."
    ),
    "Diagnostic figures": (
        "Fixed images appear magenta and registered moving images green. All maps use the fixed analysis grid. Landmark "
        "arrows run from the observed to the predicted position; residuals are mapped to the fixed frame with the local "
        "Jacobian of the registration and lengthened by the stated factor. Area-change colors use a symmetric log2 scale; "
        "purple marks nonpositive determinants and gray marks unavailable samples. Mask agreement is green, fixed-only "
        "magenta, and moving-only cyan. Error and area color limits are shared across candidates within each pair. "
        "Image previews use 1st to 99th percentile contrast and may be reduced for display; numerical measurements are unchanged."
    ),
}

DIRECTION_SOURCES = {
    "independent": "Independent landmarks (moving frame)",
    "automatic": "Automatic landmarks (moving frame)",
    "shift_tiles": "Residual shift tiles (fixed frame)",
}

# Longest side of the images embedded in reports, in pixels.
PREVIEW_PIXELS = 900
# Above this number, landmarks on maps are not numbered and accepted shift tiles are not circled.
MAX_LABELS = 60
NBSP = "\u00a0"

Rows = list[tuple[str, str]]


@dataclass(frozen=True)
class Table:
    """A titled-column table of display text; ``numeric`` columns are right aligned."""

    columns: list[str]
    rows: list[list[str]]
    numeric: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Evidence:
    """One line of the 'What was measured' table."""

    name: str
    result: str
    basis: str
    measured: bool
    status: str = "Measured"
    hint: str = ""


@dataclass
class ReportMaps:
    """Reduced display images of one candidate; extents are left, top, width and height in um."""

    extent: tuple[float, float, float, float]
    fixed: np.ndarray
    moving: np.ndarray
    log2_area: np.ndarray
    nonpositive: np.ndarray
    masks: np.ndarray | None = None
    shift: np.ndarray | None = None
    shift_extent: tuple[float, float, float, float] = (0, 0, 1, 1)

    @property
    def overlay(self) -> np.ndarray:
        """Return fixed (magenta) and registered moving (green) as RGB."""
        return np.stack((self.fixed, self.moving, self.fixed), axis=-1)


@dataclass
class ReportPair:
    """One image pair as presented in a report; ``folder`` prefixes links to its exported files."""

    name: str
    analysis: ValidationAnalysis | None = None
    error: str = ""
    maps: list[ReportMaps] = field(default_factory=list)
    folder: str = ""

    @property
    def message(self) -> str:
        """Explain why a pair has no measurements."""
        return f"Analysis failed: {self.error}" if self.error else "Not analyzed. No measurements are available."

    @property
    def error_limit(self) -> float:
        """Largest independent landmark error of the pair, shared by all candidates."""
        rows = [row for candidate in self.analysis.candidates for row in measured_landmarks(candidate)]
        return max([row["error_um"] for row in rows], default=0.0) or 1.0

    @property
    def area_limit(self) -> float:
        """Symmetric log2 area-change limit of the pair, shared by all candidates."""
        values = [np.abs(maps.log2_area[np.isfinite(maps.log2_area)]) for maps in self.maps]
        return max([0.1, *(float(value.max()) for value in values if value.size)])


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize a preview robustly without changing numerical measurements."""
    image = np.asarray(image, dtype=np.float32)
    finite = image[np.isfinite(image)]
    low, high = np.percentile(finite, (1, 99)) if len(finite) else (0, 1)
    return np.nan_to_num(np.clip((image - low) / max(float(high - low), 1e-12), 0, 1))


def load_report_maps(analysis: ValidationAnalysis, candidate: CandidateAnalysis) -> ReportMaps:
    """Read the stored maps of a candidate, reduced for display."""
    if candidate.map_path is None:
        raise ValueError("Candidate maps are unavailable.")
    grid = analysis.grid
    stride = max(1, math.ceil(max(grid.shape) / PREVIEW_PIXELS))
    with np.load(candidate.map_path) as stored:

        def read(name: str) -> np.ndarray:
            return stored[name][::stride, ::stride]

        (sx, sy), (ox, oy), (height, width) = grid.spacing, grid.origin, grid.shape
        maps = ReportMaps(
            extent=(ox - sx / 2, oy - sy / 2, width * sx, height * sy),
            fixed=normalize_image(read("fixed_image")),
            moving=normalize_image(read("registered_image")),
            log2_area=read("log2_area_ratio"),
            nonpositive=read("nonpositive"),
        )
        if "fixed_mask" in stored and analysis.session.mask_pairs:
            fixed_mask, moving_mask = read("fixed_mask"), read("moving_mask")
            maps.masks = np.repeat(0.45 * maps.fixed[..., None], 3, axis=2)
            for pair in analysis.session.mask_pairs:
                fixed, moving = fixed_mask == pair.fixed_label, moving_mask == pair.moving_label
                maps.masks[fixed & moving] = (0.3, 0.8, 0.3)
                maps.masks[fixed & ~moving] = (1, 0, 1)
                maps.masks[moving & ~fixed] = (0, 0.7, 1)
        if "shift_um" in stored and stored["shift_um"].size:
            maps.shift = stored["shift_um"]
            (ox, oy), (sx, sy) = stored["shift_origin_xy_um"], stored["shift_spacing_xy_um"]
            height, width = maps.shift.shape
            maps.shift_extent = (float(ox - sx / 2), float(oy - sy / 2), float(width * sx), float(height * sy))
    return maps


def nice_number(value: float) -> float:
    """Round a positive number to the nearest 1, 2 or 5 times a power of ten."""
    power = 10.0 ** math.floor(math.log10(value))
    return min((factor * power for factor in (1, 2, 5, 10)), key=lambda option: abs(math.log(option / value)))


def scale_bar(width_um: float) -> tuple[float, str]:
    """Return the length and label of a scale bar for an image of the given width."""
    length = nice_number(0.12 * width_um)
    return length, f"{length / 1000:g} mm" if length >= 1000 else f"{length:g} um"


def number(value: float | None, significant: int = 3) -> str:
    """Format a number with about ``significant`` digits, never dropping digits left of the decimal point."""
    if value is None:
        return "Unavailable"
    if isinstance(value, int) or value == 0 or not math.isfinite(value):
        return f"{value:,}" if isinstance(value, int) else f"{value:g}"
    digits = max(0, significant - 1 - math.floor(math.log10(abs(value))))
    return f"{value:,.{digits}f}" if digits <= 6 else f"{value:.{significant}g}"


def um(value: float | None, significant: int = 3) -> str:
    """Format a distance; the unit stays on the line of its number."""
    return "Unavailable" if value is None else f"{number(value, significant)}{NBSP}um"


def percent(fraction: float | None) -> str:
    """Format a fraction as a percentage without rounding an incomplete fraction up to 100%."""
    if fraction is None:
        return "Unavailable"
    return ">99.9%" if 0.9995 <= fraction < 1 else f"{100 * fraction:.3g}%"


def p_value(value: float) -> str:
    """Format a p-value."""
    return f"p{NBSP}<{NBSP}0.001" if value < 0.001 else f"p{NBSP}={NBSP}{value:.3g}"


def _pair(x: float | None, y: float | None, unit: str = f"{NBSP}um") -> str:
    """Format two related numbers with the decimals that suit the larger one."""
    if x is None or y is None:
        return "Unavailable"
    largest = max(abs(x), abs(y))
    digits = min(6, max(0, 2 - math.floor(math.log10(largest)))) if largest > 0 else 0
    return f"{x:,.{digits}f}, {y:,.{digits}f}{unit}"


def _area(value: float) -> str:
    return f"{number(value / 1e6)} mm2" if value >= 1e5 else f"{um(value)}2"


def date_text(created: str) -> str:
    """Format an ISO timestamp for reading, or return it unchanged."""
    try:
        moment = datetime.fromisoformat(created)
    except ValueError:
        return created
    zone = moment.tzname() or ""
    return f"{moment.day} {moment:%B %Y, %H:%M} {zone}".strip()


def file_name(path: str) -> str:
    """Return the last component of a POSIX or Windows path."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def privacy_text(include_paths: bool) -> str:
    """Say whether the report retains source directories."""
    return (
        "Source directory paths included." if include_paths else "Source directory paths omitted; filenames retained."
    )


# Landmarks
def measured_landmarks(candidate: CandidateAnalysis, *, automatic: bool = False) -> list[dict[str, Any]]:
    """Return measured independent or automatic landmark rows, largest error first."""
    rows = [
        row
        for row in candidate.landmarks
        if (row.get("source") == "automatic") == automatic and row.get("error_um") is not None
    ]
    return sorted(rows, key=lambda row: -row["error_um"])


def excluded_landmarks(candidate: CandidateAnalysis, *, automatic: bool = False) -> Rows:
    """Group excluded landmark identifiers by reason."""
    return _group_landmarks(candidate, "excluded", automatic)


def landmark_cautions(candidate: CandidateAnalysis) -> Rows:
    """Group included independent landmarks that need review by warning."""
    return _group_landmarks(candidate, "warning", automatic=False)


def _group_landmarks(candidate: CandidateAnalysis, key: str, automatic: bool) -> Rows:
    groups: dict[str, list[str]] = {}
    for row in candidate.landmarks:
        if row.get(key) and (row.get("source") == "automatic") == automatic:
            groups.setdefault(str(row[key]), []).append(str(row["id"]))
    return [(reason, ", ".join(names)) for reason, names in groups.items()]


def fixed_residual(row: dict[str, Any]) -> tuple[float, float]:
    """Return a landmark residual in the fixed frame, in which every report map is drawn."""
    dx, dy = row.get("fixed_dx_um"), row.get("fixed_dy_um")
    return (row["dx_um"], row["dy_um"]) if dx is None or dy is None else (dx, dy)


def arrow_magnification(rows: list[dict[str, Any]], maps: ReportMaps) -> int:
    """Return the magnification that draws the longest residual at about a tenth of the image."""
    longest = max([math.hypot(*fixed_residual(row)) for row in rows], default=0.0)
    return max(1, round(nice_number(0.1 * max(maps.extent[2:]) / longest))) if longest > 0 else 1


def shift_scale(shift: np.ndarray) -> tuple[float, str]:
    """Return the upper color limit of a shift map and its label; outliers saturate when there are many tiles."""
    values = shift[np.isfinite(shift)]
    limit = float(values.max()) or 1.0
    if len(values) <= MAX_LABELS:
        return limit, um(limit)
    limit = float(np.percentile(values, 95)) or limit
    return limit, f"{um(limit)} or more"


def landmark_table(candidate: CandidateAnalysis) -> Table:
    """List measured independent landmarks, numbered as on the map; the last numeric column is the error."""
    rows = measured_landmarks(candidate)
    noise = any(row.get("within_noise") is not None for row in rows)
    largest = max([abs(row["error_um"]) for row in rows], default=0)
    digits = min(6, max(1, 2 - math.floor(math.log10(largest)))) if largest > 0 else 2
    columns = ["#", "ID", "Source", *(["Within noise"] if noise else []), "dX", "dY", "Error (um)"]
    lines = []
    for index, row in enumerate(rows, 1):
        within = {None: "Unknown", True: "Yes", False: "No"}[row.get("within_noise")]
        lines.append(
            [
                str(index),
                str(row["id"]),
                str(row.get("source", "manual")).capitalize(),
                *([within] if noise else []),
                *(f"{row[key]:.{digits}f}" for key in ("dx_um", "dy_um", "error_um")),
            ]
        )
    count = len(columns)
    return Table(columns, lines, frozenset({0, count - 3, count - 2, count - 1}))


def comparison_table(pair: ReportPair) -> Table:
    """Compare the independent landmark error of every candidate; other evidence is added for several candidates."""
    candidates = pair.analysis.candidates
    keys = (("Mean", "mean"), ("Median", "median"), ("RMS", "rms"), ("P95", "p95"), ("Max", "maximum"))
    extra = (
        ("Corrected RMS", lambda c: c.localization.get("independent", {}).get("corrected_rms")),
        ("Automatic median", lambda c: c.automatic.get("median")),
        ("Shift median", lambda c: c.residual_map.get("median")),
    )
    shown = [item for item in extra if len(candidates) > 1 and any(item[1](c) is not None for c in candidates)]
    rows = [
        [
            candidate.name,
            _used(candidate.validation),
            *(_blank(candidate.validation.get(key)) for _, key in keys),
            *(_blank(read(candidate)) for _, read in shown),
        ]
        for candidate in candidates
    ]
    columns = ["Registration", "Used", *(name for name, _ in keys), *(name for name, _ in shown)]
    return Table(columns, rows, frozenset(range(1, len(columns))))


def _blank(value: float | None) -> str:
    return "-" if value is None else number(value)


def _used(stats: dict[str, Any]) -> str:
    return f"{stats.get('count', 0):,} of {stats.get('total', 0):,}"


# Sentences
def headline(candidate: CandidateAnalysis) -> str:
    """State the independent landmark error of a candidate in one sentence."""
    stats = candidate.validation
    if not stats.get("count"):
        return "Landmark error was not measured."
    if stats["count"] == 1:
        return f"Landmark error is {um(stats['median'], 2)} at the one landmark used."
    return f"Median landmark error is {um(stats['median'], 2)}; the largest is {um(stats['maximum'], 2)}."


def comparison_headline(pair: ReportPair) -> str:
    """State the range of independent landmark error over several candidates."""
    medians = [c.validation["median"] for c in pair.analysis.candidates if c.validation.get("count")]
    if not medians:
        return "Landmark error was not measured."
    low, high = number(min(medians), 2), number(max(medians), 2)
    values = f"is {low} um" if low == high else f"ranges from {low} to {high} um"
    return f"Median landmark error {values} across {len(pair.analysis.candidates)} registrations."


def summary_paragraphs(pair: ReportPair, candidate: CandidateAnalysis) -> list[str]:
    """Explain the headline: landmarks used, RMS in pixels, systematic offset and landmark placement error."""
    stats = candidate.validation
    paragraphs = [candidate.error] if candidate.error else []
    count, total = stats.get("count", 0), stats.get("total", 0)
    if not count:
        text = (
            f"None of the {total:,} independent landmarks could be used."
            if total
            else "No independent landmarks were placed."
        )
        return [*paragraphs, text]
    if count == total:
        text = (
            "The only independent landmark was used."
            if count == 1
            else f"All {count:,} independent landmarks were used."
        )
    else:
        text = f"{count:,} of {total:,} independent landmarks were used."
    if count > 1:
        text += f" RMS error is {um(stats['rms'], 2)}"
        spacing = pair.analysis.session.moving.geometry.spacing
        if spacing[0] == spacing[1]:
            pixels = number(stats["rms"] / spacing[0], 2)
            text += f", which is {pixels} pixels at {spacing[0]:g} um per pixel in the moving image"
        text += "."
    direction = candidate.direction.get("independent", {})
    if direction.get("bias_p") is not None:
        text += " " + _offset_sentence(direction)
    paragraphs.append(text)
    noise = candidate.localization.get("independent", {})
    if noise.get("count"):
        paragraphs.append(
            f"Placing the landmarks accounts for {um(noise['fle_rms'], 2)} RMS. "
            f"Without it, the RMS error is {um(noise['corrected_rms'], 2)}."
        )
    else:
        paragraphs.append("Click noise was not measured, so these errors include the error of placing each landmark.")
    return paragraphs


def _offset_sentence(stats: dict[str, Any]) -> str:
    offset = _pair(stats["mean_dx"], stats["mean_dy"])
    if stats["bias_p"] < 0.05:
        return f"The mean offset (dX, dY {offset}) is significantly different from zero ({p_value(stats['bias_p'])})."
    return f"The mean offset is not significantly different from zero ({p_value(stats['bias_p'])})."


def _direction_result(stats: dict[str, Any]) -> str:
    known = stats.get("sigma_x") is not None
    return {
        "none": "No error beyond localization noise",
        "horizontal": "Along X only, beyond noise" if known else "Mainly along X",
        "vertical": "Along Y only, beyond noise" if known else "Mainly along Y",
        "both": "Both axes",
    }[stats["verdict"]]


def direction_sentence(stats: dict[str, Any]) -> str:
    """Describe the direction of independent landmark error."""
    along = "Error exceeds the localization noise only along" if stats.get("sigma_x") else "Error lies mainly along"
    text = {
        "none": "Error does not exceed the localization noise on either axis",
        "horizontal": f"{along} X",
        "vertical": f"{along} Y",
        "both": "Error appears on both axes",
    }[stats["verdict"]]
    if stats.get("oblique"):
        text += f" and is elongated along a {stats['angle_deg']:.0f} degree diagonal"
    return text + "."


def is_aligned(candidate: CandidateAnalysis) -> bool:
    """Return whether the images were supplied already aligned, so the mapping is the identity."""
    return candidate.deformation.get("reference", "").startswith("Identity mapping")


def evidence(candidate: CandidateAnalysis) -> list[Evidence]:
    """Summarize every kind of evidence, including what is missing and how to add it."""
    return [
        _landmark_evidence(candidate),
        _direction_evidence(candidate),
        _shift_evidence(candidate),
        _deformation_evidence(candidate),
        _noise_evidence(candidate),
        _fitting_evidence(candidate),
        _overlap_evidence(candidate),
        _automatic_evidence(candidate),
    ]


def _error_result(stats: dict[str, Any]) -> str:
    return f"RMS {um(stats['rms'])}, median {um(stats['median'])}"


def _landmark_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.validation, "Independent landmarks"
    basis = f"{_used(stats)} landmarks"
    if stats.get("count"):
        return Evidence(name, _error_result(stats), basis, True)
    hint = "Place matching points in the Landmarks tab."
    return Evidence(name, "No usable landmarks", basis, False, "Not measured", hint)


def _direction_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.direction.get("independent", {}), "Direction of error"
    basis = f"{stats.get('count', 0):,} landmarks"
    if stats.get("verdict", "unavailable") == "unavailable":
        return Evidence(name, stats.get("reason") or "No landmark residuals", basis, False, "Not measured")
    result = _direction_result(stats)
    if stats.get("bias_p") is not None:
        change = "significant" if stats["bias_p"] < 0.05 else "no significant"
        result += f", {change} mean offset ({p_value(stats['bias_p'])})"
    return Evidence(name, result, basis, True)


def _shift_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.residual_map, "Residual shift map"
    if not stats:
        hint = "Turn on Residual shift map in the Analysis tab."
        return Evidence(name, "Not requested", "No tiles", False, "Not measured", hint)
    basis = f"{stats['valid_tiles']:,} of {stats['tiles']:,} tiles ({percent(stats['valid_fraction'])})"
    if stats.get("reason"):
        result = stats["reason"].removeprefix("Unavailable: ")
        return Evidence(name, result[:1].upper() + result[1:], basis, False, "Not available")
    return Evidence(name, f"Median {um(stats['median'])} in the accepted tiles", basis, True)


def _deformation_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.deformation, "Deformation"
    basis = f"{percent(stats.get('derivative_coverage'))} of the analysis grid"
    if is_aligned(candidate):
        return Evidence(name, "No area change: identity mapping", basis, False, "By definition")
    if stats.get("median") is None:
        return Evidence(name, "No valid samples", basis, False, "Not available")
    result = f"Jacobian {number(stats['minimum'])} to {number(stats['maximum'])}, median {number(stats['median'])}"
    if stats["nonpositive_fraction"]:
        result += f"; {percent(stats['nonpositive_fraction'])} nonpositive"
    return Evidence(name, result, basis, True)


def _noise_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.localization.get("independent", {}), "Localization noise"
    count = stats.get("count", 0)
    basis = f"{count:,} of {count + stats.get('missing', 0):,} landmarks"
    if count:
        result = f"{um(stats['fle_rms'])} RMS; corrected landmark RMS {um(stats['corrected_rms'])}"
        return Evidence(name, result, basis, True)
    hint = "Run re-clicks or decoy trials in the Landmarks tab."
    return Evidence(name, "Manual click noise unknown", basis, False, "Not measured", hint)


def _fitting_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.fitting, "Fitting residuals"
    if stats.get("count"):
        return Evidence(name, _error_result(stats), f"{stats['count']:,} fitting landmarks", True)
    if is_aligned(candidate):
        hint = "Add the Register project or Elastix directory that aligned these images."
        result = "Images were supplied already aligned"
        return Evidence(name, result, "No fitting landmarks", False, "Not available", hint)
    result = stats.get("reason") or "Original fitting landmarks unavailable"
    return Evidence(name, result, "No fitting landmarks", False, "Not available")


def _overlap_evidence(candidate: CandidateAnalysis) -> Evidence:
    name = "Region overlap"
    scores = [row["dice"] for row in candidate.masks if row.get("dice") is not None]
    basis = f"{len(scores):,} of {len(candidate.masks):,} regions" if candidate.masks else "No regions"
    if scores:
        result = f"Dice {min(scores):.3f}"
        if len(scores) > 1:
            result += f" to {max(scores):.3f}"
        return Evidence(name, result, basis, True)
    if candidate.masks:
        return Evidence(name, "Both labels are empty in every region", basis, False, "Not available")
    if candidate.mask_reason.startswith("No segmentation masks supplied"):
        hint = "Load a fixed and a moving mask in the Region overlap tab."
        return Evidence(name, "No segmentation masks supplied", "No masks", False, "Not measured", hint)
    return Evidence(name, candidate.mask_reason or "No regions compared", basis, False, "Not measured")


def _automatic_evidence(candidate: CandidateAnalysis) -> Evidence:
    stats, name = candidate.automatic, "Automatic landmarks"
    if not stats:
        hint = "Use Detect landmarks in the Landmarks tab."
        return Evidence(name, "None detected", "No landmarks", False, "Not measured", hint)
    basis = f"{_used(stats)} landmarks"
    if stats.get("reason") or not stats.get("count"):
        return Evidence(name, stats.get("reason") or "No usable landmarks", basis, False, "Not available")
    return Evidence(name, _error_result(stats), basis, True)


# Detail tables
def _offset_rows(stats: dict[str, Any], note: str = "") -> Rows:
    if stats.get("verdict", "unavailable") == "unavailable":
        return []
    rows = [("Mean offset dX, dY", _pair(stats["mean_dx"], stats["mean_dy"]))]
    if stats.get("bias_p") is not None:
        verdict = "Significant" if stats["bias_p"] < 0.05 else "Not significant"
        rows.append(("Offset differs from zero", f"{verdict} (Hotelling {p_value(stats['bias_p'])}{note})"))
    rows.append(("RMS dX, dY", _pair(stats["rms_dx"], stats["rms_dy"])))
    return rows


def direction_rows(stats: dict[str, Any]) -> Rows:
    """Tabulate a direction-bias result, or return no rows if it is unavailable."""
    rows = _offset_rows(stats)
    if not rows:
        return []
    axis = f"{stats['angle_deg']:.0f} deg" + (", oblique" if stats.get("oblique") else "")
    rows += [("Axes with error", _direction_result(stats)), ("Principal axis", axis)]
    if stats.get("sigma_x") is not None:
        rows.append(("Localization noise dX, dY", _pair(stats["sigma_x"], stats["sigma_y"])))
    basis = stats["basis"]
    return [*rows, ("Basis", basis[:1].upper() + basis[1:])]


def shift_rows(candidate: CandidateAnalysis) -> Rows:
    """Tabulate the residual shift map in the fixed frame."""
    stats = candidate.residual_map
    rows = [
        ("Accepted tiles", f"{stats['valid_tiles']:,} of {stats['tiles']:,} ({percent(stats['valid_fraction'])})"),
    ]
    if stats.get("count"):
        rows += _statistics_rows(stats, " shift")
    return [
        *rows,
        *_offset_rows(candidate.direction.get("shift_tiles", {}), ", optimistic because tiles overlap"),
        ("Tile size", f"{um(stats['tile_um'])}"),
        ("Resolution", f"{um(stats['resolution_um'])}"),
    ]


def _statistics_rows(stats: dict[str, Any], suffix: str) -> Rows:
    return [
        (f"Median{suffix}", f"{um(stats['median'])}"),
        (f"Mean{suffix}", f"{um(stats['mean'])}"),
        (f"RMS{suffix}", f"{um(stats['rms'])}"),
        ("P95, maximum", _pair(stats["p95"], stats["maximum"])),
    ]


def automatic_rows(candidate: CandidateAnalysis) -> Rows:
    """Tabulate automatic landmarks in the moving frame."""
    stats = candidate.automatic
    rows = [("Used landmarks", _used(stats)), ("Outliers", f"{stats.get('outliers', 0):,}")]
    if stats.get("count"):
        rows += _statistics_rows(stats, " error")
    return rows + _offset_rows(candidate.direction.get("automatic", {}))


def fitting_rows(candidate: CandidateAnalysis) -> Rows:
    """Tabulate the residuals of the landmarks that produced the registration."""
    return [("Fitting landmarks", f"{candidate.fitting['count']:,}"), *_statistics_rows(candidate.fitting, " residual")]


def deformation_rows(candidate: CandidateAnalysis) -> Rows:
    """Tabulate the Jacobian determinant of the registration."""
    stats = candidate.deformation
    if not stats:
        return []
    valid = f"{percent(stats['derivative_coverage'])} ({stats['valid_count']:,} of {stats['total_count']:,} samples)"
    rows = [
        ("Jacobian, minimum to maximum", f"{number(stats['minimum'])} to {number(stats['maximum'])}"),
        ("Jacobian, median and P95", _pair(stats["median"], stats["p95"], "")),
        ("Nonpositive samples", percent(stats["nonpositive_fraction"])),
        ("Source coverage", percent(stats["coverage"])),
        ("Derivative coverage", valid),
        ("Direction", "Fixed to moving, global affine included"),
    ]
    return rows if stats["median"] is not None else rows[3:]


def deformation_sentence(candidate: CandidateAnalysis) -> str:
    """Describe where the deformation comes from."""
    reference = candidate.deformation.get("reference", "Imported registration transform.")
    if is_aligned(candidate):
        return f"{reference} The area change is zero by definition."
    return f"{reference} Expansion and compression describe the registration, not its accuracy."


def overlap_table(candidate: CandidateAnalysis) -> Table:
    """List the overlap of each pair of corresponding regions."""
    rows = [
        [
            row.get("name") or f"{row['fixed_label']} / {row['moving_label']}",
            *("-" if row[key] is None else f"{row[key]:.3f}" for key in ("dice", "iou")),
            *(_area(row[f"{key}_area_um2"]) for key in ("fixed", "moving", "intersection")),
            percent(row["joint_coverage"]),
        ]
        for row in candidate.masks
    ]
    columns = ["Region", "Dice", "IoU", "Fixed area", "Moving area", "Shared area", "Joint coverage"]
    return Table(columns, rows, frozenset(range(1, len(columns))))


def localization_rows(localization: dict[str, Any]) -> list[dict[str, Any]]:
    """Tabulate localization precision and the registration error budget for independent and automatic evidence.

    Returns an empty list for results analyzed without localization support.
    """
    if not localization:
        return []
    manual, matcher = localization.get("manual") or {}, localization.get("matcher") or {}
    groups = [localization.get("independent") or {}, localization.get("automatic") or {}]
    matcher_text = _xy(matcher.get("sigma_moving_xy")) or matcher.get("reason") or "Not requested"
    manual_used = manual.get("method") or "Not measured"

    def both(key: str) -> list[Any]:
        return [group.get(key) for group in groups]

    rows: list[tuple[str, Any, Any]] = [
        ("Manual click estimate", manual_used, "Not used"),
        ("Fixed click SD XY (um)", _xy(manual.get("sigma_fixed_xy")), "Not used"),
        ("Moving click SD XY (um)", _xy(manual.get("sigma_moving_xy")), "Not used"),
        ("Matcher SD XY (um)", matcher_text, matcher_text),
        (
            "Residuals with a noise estimate",
            *(f"{g.get('count', 0)}/{g.get('count', 0) + g.get('missing', 0)}" for g in groups),
        ),
        ("Observed RMS (um)", *both("observed_rms")),
        ("Localization RMS (um)", *both("fle_rms")),
        ("Corrected RMS (um)", *both("corrected_rms")),
        ("Localization share of squared error", *both("fraction_localization")),
        (
            "Within localization noise",
            *(f"{g['within_noise']}/{g['count']}" if g.get("count") else None for g in groups),
        ),
    ]
    if manual.get("note"):
        rows.append(("Note", manual["note"], ""))
    return [{"statistic": name, "independent": a, "automatic": b} for name, a, b in rows]


def _xy(value: tuple[float, float] | None) -> str | None:
    return None if value is None else f"{value[0]:.4g}, {value[1]:.4g}"


def noise_table(candidate: CandidateAnalysis) -> Table | None:
    """Tabulate localization noise, or return ``None`` when nothing about it was measured."""
    values = candidate.localization
    measured = (values.get("manual") or {}).get("method") or (values.get("matcher") or {}).get("sigma_moving_xy")
    if not measured:
        return None
    automatic = bool(candidate.automatic)
    rows = []
    for row in localization_rows(values):
        cells = [row["independent"], row["automatic"]] if automatic else [row["independent"]]
        if any(cell not in (None, "Not used") for cell in cells):
            rows.append(
                [
                    row["statistic"],
                    *("-" if c is None else number(c) if isinstance(c, float) else str(c) for c in cells),
                ]
            )
    return Table(["", "Independent landmarks", *(["Automatic landmarks"] if automatic else [])], rows)


# Inputs
def input_table(analysis: ValidationAnalysis) -> Table:
    """Compare the images and masks side by side."""
    session = analysis.session
    names = ("Fixed", "Moving", "Fixed mask", "Moving mask")
    images = (session.fixed, session.moving, session.fixed_mask, session.moving_mask)
    shown = [(name, image) for name, image in zip(names, images, strict=True) if image is not None]

    def channel(image: Any) -> str:
        labels = image.channel_names
        return f"{image.channel}: {labels[image.channel]}" if image.channel < len(labels) else str(image.channel)

    def calibration(image: Any) -> str:
        source = {"user": "user", "registration": "registration"}.get(image.calibration_source)
        if not image.calibration_confirmed:
            return f"From {source}, not confirmed" if source else "Not confirmed"
        return f"Confirmed by {source}" if source else "Confirmed"

    fields = (
        ("File", lambda image: image.path),
        ("Size, X x Y (px)", lambda image: f"{image.geometry.shape[1]:,} x {image.geometry.shape[0]:,}"),
        ("Pixel spacing, X x Y (um)", lambda image: f"{image.geometry.spacing[0]:g} x {image.geometry.spacing[1]:g}"),
        ("Origin, X, Y (um)", lambda image: f"{image.geometry.origin[0]:g}, {image.geometry.origin[1]:g}"),
        ("Channel", channel),
        ("Calibration", calibration),
        ("Fingerprint", lambda image: image.fingerprint[:12] or "-"),
    )
    rows = [[label, *(read(image) for _, image in shown)] for label, read in fields]
    return Table(["", *(name for name, _ in shown)], rows)


def registration_table(analysis: ValidationAnalysis) -> Table | None:
    """List the imported registrations, or return ``None`` if the images were already aligned."""
    imported = [candidate for candidate in analysis.session.candidates if candidate.kind != "aligned"]
    if not imported:
        return None
    rows = [[c.name, c.kind.capitalize(), c.path, c.source or "-", c.fingerprint[:12] or "-"] for c in imported]
    return Table(["Registration", "Type", "File", "Source", "Fingerprint"], rows)


def setting_rows(analysis: ValidationAnalysis) -> Rows:
    """List the analysis grid and options."""
    session, grid = analysis.session, analysis.grid
    tile = "automatic tile size" if session.auto_tile_um is None else f"{um(session.auto_tile_um)} tiles"
    return [
        ("Analysis grid, X x Y", f"{grid.shape[1]:,} x {grid.shape[0]:,} samples"),
        ("Grid spacing, X x Y", f"{grid.spacing[0]:g} x {grid.spacing[1]:g} um"),
        ("Grid origin, X, Y", f"{grid.origin[0]:g}, {grid.origin[1]:g} um"),
        ("Requested downsample", f"{session.downsample}"),
        ("Pixel cap", f"{session.max_pixels:,}"),
        ("Residual shift map", f"On, {tile}" if session.auto_residual_map else "Off"),
        ("Matcher jitter", f"{session.matcher_jitter} repeats" if session.matcher_jitter else "Off"),
    ]


def pair_title(pair: ReportPair) -> str:
    """Name the moving and fixed images of an analyzed pair."""
    session = pair.analysis.session
    return f"{file_name(session.moving.path)} (moving) on {file_name(session.fixed.path)} (fixed)"


def study_table(pairs: list[ReportPair]) -> Table:
    """Compare every pair and candidate; pairs without measurements show their message."""
    rows = []
    for pair in pairs:
        if pair.analysis is None:
            rows.append([pair.name, pair.message])
            continue
        # Columns that only exist for several candidates stay in the section of the pair.
        rows.extend([pair.name, *row[:7]] for row in comparison_table(pair).rows)
    return Table(
        ["Moving image", "Registration", "Used", "Mean", "Median", "RMS", "P95", "Max"], rows, frozenset(range(2, 8))
    )


def study_sentence(pairs: list[ReportPair]) -> str:
    """Say what the study compares and how many pairs were measured."""
    done = [pair for pair in pairs if pair.analysis is not None]
    names = {file_name(pair.analysis.session.fixed.path) for pair in done}
    text = f"{len(done)} of {len(pairs)} image pairs were analyzed"
    if names:
        text += f" against the shared fixed image {', '.join(sorted(names))}"
    return f"{text}. Measurements are not pooled across image pairs."


def landmark_values(candidate: CandidateAnalysis, *, automatic: bool) -> Table | None:
    """List every stored value of the independent or automatic landmarks."""
    rows = [row for row in candidate.landmarks if (row.get("source") == "automatic") == automatic]
    if not rows:
        return None
    labels = {
        "id": "ID",
        "source": "Source",
        "fixed_x": "Fixed X",
        "fixed_y": "Fixed Y",
        "moving_x": "Moving X",
        "moving_y": "Moving Y",
        "dx_um": "dX",
        "dy_um": "dY",
        "error_um": "Error",
        "fle_um": "Noise",
        "excluded": "Excluded",
    }
    keys = [key for key in labels if any(row.get(key) not in (None, "") for row in rows)]
    lines = [
        [
            "-" if row.get(k) in (None, "") else f"{row[k]:,.3f}" if isinstance(row[k], float) else str(row[k])
            for k in keys
        ]
        for row in rows
    ]
    text = ("id", "source", "excluded")
    return Table([labels[key] for key in keys], lines, frozenset(i for i, key in enumerate(keys) if key not in text))


def file_links(pair: ReportPair) -> Rows:
    """Return label and relative target of the measurement files exported with a pair."""
    names = ["results.json", "summary.csv", "landmarks.csv", *(["masks.csv"] if _has_masks(pair) else [])]
    names += [f"candidate-{index}.png" for index in range(1, len(pair.analysis.candidates) + 1)]
    return [(name, str(Path(pair.folder, name).as_posix())) for name in names]


def _has_masks(pair: ReportPair) -> bool:
    return any(candidate.masks for candidate in pair.analysis.candidates)

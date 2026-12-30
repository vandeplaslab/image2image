"""Self-contained visual reports and machine-readable validation exports."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from image2image.models.validation import (
    CandidateAnalysis,
    StudyAnalysis,
    ValidationAnalysis,
    ValidationSession,
    image_name,
)
from image2image.utils.validation import CHI2_2D_95, direction_vectors
from image2image.utils.validation_report_content import (
    DIRECTION_SOURCES,
    ReportPair,
    load_report_maps,
    normalize_image,
)
from image2image.utils.validation_report_content import localization_rows as localization_rows
from image2image.utils.validation_report_html import pair_document, study_document
from image2image.utils.validation_report_pdf import write_pdf_report


def _redact_paths(value: Any, sources: tuple[str, ...] = ()) -> Any:
    """Remove directory components from structured paths and paths embedded in messages."""
    if isinstance(value, dict):
        return {_redact_paths(key, sources): _redact_paths(item, sources) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_redact_paths(item, sources) for item in value]
    if not isinstance(value, str):
        return value
    for source in sources:
        value = value.replace(source, source.replace("\\", "/").rsplit("/", 1)[-1])
    # Whole paths and quoted paths can contain spaces. Also handle Windows paths on POSIX hosts.
    if value.startswith(("/", "\\", "~/", "./", "../")) or re.match(r"^[A-Za-z]:[\\/]", value):
        return value.replace("\\", "/").rsplit("/", 1)[-1]
    value = re.sub(
        r"([\"'])([^\"'\n]*[/\\][^\"'\n]*)\1",
        lambda match: match[1] + match[2].replace("\\", "/").rsplit("/", 1)[-1] + match[1],
        value,
    )
    return re.sub(
        r"(?<![\w/\\])(?:[A-Za-z]:[/\\]|[/\\]|\.{1,2}[/\\]|~[/\\])[^\s<>\"'|]+"
        r"|(?<![\w/\\])(?:[\w.-]+[/\\])+[\w.-]+\.[a-zA-Z0-9]+",
        lambda match: match[0].replace("\\", "/").rsplit("/", 1)[-1],
        value,
    )


def _redact_study(study: dict[str, Any], sources: tuple[str, ...]) -> dict[str, Any]:
    """Omit source directories, numbering images that share a filename so the study can still be opened."""
    redacted = _redact_paths(study, sources)
    names = [entry["image"]["path"] for entry in redacted["images"]]
    numbered = {
        entry["image"]["path"]: f"image-{index}/{name}"
        for index, (entry, name) in enumerate(zip(study["images"], names, strict=True), 1)
        if len({e["image"]["path"] for e, n in zip(study["images"], names, strict=True) if n == name}) > 1
    }
    for before, after in zip(study["images"], redacted["images"], strict=True):
        after["image"]["path"] = numbered.get(before["image"]["path"], after["image"]["path"])
    for before, after in zip(study["pairs"], redacted["pairs"], strict=True):
        for role in ("fixed", "moving"):
            if before["session"][role] is not None:
                path = before["session"][role]["path"]
                after["session"][role]["path"] = numbered.get(path, after["session"][role]["path"])
    return redacted


def _source_paths(value: Any) -> tuple[str, ...]:
    if isinstance(value, dict):
        paths = [item for key, item in value.items() if key in ("path", "source") and isinstance(item, str) and item]
        paths.extend(path for item in value.values() for path in _source_paths(item))
        # Also omit known directories when a failure refers to a different file in the same directory.
        for path in tuple(paths):
            separator = "\\" if "\\" in path else "/"
            if separator in path:
                directory = path.rsplit(separator, 1)[0] + separator
                if directory.strip("/\\"):
                    paths.append(directory)
        return tuple(sorted(set(paths), key=len, reverse=True))
    if isinstance(value, list | tuple):
        return tuple(path for item in value for path in _source_paths(item))
    if isinstance(value, str) and (value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[/\\]", value)):
        return (value,)
    return ()


def _report_snapshot(analysis: ValidationAnalysis, sources: tuple[str, ...]) -> ValidationAnalysis:
    session = ValidationSession.model_validate(_redact_paths(analysis.session.model_dump(mode="json"), sources))
    candidates = []
    for candidate in analysis.candidates:
        record = asdict(candidate)
        record.pop("map_path")
        candidates.append(CandidateAnalysis(**_redact_paths(record, sources), map_path=candidate.map_path))
    return replace(analysis, session=session, candidates=candidates, versions=_redact_paths(analysis.versions, sources))


def comparison_rows(analysis: ValidationAnalysis) -> list[dict[str, Any]]:
    """Return comparison rows with explicit metric names, units, and denominators."""
    return [
        {
            "candidate": result.name,
            "status": result.status,
            "transform_reference": result.deformation.get("reference", "Imported registration transform."),
            "validation_count": result.validation.get("count", 0),
            "validation_eligible": result.validation.get("eligible", 0),
            **{
                f"validation_{key}_um": result.validation.get(key)
                for key in ("mean", "median", "rms", "p95", "maximum")
            },
            "fitting_rms_um": result.fitting.get("rms"),
            "coverage": result.deformation.get("coverage"),
            "nonpositive_fraction": result.deformation.get("nonpositive_fraction"),
            "automatic_count": result.automatic.get("count"),
            "automatic_eligible": result.automatic.get("eligible"),
            "automatic_median_um": result.automatic.get("median"),
            "residual_map_valid_fraction": result.residual_map.get("valid_fraction"),
            "residual_map_median_um": result.residual_map.get("median"),
            "localization_rms_um": result.localization.get("independent", {}).get("fle_rms"),
            "corrected_rms_um": result.localization.get("independent", {}).get("corrected_rms"),
        }
        for result in analysis.candidates
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or (list(rows[0]) if rows else ["candidate"]))
        writer.writeheader()
        writer.writerows(rows)


def plot_validation_candidate(
    analysis: ValidationAnalysis,
    result: CandidateAnalysis,
    *,
    error_limit: float | None = None,
    area_limit: float | None = None,
) -> bytes:
    """Render calibrated overlays and point measurements as a standalone PNG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if result.map_path is None:
        raise ValueError("Candidate maps are unavailable.")
    with np.load(result.map_path) as stored:
        stride = max(1, int(np.ceil(max(analysis.grid.shape) / 1000)))
        arrays = {
            name: stored[name][::stride, ::stride]
            if stored[name].ndim >= 2 and not name.startswith("shift")
            else stored[name]
            for name in stored.files
            if name not in ("origin_xy_um", "spacing_xy_um")
        }
    automatic = "shift_um" in arrays or bool(result.automatic)
    fig = Figure(figsize=(12, 13.5 if automatic else 9), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3 if automatic else 2, 2)
    grid = analysis.grid
    sx, sy = grid.spacing
    ox, oy = grid.origin
    height, width = grid.shape
    extent = (ox - sx / 2, ox + (width - 0.5) * sx, oy + (height - 0.5) * sy, oy - sy / 2)
    fixed = normalize_image(arrays["fixed_image"])
    moving = normalize_image(arrays["registered_image"])
    axes[0, 0].imshow(np.stack((fixed, moving, fixed), axis=-1), extent=extent)
    axes[0, 0].set_title("Fixed (magenta) / registered moving (green)")
    rows = [row for row in result.landmarks if row["error_um"] is not None and row.get("source") != "automatic"]
    if rows:
        errors = np.array([r["error_um"] for r in rows])
        x, y = np.array([[r["moving_x"], r["moving_y"]] for r in rows]).T
        scatter = axes[0, 1].scatter(
            x, y, c=errors, vmin=0, vmax=error_limit or max(float(errors.max()), 1), cmap="magma", s=35
        )
        axes[0, 1].quiver(
            x,
            y,
            [r["dx_um"] for r in rows],
            [r["dy_um"] for r in rows],
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#3274a1",
        )
        axes[0, 1].invert_yaxis()
        axes[0, 1].set_aspect("equal", adjustable="datalim")
        fig.colorbar(scatter, ax=axes[0, 1], label="Validation error (um)")
    else:
        axes[0, 1].text(0.5, 0.5, "No independent validation landmarks", ha="center", transform=axes[0, 1].transAxes)
    axes[0, 1].set_title("Measured landmarks and residuals - moving frame")
    area = arrays["log2_area_ratio"]
    finite_area = np.abs(area[np.isfinite(area)])
    limit = area_limit or (max(float(finite_area.max()), 0.1) if len(finite_area) else 1)
    im = axes[1, 0].imshow(np.ma.masked_invalid(area), cmap="coolwarm", vmin=-limit, vmax=limit, extent=extent)
    flags = np.zeros((*area.shape, 4), dtype=np.float32)
    flags[arrays["nonpositive"]] = (0.5, 0.0, 0.5, 1.0)
    axes[1, 0].imshow(flags, extent=extent)
    axes[1, 0].set_facecolor("#dddddd")
    axes[1, 0].set_title("Local area change; purple = nonpositive Jacobian")
    fig.colorbar(im, ax=axes[1, 0], label="log2 moving-to-fixed area ratio; + expansion / - compression")
    if "fixed_mask" in arrays and analysis.session.mask_pairs:
        disagreement = np.zeros((*fixed.shape, 3), dtype=np.float32)
        for pair in analysis.session.mask_pairs:
            a, b = arrays["fixed_mask"] == pair.fixed_label, arrays["moving_mask"] == pair.moving_label
            disagreement[a & b] = (0.3, 0.8, 0.3)
            disagreement[a & ~b] = (1, 0, 1)
            disagreement[b & ~a] = (0, 0.7, 1)
        axes[1, 1].imshow(disagreement, extent=extent)
    else:
        axes[1, 1].text(
            0.5, 0.5, "Region overlap unavailable; see report notes", ha="center", transform=axes[1, 1].transAxes
        )
    axes[1, 1].set_title("Masks: green agreement, magenta fixed, cyan moving")
    if automatic:
        _plot_automatic(fig, axes[2], arrays, result, fixed, extent)
    for ax in axes.flat:
        ax.set_xlabel("X (um)")
        ax.set_ylabel("Y (um)")
    fig.suptitle(result.name)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    return buffer.getvalue()


def _plot_automatic(
    fig: Any, axes: Any, arrays: dict[str, np.ndarray], result: CandidateAnalysis, fixed: np.ndarray, extent: tuple
) -> None:
    """Draw the residual shift map and automatic landmark residuals."""
    if "shift_um" in arrays:
        (ox, oy), (sx, sy) = arrays["shift_origin_xy_um"], arrays["shift_spacing_xy_um"]
        height, width = arrays["shift_um"].shape
        tiles = (ox - sx / 2, ox + (width - 0.5) * sx, oy + (height - 0.5) * sy, oy - sy / 2)
        axes[0].imshow(fixed, cmap="gray", extent=extent)
        shown = axes[0].imshow(np.ma.masked_invalid(arrays["shift_um"]), cmap="magma", alpha=0.7, extent=tiles)
        fig.colorbar(shown, ax=axes[0], label="Residual shift (um, fixed frame)")
    else:
        axes[0].text(0.5, 0.5, "Residual shift map not requested", ha="center", transform=axes[0].transAxes)
    axes[0].set_title("Residual shift map; blank tiles rejected")
    rows = [row for row in result.landmarks if row.get("source") == "automatic" and row["error_um"] is not None]
    if rows:
        errors = np.array([r["error_um"] for r in rows])
        x, y = np.array([[r["moving_x"], r["moving_y"]] for r in rows]).T
        scatter = axes[1].scatter(x, y, c=errors, vmin=0, vmax=max(float(errors.max()), 1e-9), cmap="magma", s=12)
        axes[1].invert_yaxis()
        axes[1].set_aspect("equal", adjustable="datalim")
        fig.colorbar(scatter, ax=axes[1], label="Automatic landmark error (um, moving frame)")
    else:
        message = result.automatic.get("reason") or "No automatic landmarks detected"
        axes[1].text(0.5, 0.5, message, ha="center", wrap=True, transform=axes[1].transAxes)
    axes[1].set_title("Automatic landmarks - moving frame")


def direction_colors(
    dx: np.ndarray, dy: np.ndarray, valid: np.ndarray, limit: float | None = None
) -> tuple[np.ndarray, float]:
    """Color residual vectors by direction (hue) and magnitude (brightness); invalid samples are gray.

    Hue follows ``atan2(dy, dx)`` in image coordinates (Y down), matching :func:`direction_wheel`.
    Brightness saturates at ``limit``, by default the 95th percentile of valid magnitudes.

    Returns
    -------
    tuple
        Float32 RGB array of shape ``dx.shape + (3,)`` and the magnitude limit used.
    """
    from matplotlib.colors import hsv_to_rgb

    dx, dy = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(dx) & np.isfinite(dy)
    magnitude = np.hypot(np.nan_to_num(dx), np.nan_to_num(dy))
    if limit is None:
        limit = float(np.percentile(magnitude[valid], 95)) if valid.any() else 1.0
    limit = max(limit, 1e-12)
    hsv = np.ones((*dx.shape, 3))
    hsv[..., 0] = (np.arctan2(np.nan_to_num(dy), np.nan_to_num(dx)) / (2 * np.pi)) % 1
    hsv[..., 2] = np.clip(magnitude / limit, 0, 1)
    rgb = hsv_to_rgb(hsv).astype(np.float32)
    rgb[~valid] = 0.5
    return rgb, limit


def direction_wheel(size: int = 96) -> np.ndarray:
    """Return an RGBA color wheel (Y down) for :func:`direction_colors`; outside the disk is transparent."""
    yy, xx = np.mgrid[:size, :size]
    dx, dy = (xx - (size - 1) / 2) / (size / 2), (yy - (size - 1) / 2) / (size / 2)
    inside = np.hypot(dx, dy) <= 1
    rgb, _ = direction_colors(dx, dy, inside, 1.0)
    return np.dstack((rgb, inside.astype(np.float32)))


def direction_text(stats: dict[str, Any]) -> str:
    """Summarize a direction-bias result in one short paragraph."""
    if not stats or stats.get("verdict") == "unavailable":
        return stats.get("reason") or "Directional summary unavailable."
    text = f"Error direction: {stats['verdict']}"
    if stats.get("oblique"):
        text += f" (oblique, principal axis {stats['angle_deg']:.0f} deg)"
    text += f". Basis: {stats['basis']}. Mean bias dX {stats['mean_dx']:.4g} um, dY {stats['mean_dy']:.4g} um"
    if stats.get("bias_p") is not None:
        text += f" (Hotelling p = {stats['bias_p']:.3g})"
    text += f"; RMS dX {stats['rms_dx']:.4g} um, dY {stats['rms_dy']:.4g} um."
    if stats.get("note"):
        text += f" {stats['note']}"
    return text


def plot_direction_bias(target: Any, rose: Any, dx: np.ndarray, dy: np.ndarray, stats: dict[str, Any]) -> None:
    """Draw a residual target plot and a magnitude-weighted rose diagram.

    Parameters
    ----------
    target
        Cartesian Matplotlib axes; X right and Y down, matching image coordinates.
    rose
        Polar Matplotlib axes; angles increase clockwise from +X, so 90 deg points down (+Y).
    dx, dy
        Residual components in um.
    stats
        Output of :func:`image2image.utils.validation.direction_bias`.
    """
    from matplotlib.patches import Circle, Ellipse

    finite = np.isfinite(dx) & np.isfinite(dy)
    dx, dy = np.asarray(dx, dtype=float)[finite], np.asarray(dy, dtype=float)[finite]
    if not len(dx):
        for axes in (target, rose):
            axes.text(0.5, 0.5, "No residuals", ha="center", va="center", transform=axes.transAxes)
        return
    magnitude = np.hypot(dx, dy)
    limit = 1.15 * max(float(magnitude.max()), 1e-9)
    if stats.get("sigma_x"):
        noise = Ellipse(
            (0, 0),
            2 * np.sqrt(CHI2_2D_95) * stats["sigma_x"],
            2 * np.sqrt(CHI2_2D_95) * stats["sigma_y"],
            color="#9ec5d6",
            alpha=0.4,
            label="95% localization noise",
        )
        target.add_patch(noise)
        limit = max(limit, 1.05 * np.sqrt(CHI2_2D_95) * max(stats["sigma_x"], stats["sigma_y"]))
    rms = float(np.sqrt(np.mean(magnitude**2)))
    target.add_patch(Circle((0, 0), rms, fill=False, ls="--", color="#526575", label=f"RMS {rms:.3g} um"))
    target.axhline(0, color="#999999", lw=0.8)
    target.axvline(0, color="#999999", lw=0.8)
    target.scatter(dx, dy, s=16, color="#3274a1", zorder=3)
    if stats.get("covariance") is not None:
        values, axes = np.linalg.eigh(np.asarray(stats["covariance"]))
        angle = float(np.degrees(np.arctan2(axes[1, 1], axes[0, 1])))
        width, height = 2 * np.sqrt(CHI2_2D_95 * np.clip(values[::-1], 0, None))
        target.add_patch(
            Ellipse(
                (stats["mean_dx"], stats["mean_dy"]),
                width,
                height,
                angle=angle,
                fill=False,
                color="#c44e52",
                lw=1.5,
                label="95% covariance",
            )
        )
        target.annotate(
            "",
            xy=(stats["mean_dx"], stats["mean_dy"]),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "#c44e52", "lw": 2},
        )
    target.set_xlim(-limit, limit)
    target.set_ylim(limit, -limit)
    target.set_aspect("equal")
    target.set_xlabel("dX (um)")
    target.set_ylabel("dY (um, down)")
    target.legend(loc="upper right", fontsize=7)
    target.set_title(f"Residuals: {stats.get('verdict', 'unavailable')}", fontsize=10)
    bins = np.linspace(-np.pi, np.pi, 17)
    counts, _ = np.histogram(np.arctan2(dy, dx), bins=bins, weights=magnitude)
    rose.bar(bins[:-1], counts, width=np.diff(bins), align="edge", color="#3274a1", alpha=0.75, edgecolor="white")
    rose.set_theta_zero_location("E")
    rose.set_theta_direction(-1)
    rose.set_yticklabels([])
    rose.set_title("Direction, weighted by magnitude", fontsize=10)


def plot_direction_figure(result: CandidateAnalysis) -> bytes | None:
    """Render every available direction-bias source of a candidate as a PNG, or ``None`` if none.

    The residual shift tile row also shows the residual direction map with its color wheel.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    arrays = None
    if result.map_path is not None and Path(result.map_path).exists():
        with np.load(result.map_path) as stored:
            arrays = {key: stored[key] for key in stored.files if key.startswith("shift_")}
    sources = [
        key for key in DIRECTION_SOURCES if result.direction.get(key, {}).get("verdict", "unavailable") != "unavailable"
    ]
    if not sources:
        return None
    columns = 3 if "shift_tiles" in sources else 2
    fig = Figure(figsize=(5 * columns, 4.6 * len(sources)), constrained_layout=True)
    FigureCanvasAgg(fig)
    for row, source in enumerate(sources):
        target = fig.add_subplot(len(sources), columns, columns * row + 1)
        rose = fig.add_subplot(len(sources), columns, columns * row + 2, projection="polar")
        dx, dy = direction_vectors(result, source, arrays)
        plot_direction_bias(target, rose, dx, dy, result.direction[source])
        target.set_title(f"{DIRECTION_SOURCES[source]}: {result.direction[source]['verdict']}", fontsize=10)
        if source == "shift_tiles":
            _plot_direction_map(fig.add_subplot(len(sources), columns, columns * row + 3), arrays)
    fig.suptitle(f"Directional bias - {result.name}")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    return buffer.getvalue()


def _plot_direction_map(axes: Any, arrays: dict[str, np.ndarray]) -> None:
    """Draw the residual direction map in physical fixed-frame coordinates with an inset color wheel."""
    rgb, limit = direction_colors(arrays["shift_x_um"], arrays["shift_y_um"], arrays["shift_valid"])
    (ox, oy), (sx, sy) = arrays["shift_origin_xy_um"], arrays["shift_spacing_xy_um"]
    height, width = rgb.shape[:2]
    axes.imshow(rgb, extent=(ox - sx / 2, ox + (width - 0.5) * sx, oy + (height - 0.5) * sy, oy - sy / 2))
    axes.set_title(f"Residual direction map; full brightness at {limit:.3g} um", fontsize=10)
    axes.set_xlabel("X (um)")
    axes.set_ylabel("Y (um)")
    inset = axes.inset_axes((0.78, 0.78, 0.2, 0.2))
    inset.imshow(direction_wheel())
    inset.set_axis_off()


def export_validation_report(
    analysis: ValidationAnalysis, output_dir: str | Path, *, include_paths: bool = True
) -> Path:
    """Export HTML, PDF and measurement data; optionally retain filenames without source directories."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Choose a new or empty report directory to avoid overwriting an earlier report.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if not include_paths:
        analysis = _report_snapshot(analysis, _source_paths(analysis.session.model_dump(mode="json")))
    with TemporaryDirectory(prefix=".i2validate-report-", dir=output_dir.parent) as temporary:
        _write_report(analysis, Path(temporary), include_paths=include_paths)
        if output_dir.exists():
            output_dir.rmdir()  # Fails safely if another writer populated this directory.
        Path(temporary).replace(output_dir)
    return output_dir / "report.html"


def export_validation_study_report(
    analysis: StudyAnalysis, output_dir: str | Path, *, include_paths: bool = True
) -> Path:
    """Export HTML, PDF and separate pair measurements, optionally omitting source directories."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Choose a new or empty report directory to avoid overwriting an earlier report.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    study = analysis.study.model_dump(mode="json")
    sources = _source_paths(study)
    for pair in analysis.pairs:
        if pair.analysis is not None:
            sources += _source_paths(pair.analysis.session.model_dump(mode="json"))
    sources = tuple(sorted(set(sources), key=len, reverse=True))
    if not include_paths:
        study = _redact_study(study, sources)
    with TemporaryDirectory(prefix=".i2validate-report-", dir=output_dir.parent) as temporary:
        root = Path(temporary)
        summaries, landmarks, masks, records, report_pairs = [], [], [], [], []
        sessions = {pair.id: pair.session for pair in analysis.study.pairs}
        for index, pair in enumerate(analysis.pairs, 1):
            session = sessions[pair.pair_id]
            images = {"moving_image": image_name(session.moving), "fixed_image": image_name(session.fixed)}
            if not include_paths:
                images = _redact_paths(images, sources)
                pair = replace(
                    pair,
                    pair_id=_redact_paths(pair.pair_id, sources),
                    name=_redact_paths(pair.name, sources),
                    error=_redact_paths(pair.error, sources),
                    analysis=_report_snapshot(pair.analysis, sources) if pair.analysis is not None else None,
                )
            identity = {"pair_id": pair.pair_id, **images}
            status = "complete" if pair.analysis is not None else "failed" if pair.error else "not_analyzed"
            record = {**identity, "status": status, "error": pair.error, "analysis": None}
            if pair.analysis is None:
                summaries.append({**identity, "candidate": "", "status": status, "error": pair.error})
                report_pairs.append(ReportPair(**images, error=pair.error))
            else:
                directory = root / f"pair-{index}"
                directory.mkdir()
                report_pair = _write_report(pair.analysis, directory, include_paths=include_paths)
                report_pairs.append(replace(report_pair, folder=f"pair-{index}"))
                payload = json.loads((directory / "results.json").read_text())
                for candidate in payload["candidates"]:
                    if candidate["map_path"]:
                        candidate["map_path"] = f"pair-{index}/{candidate['map_path']}"
                record["analysis"] = payload
                rows = comparison_rows(pair.analysis)
                summaries.extend({**identity, **row, "error": ""} for row in rows)
                for candidate in pair.analysis.candidates:
                    landmarks.extend({**identity, "candidate": candidate.name, **row} for row in candidate.landmarks)
                    masks.extend({**identity, "candidate": candidate.name, **row} for row in candidate.masks)
            records.append(record)
        for filename, rows in (("summary.csv", summaries), ("landmarks.csv", landmarks), ("masks.csv", masks)):
            columns = list(dict.fromkeys(key for row in rows for key in row)) or [
                "pair_id",
                "moving_image",
                "fixed_image",
            ]
            _write_csv(root / filename, rows, columns)
        payload = {"schema_version": "2.0", "study": study, "pairs": records}
        (root / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (root / "session.i2validate.json").write_text(json.dumps(study, indent=2) + "\n", encoding="utf-8")
        (root / "report.html").write_text(study_document(report_pairs, include_paths=include_paths), encoding="utf-8")
        write_pdf_report(
            root / "report.pdf",
            "Registration validation study",
            report_pairs,
            include_paths=include_paths,
            study=True,
        )
        if output_dir.exists():
            output_dir.rmdir()
        root.replace(output_dir)
    return output_dir / "report.html"


def _write_report(analysis: ValidationAnalysis, output_dir: Path, *, include_paths: bool) -> ReportPair:
    """Write every file of one image pair and return its content for a study report."""
    summaries = comparison_rows(analysis)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(
        output_dir / "landmarks.csv", [{"candidate": c.name, **row} for c in analysis.candidates for row in c.landmarks]
    )
    _write_csv(output_dir / "masks.csv", [{"candidate": c.name, **row} for c in analysis.candidates for row in c.masks])
    payload = {
        "schema_version": "1.0",
        "created": analysis.created,
        "versions": analysis.versions,
        "session": analysis.session.model_dump(mode="json"),
        "grid": analysis.grid.model_dump(),
        "candidates": [],
    }
    error_limit = max(
        [
            row["error_um"]
            for c in analysis.candidates
            for row in c.landmarks
            if row["error_um"] is not None and row.get("source") != "automatic"
        ]
        or [1]
    )
    area_limit = 0.1
    for candidate in analysis.candidates:
        if candidate.map_path is not None:
            with np.load(candidate.map_path) as arrays:
                values = np.abs(arrays["log2_area_ratio"])
                values = values[np.isfinite(values)]
                if values.size:
                    area_limit = max(area_limit, float(values.max()))
    for index, candidate in enumerate(analysis.candidates, 1):
        record = asdict(candidate)
        record["map_path"] = f"candidate-{index}.npz" if candidate.map_path else None
        payload["candidates"].append(record)
        if candidate.map_path:
            shutil.copyfile(candidate.map_path, output_dir / record["map_path"])
        png = plot_validation_candidate(analysis, candidate, error_limit=max(error_limit, 1e-9), area_limit=area_limit)
        (output_dir / f"candidate-{index}.png").write_bytes(png)
        direction_png = plot_direction_figure(candidate)
        if direction_png is not None:
            (output_dir / f"candidate-{index}-direction.png").write_bytes(direction_png)
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output_dir / "session.i2validate.json").write_text(
        analysis.session.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    pair = ReportPair(
        image_name(analysis.session.moving),
        image_name(analysis.session.fixed),
        analysis,
        maps=[load_report_maps(analysis, candidate) for candidate in analysis.candidates],
    )
    (output_dir / "report.html").write_text(pair_document(pair, include_paths=include_paths), encoding="utf-8")
    write_pdf_report(output_dir / "report.pdf", "Registration validation", [pair], include_paths=include_paths)
    return pair

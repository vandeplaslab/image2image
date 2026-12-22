"""Low-resolution preview of a moving image warped into the fixed image grid."""

from __future__ import annotations

import typing as ty
from collections.abc import Sequence

import cv2
import numpy as np
from scipy.interpolate import RegularGridInterpolator

if ty.TYPE_CHECKING:
    from image2image_reg.workflows.fiducial import FiducialTransform

_REMAP_DTYPES = (np.uint8, np.uint16, np.int16, np.float32, np.float64)


def _select_level(data: ty.Any, max_side: int) -> tuple[ty.Any, np.ndarray]:
    """Return the smallest pyramid level that keeps detail for the preview and its YX downsampling factor."""
    # napari multiscale data is a Sequence but not a list; numpy and dask arrays are not Sequences
    levels = list(data) if isinstance(data, Sequence) else [data]
    full = np.asarray(levels[0].shape[:2], dtype=np.float64)
    level = next((level for level in reversed(levels) if max(level.shape[:2]) >= 2 * max_side), levels[0])
    # Images without a pyramid are subsampled so the preview never reads the full-resolution plane.
    stride = max(1, int(max(level.shape[:2]) // (4 * max_side)))
    if stride > 1:
        level = level[::stride, ::stride]
    return level, full / np.asarray(level.shape[:2])


class PreviewSource(ty.NamedTuple):
    """Moving image level read into memory once, so later previews only re-warp it."""

    array: np.ndarray
    factor: np.ndarray
    max_side: int


def load_preview_source(data: ty.Any, max_side: int = 1024) -> PreviewSource:
    """Read the pyramid level used by ``warp_preview`` into memory.

    This is the slow part of a preview for images on disk, so callers that preview the same image many times should
    load it once and pass the result to ``warp_preview``.
    """
    level, factor = _select_level(data, max_side)
    array = np.asarray(level.compute() if hasattr(level, "compute") else level)
    if array.dtype.type not in _REMAP_DTYPES:
        array = array.astype(np.float32)
    return PreviewSource(array, factor, max_side)


def warp_preview(
    transform: FiducialTransform, data: ty.Any, max_side: int = 1024, grid_step: int = 16
) -> tuple[np.ndarray, float]:
    """Warp a moving image into the fixed grid at reduced resolution.

    Parameters
    ----------
    transform
        Fixed-to-moving transform, as returned by ``fit_landmarks``.
    data
        Moving image (YX or YXC), a sequence of pyramid levels with the full resolution first (for example
        napari multiscale data), or a ``PreviewSource`` from ``load_preview_source``.
    max_side
        Longest side of the preview in pixels.
    grid_step
        The transform is evaluated every ``grid_step`` preview pixels and interpolated in between, which keeps
        B-spline previews fast.

    Returns
    -------
    image, scale
        Preview image and the number of fixed pixels per preview pixel, to be used as layer scale.
    """
    width, height = transform.reference.size
    scale = max(1.0, max(width, height) / max_side)
    out_h, out_w = int(np.ceil(height / scale)), int(np.ceil(width / scale))
    ys = np.unique(np.append(np.arange(0, out_h, grid_step), out_h - 1))
    xs = np.unique(np.append(np.arange(0, out_w, grid_step), out_w - 1))
    grid_x, grid_y = np.meshgrid(xs * scale, ys * scale)
    mapped = transform.map_reference_points(np.column_stack((grid_x.ravel(), grid_y.ravel())))
    mapped = mapped.reshape(len(ys), len(xs), 2)

    source = data if isinstance(data, PreviewSource) else load_preview_source(data, max_side)
    factor = source.factor
    yy, xx = np.mgrid[:out_h, :out_w]
    pixels = np.column_stack((yy.ravel(), xx.ravel()))
    # Convert full-resolution moving pixel centers to pixel centers of the selected level.
    map_x = (RegularGridInterpolator((ys, xs), mapped[..., 0])(pixels) + 0.5) / factor[1] - 0.5
    map_y = (RegularGridInterpolator((ys, xs), mapped[..., 1])(pixels) + 0.5) / factor[0] - 0.5

    image = cv2.remap(
        source.array,
        map_x.reshape(out_h, out_w).astype(np.float32),
        map_y.reshape(out_h, out_w).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return image, scale

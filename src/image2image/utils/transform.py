"""Transform utilities."""

from __future__ import annotations

import typing as ty

import numpy as np

if ty.TYPE_CHECKING:
    from skimage.transform import ProjectiveTransform


def compute_transform(src: np.ndarray, dst: np.ndarray, transform_type: str = "affine") -> ProjectiveTransform:
    """Compute transform."""
    from skimage.transform import estimate_transform

    if len(dst) != len(src):
        raise ValueError(f"The number of fixed and moving points is not equal. (moving={len(dst)}; fixed={len(src)})")
    return estimate_transform(transform_type, src, dst)


def leave_one_out_errors(src: np.ndarray, dst: np.ndarray, transform_type: str = "affine") -> np.ndarray:
    """Return the error of each point when the transform is fitted without it.

    A misplaced point pulls a least-squares fit towards itself, so its ordinary residual is smaller than its real error;
    leaving it out of the fit makes it stand out.
    """
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    errors = np.full(len(src), np.nan)
    for index in range(len(src)):
        keep = np.arange(len(src)) != index
        transform = compute_transform(src[keep], dst[keep], transform_type)
        errors[index] = np.linalg.norm(dst[index] - transform(src[index : index + 1])[0])
    return errors


def find_outliers(errors: np.ndarray, min_points: int = 8) -> np.ndarray:
    """Return a mask of errors far above the rest (above median + 4 scaled MAD and above 3x the median).

    Nothing is flagged when there are fewer than `min_points` errors, since the estimate is unreliable then.
    """
    errors = np.asarray(errors, dtype=float)
    if errors.size < min_points or not np.isfinite(errors).all():
        return np.zeros(errors.shape, dtype=bool)
    median = np.median(errors)
    mad = 1.4826 * np.median(np.abs(errors - median))
    return errors > max(median + 4 * mad, 3 * median)  # type: ignore[no-any-return]


def transform_image(moving_image: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Transform an image."""
    from skimage.transform import warp

    return warp(moving_image, transform, clip=False)  # type: ignore[no-any-return]


def combined_transform(
    image_size: tuple[int, int],
    image_spacing: tuple[float, float],
    rotation_angle: float = 0,
    translation: tuple[float, float] = (0, 0),
    flip_lr: bool = False,
    flip_ud: bool = False,
) -> np.ndarray:
    """Combined transform.

    Transformations are performed in the following order:
    - translation along x/y-axis
    - rotation around the center point
    - horizontal flip
    """
    image_size = np.asarray(image_size)  # type: ignore[assignment]
    image_spacing = np.asarray(image_spacing)  # type: ignore[assignment]
    translation = np.asarray(translation)  # type: ignore[assignment]
    tran = centered_translation_transform(translation)
    rot = centered_rotation_transform(image_size, image_spacing, rotation_angle)
    flip = np.eye(3)
    if flip_lr:
        flip = centered_horizontal_flip(image_size, image_spacing)
    elif flip_ud:
        flip = centered_vertical_flip(image_size, image_spacing)
    return tran @ rot @ flip  # type: ignore[no-any-return]


def scale_transform(image_spacing: tuple[float, float]) -> np.ndarray:
    """Scale transform."""
    image_spacing = np.asarray(image_spacing)  # type: ignore[assignment]
    transform = np.eye(3)
    transform[0, 0] = image_spacing[0]
    transform[1, 1] = image_spacing[1]
    return transform


def centered_translation_transform(
    translation: tuple[float, float],
) -> np.ndarray:
    """Centered translation transform."""
    transform = np.eye(3)
    transform[:2, 2] = np.asarray(translation)
    return transform


def centered_rotation_transform(
    image_size: tuple[int, int],
    image_spacing: tuple[float, float],
    rotation_angle: float,
) -> np.ndarray:
    """Rotate about the centre of pixel centres, at (size - 1) * spacing / 2."""
    angle = np.deg2rad(rotation_angle)

    sina = np.sin(angle)
    cosa = np.cos(angle)

    # build rot mat
    rot_mat = np.eye(3)
    rot_mat[0, 0] = cosa
    rot_mat[1, 1] = cosa
    rot_mat[1, 0] = sina
    rot_mat[0, 1] = -sina

    # recenter transform
    center_point = (np.asarray(image_size) - 1) * image_spacing / 2
    center_point = np.append(center_point, 0)
    translation = center_point - np.dot(rot_mat, center_point)
    rot_mat[:2, 2] = translation[:2]

    return rot_mat


def centered_flip(
    image_size: tuple[int, int],
    image_spacing: tuple[float, float],
    direction: str,
) -> np.ndarray:
    """Flip about the centre of pixel centres, at (size - 1) * spacing / 2."""
    angle = np.deg2rad(0)

    sina = np.sin(angle)
    cosa = np.cos(angle)

    # build rot mat
    rot_mat = np.eye(3)

    rot_mat[0, 0] = cosa
    rot_mat[1, 1] = cosa
    rot_mat[1, 0] = sina
    rot_mat[0, 1] = -sina

    if direction.lower() == "vertical":
        rot_mat[0, 0] = -1
    else:
        rot_mat[1, 1] = -1

    # recenter transform
    center_point = (np.asarray(image_size) - 1) * image_spacing / 2
    center_point = np.append(center_point, 0)
    translation = center_point - np.dot(rot_mat, center_point)
    rot_mat[:2, 2] = translation[:2]
    return rot_mat


def centered_vertical_flip(
    image_size: tuple[int, int],
    image_spacing: tuple[float, float],
) -> np.ndarray:
    """Centered vertical flip transform."""
    return centered_flip(image_size, image_spacing, "vertical")


def centered_horizontal_flip(
    image_size: tuple[int, int],
    image_spacing: tuple[float, float],
) -> np.ndarray:
    """Centered horizontal flip transform."""
    return centered_flip(image_size, image_spacing, "horizontal")

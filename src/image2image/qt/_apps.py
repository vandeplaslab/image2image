"""Single list of apps shared by the launcher and the Apps menu."""

from __future__ import annotations

import typing as ty
from dataclasses import dataclass

import image2image.constants as constants
from image2image.config import STATE

GROUPS: tuple[str, ...] = ("Viewers", "Registration", "Utilities")


@dataclass(frozen=True)
class AppSpec:
    """Description of one app that can be launched."""

    key: str
    title: str
    description: str
    icon: str
    group: str
    opener: str
    experimental: bool = False

    @property
    def warning(self) -> str:
        """Warning shown next to the app, empty when there is nothing to warn about."""
        if self.key == "valis":
            return constants.VALIS_WARNING
        if self.key == "convert":
            return constants.CONVERT_WARNING
        return constants.EXPERIMENTAL_WARNING if self.experimental else ""

    @property
    def available(self) -> bool:
        """Whether the app can run on this machine."""
        if self.key == "valis":
            return STATE.allow_valis
        if self.key == "convert":
            return STATE.allow_convert
        return True

    def get_opener(self) -> ty.Callable[..., None]:
        """Return the `Window.on_open_*` function that starts this app."""
        from image2image.qt._dialog_base import Window

        return getattr(Window, self.opener)


APPS: tuple[AppSpec, ...] = (
    AppSpec("viewer", "Viewer", "Overlay and inspect images from any modality.", "viewer", "Viewers", "on_open_viewer"),
    AppSpec(
        "annotate",
        "Annotation Editor",
        "Create tissue classes, edit labels and review AI predictions.",
        "annotate",
        "Viewers",
        "on_open_annotate",
        experimental=True,
    ),
    AppSpec(
        "register",
        "Fiducials",
        "Co-register modalities using fiducial markers.",
        "register",
        "Registration",
        "on_open_register",
    ),
    AppSpec(
        "warp",
        "Landmark Warp",
        "Detect landmarks and warp with spline models.",
        "warp",
        "Registration",
        "on_open_warp",
        experimental=True,
    ),
    AppSpec(
        "elastix",
        "Elastix",
        "Register whole slide images with Elastix.",
        "elastix",
        "Registration",
        "on_open_elastix",
    ),
    AppSpec("valis", "Valis", "Register whole slide images with Valis.", "valis", "Registration", "on_open_valis"),
    AppSpec(
        "runner",
        "Runner",
        "Queue and run Elastix and Valis projects.",
        "queue",
        "Registration",
        "on_open_runner",
    ),
    AppSpec(
        "serial",
        "Serial Sections",
        "Register serial sections into 3D OME-Zarr volumes.",
        "serial",
        "Registration",
        "on_open_serial",
        experimental=True,
    ),
    AppSpec(
        "validate",
        "Validate",
        "Compare registrations with landmarks, masks and deformation maps.",
        "measure",
        "Registration",
        "on_open_validate",
        experimental=True,
    ),
    AppSpec("crop", "Crop", "Crop images to reduce their size.", "crop", "Utilities", "on_open_crop"),
    AppSpec(
        "convert",
        "Convert",
        "Convert CZI and other formats to OME-TIFF.",
        "convert",
        "Utilities",
        "on_open_convert",
    ),
    AppSpec("merge", "Merge", "Merge several OME-TIFF images into one file.", "merge", "Utilities", "on_open_merge"),
    AppSpec(
        "volume",
        "Volume Builder",
        "Arrange aligned slides and write OME-Zarr volumes.",
        "builder",
        "Utilities",
        "on_open_volume",
        experimental=True,
    ),
    AppSpec(
        "illumination",
        "Illumination Correction",
        "Preview dark-frame, flat-field and background correction.",
        "illumination",
        "Utilities",
        "on_open_illumination",
        experimental=True,
    ),
    AppSpec(
        "stains",
        "Stain Separation",
        "Separate brightfield stains and normalize batches.",
        "stain",
        "Utilities",
        "on_open_stains",
        experimental=True,
    ),
    AppSpec(
        "fusion",
        "Fusion",
        "Export data for Image Fusion in MATLAB format.",
        "fusion",
        "Utilities",
        "on_open_fusion",
    ),
)


def apps_in_group(group: str) -> list[AppSpec]:
    """Return the apps in one group, in display order."""
    return [app for app in APPS if app.group == group]


def get_app(key: str) -> AppSpec | None:
    """Return the app with the given key, if there is one."""
    return next((app for app in APPS if app.key == key), None)

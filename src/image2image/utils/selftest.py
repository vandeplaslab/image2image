"""Self-test of a packaged image2image build.

The build script records which modules import in the packaging environment (`record_modules`), bundles that list,
and then runs `image2image self-test` inside the packaged app. A module that imported in the environment but not
in the app was missed by PyInstaller, so the build must not be distributed.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import pkgutil
import sys
import tempfile
import typing as ty
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

# Written by the package build script and bundled with the image2image package data.
EXPECTED_MODULES = Path(__file__).parent.parent / "_build_modules.json"

# Libraries developed alongside image2image, whose modules are all expected in the packaged app.
OWN_PACKAGES: tuple[str, ...] = (
    "image2image",
    "image2image_io",
    "image2image_reg",
    "ims_utils",
    "imzy",
    "koyo",
    "qtextra",
    "qtextraplot",
    "yoki5",
)

# Vendor readers ship shared libraries for some platforms only. Packaging them elsewhere makes PyInstaller try
# to bundle a library built for another operating system, so they are left out of the app and of this test.
UNSUPPORTED_READERS: tuple[str, ...] = {
    "darwin": ("imzy._readers.waters", "imzy._readers.bruker"),
    "linux": ("imzy._readers.waters",),
}.get(sys.platform, ())


def is_packaged(name: str) -> bool:
    """Return whether a module of our own libraries belongs in the packaged app on this platform."""
    return not any(name == reader or name.startswith(f"{reader}.") for reader in UNSUPPORTED_READERS)


class SelfTestError(Exception):
    """A self-test check failed."""


def _iter_module_names(packages: Sequence[str]) -> Iterator[str]:
    """Yield the name of every module in the packages, without importing leaf modules."""
    for name in packages:
        yield name
        spec = importlib.util.find_spec(name)
        paths = spec.submodule_search_locations if spec is not None else None
        if not paths:
            continue
        for info in pkgutil.walk_packages(paths, prefix=f"{name}.", onerror=lambda _name: None):
            # entry points run code on import
            if not info.name.endswith("__main__") and is_packaged(info.name):
                yield info.name


def find_import_failures(names: Sequence[str]) -> dict[str, str]:
    """Import each module and return the error message of every one that failed.

    Parameters
    ----------
    names
        Fully qualified module names.
    """
    failures: dict[str, str] = {}
    for name in names:
        try:
            importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - any failure to import is a finding
            if isinstance(exc, KeyboardInterrupt):
                raise
            failures[name] = f"{type(exc).__name__}: {exc}"
    return failures


def record_modules(path: str | Path, packages: Sequence[str] = OWN_PACKAGES) -> list[str]:
    """Write the modules that import in the current environment to a JSON file and return them.

    Parameters
    ----------
    path
        Output JSON file.
    packages
        Top-level packages to walk.
    """
    path = Path(path).resolve()  # importing can change the working directory
    names = sorted(set(_iter_module_names(packages)))
    failures = find_import_failures(names)
    importable = [name for name in names if name not in failures]
    path.write_text(json.dumps(importable, indent=1))
    return importable


def check_imports(path: str | Path = EXPECTED_MODULES) -> str:
    """Check that every module recorded at build time imports."""
    path = Path(path)
    if not path.exists():
        raise SelfTestError(f"No recorded module list at {path}. Run 'image2image self-test --record' first.")
    names: list[str] = json.loads(path.read_text())
    failures = find_import_failures(names)
    if failures:
        details = "\n".join(f"  {name}: {error}" for name, error in failures.items())
        raise SelfTestError(f"{len(failures)} of {len(names)} modules failed to import:\n{details}")
    return f"{len(names)} modules imported"


def check_registration() -> str:
    """Run one small elastix registration and check that it recovers a known shift."""
    from types import SimpleNamespace

    import itk
    import numpy as np
    import SimpleITK as sitk
    from image2image_reg.elastix.registration_utils import register_2d_images

    size = 96
    y, x = np.mgrid[:size, :size]
    target = 180 * np.exp(-(((x - 45) ** 2) / (2 * 12**2) + ((y - 52) ** 2) / (2 * 10**2)))
    target += 80 * np.exp(-(((x - 65) ** 2) / (2 * 5**2) + ((y - 28) ** 2) / (2 * 6**2)))
    target = (target / target.max() * 255).astype(np.uint8)
    source = np.zeros_like(target)
    source[: size - 5, 8:size] = target[5:size, : size - 8]

    def _wrap(name: str, array: np.ndarray) -> ty.Any:
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((1.0, 1.0))
        return SimpleNamespace(name=name, image=image, mask=None, release_image_data=lambda: None)

    parameters = {
        key: list(value) for key, value in itk.ParameterObject.New().GetDefaultParameterMap("translation").items()
    }
    parameters.update(
        {
            "ImageSampler": ["Full"],
            "MaximumNumberOfIterations": ["80"],
            "NewSamplesEveryIteration": ["false"],
            "NumberOfResolutions": ["2"],
            "WriteTransformParametersEachResolution": ["false"],
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        transforms = register_2d_images(
            _wrap("source", source), _wrap("target", target), [parameters], tmp, max_registration_pixels=0
        )
    shift = np.asarray(transforms[-1]["TransformParameters"], dtype=float)
    if not np.allclose(shift, [8, -5], atol=0.75):
        raise SelfTestError(f"Registration returned shift {shift.tolist()}, expected about [8, -5].")
    return f"registration recovered shift {np.round(shift, 2).tolist()}"


CHECKS: dict[str, Callable[[], str]] = {
    "imports": check_imports,
    "registration": check_registration,
}


def run_self_test(echo: Callable[[str], object] = print) -> bool:
    """Run every check, report each result through `echo`, and return whether all passed."""
    passed = True
    for name, check in CHECKS.items():
        try:
            echo(f"PASS {name}: {check()}")
        except Exception as exc:  # noqa: BLE001 - every failed check is reported
            passed = False
            echo(f"FAIL {name}: {exc if isinstance(exc, SelfTestError) else repr(exc)}")
    return passed

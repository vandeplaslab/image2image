"""Build the packaged image2image application with PyInstaller.

One script for macOS and Windows: sync the packaging environment, record the modules the self-test expects, run
PyInstaller and run the self-test inside the packaged app. The DMG, zip and installer stay in the platform
directories.

    python package/build.py              # sync and build
    python package/build.py --sync-only  # sync the packaging environment and stop
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
sys.path.insert(0, str(PACKAGE_DIR))

from sync import sync_environment  # noqa: E402

IS_WINDOWS = sys.platform.startswith("win")
PLATFORM_DIR = PACKAGE_DIR / ("windows-pyinstaller" if IS_WINDOWS else "macos-pyinstaller")
VENV_DIR = PLATFORM_DIR / "venv_package"
PYTHON = VENV_DIR / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
DIST_DIR = PLATFORM_DIR / "dist"
APP_EXECUTABLE = DIST_DIR / (
    "image2image/image2image.exe" if IS_WINDOWS else "image2image.app/Contents/MacOS/image2image_"
)
# every command runs with the Qt binding the app is packaged with
BUILD_ENV = {"QT_API": "pyqt6"}


class BuildError(Exception):
    """The build cannot continue."""


def _run(command: Sequence[str | Path], *, env: dict[str, str] | None = None, cwd: Path = REPO_DIR) -> None:
    """Print and run one build command, raising `BuildError` when it fails."""
    command = [str(part) for part in command]
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, env={**os.environ, **BUILD_ENV, **(env or {})}, check=False)  # noqa: S603
    if result.returncode != 0:
        raise BuildError(f"Command failed with exit code {result.returncode}: {command[0]} {command[1]}")


def require_supported_platform() -> None:
    """Refuse platforms the packaged app is not built for: macOS arm64 and Windows x64."""
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine != "arm64":
        raise BuildError("The macOS package must be built with native arm64 Python. Run: arch -arm64 /bin/zsh")
    if IS_WINDOWS and machine not in {"amd64", "x86_64"}:
        raise BuildError("The Windows package must be built with x64 Python.")
    if not (IS_WINDOWS or sys.platform == "darwin"):
        raise BuildError("Local builds support macOS and Windows; CI builds Linux with package/image2image.spec.")


def installed_package_dir() -> Path:
    """Return the directory of the image2image package installed in the packaging environment."""
    command = [str(PYTHON), "-c", "import image2image, os; print(os.path.dirname(image2image.__file__))"]
    result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=PACKAGE_DIR)  # noqa: S603
    return Path(result.stdout.strip())


def record_expected_modules(package_dir: Path) -> None:
    """Record the modules that import in the environment, for the self-test to check inside the packaged app."""
    _run([PYTHON, "-m", "image2image", "self-test", "--record", package_dir / "_build_modules.json"])


def run_pyinstaller(*, clean: bool, debug: bool) -> None:
    """Run PyInstaller on the shared spec, writing into the platform directory."""
    command = [PYTHON, "-m", "PyInstaller", "--noconfirm", "--distpath", DIST_DIR]
    command += ["--workpath", PLATFORM_DIR / "build", PACKAGE_DIR / "image2image.spec"]
    if clean:
        command.append("--clean")
    _run(command, env={"PYINSTALLER_DEBUG": "all" if debug else "0"})


def run_self_test() -> None:
    """Run the self-test inside the packaged app. A build that fails it must not be distributed."""
    if not APP_EXECUTABLE.exists():
        raise BuildError(f"PyInstaller did not create {APP_EXECUTABLE}")
    _run([APP_EXECUTABLE, "self-test"])


def create_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upgrade", action="store_true", help="Re-resolve requirements.txt with newer packages.")
    parser.add_argument("--no-sync", action="store_true", help="Do not touch the packaging environment.")
    parser.add_argument("--sync-only", action="store_true", help="Sync the packaging environment and stop.")
    parser.add_argument("--clean", action="store_true", help="Discard the PyInstaller cache before building.")
    parser.add_argument("--debug", action="store_true", help="Enable PyInstaller bootloader debug output.")
    return parser


def build(args: argparse.Namespace) -> None:
    """Run the build steps selected on the command line."""
    require_supported_platform()
    if not PYTHON.exists():
        raise BuildError(f"Packaging environment not found. Create it with: uv venv --python 3.12 '{VENV_DIR}'")
    if not args.no_sync:
        rebuilt = sync_environment(PYTHON, upgrade=args.upgrade)
        print(f"Rebuilt from checkouts: {', '.join(rebuilt) or 'nothing'}")
    if args.sync_only:
        return

    record_expected_modules(installed_package_dir())
    run_pyinstaller(clean=args.clean, debug=args.debug)
    run_self_test()
    print(f"Built {APP_EXECUTABLE}")


def main(argv: Sequence[str] | None = None) -> int:
    """Build image2image as requested on the command line and return the process exit code."""
    try:
        build(create_parser().parse_args(argv))
    except (BuildError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Sync the packaging environment with `requirements.txt` and track the sibling checkouts that go into it.

`requirements.in` lists what the packaged app needs, `requirements.txt` is the lock compiled from it. A sync makes
the environment match the lock exactly and rebuilds only the sibling libraries whose git commit moved since the
previous sync, or that have uncommitted changes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REQUIREMENTS = PACKAGE_DIR / "requirements.in"
LOCK = PACKAGE_DIR / "requirements.txt"
STATE_FILENAME = "image2image-sync.json"

# imzy only builds its Rust extension when asked to, and the packaged app requires it.
RUST_BUILD_ENV = {"IMZY_BUILD_RUST": "1", "IMZY_REQUIRE_RUST": "1"}
NATIVE_CHECK = "import imzy._imzml_rust, pytsf"

_LOCAL_REQUIREMENT = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)(\[[^\]]*\])?\s*@\s*(?P<path>\.\.[^\s;]*)")


@dataclass(frozen=True)
class Sibling:
    """A library installed from a local checkout."""

    name: str
    path: Path


def read_siblings(requirements: Path = REQUIREMENTS) -> list[Sibling]:
    """Return the local checkouts listed in a requirements file, image2image itself included."""
    siblings: dict[str, Sibling] = {}
    for line in requirements.read_text().splitlines():
        match = _LOCAL_REQUIREMENT.match(line)
        if match:
            name = match["name"]
            siblings[name] = Sibling(name, (requirements.parent / match["path"]).resolve())
    return list(siblings.values())


def _git(path: Path, *args: str) -> str | None:
    """Return the output of a git command run in a checkout, or None when it fails."""
    try:
        result = subprocess.run(("git", "-C", str(path), *args), capture_output=True, text=True, check=True)  # noqa: S603
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_commit(path: Path) -> str | None:
    """Return the commit a checkout is on, or None when it is not a git repository."""
    return _git(path, "rev-parse", "HEAD")


def is_dirty(path: Path) -> bool:
    """Return whether a checkout has uncommitted or untracked changes. Not a git repository counts as dirty."""
    status = _git(path, "status", "--porcelain")
    return status is None or bool(status)


def changed_siblings(siblings: Sequence[Sibling], installed: dict[str, str]) -> list[str]:
    """Return the names of the checkouts that differ from what the previous sync installed.

    Parameters
    ----------
    siblings
        Checkouts to compare.
    installed
        Commit of each checkout at the previous sync, by name.
    """
    changed = []
    for sibling in siblings:
        commit = git_commit(sibling.path)
        if commit is None or commit != installed.get(sibling.name) or is_dirty(sibling.path):
            changed.append(sibling.name)
    return changed


def remove_stale_build_output(path: Path) -> bool:
    """Delete the `build` directory of a checkout when git ignores it, and return whether it was deleted.

    setuptools assembles wheels in `build/lib` and never removes files from it, so a module or shared library
    deleted from the source keeps being packaged until the directory is gone.
    """
    build_dir = path / "build"
    # pure Python packages use `lib`, packages with extensions `lib.<platform>`
    if not any(build_dir.glob("lib*")) or _git(path, "check-ignore", "-q", "build") is None:
        return False
    shutil.rmtree(build_dir)
    return True


def _state_path(python: Path) -> Path:
    """Return where the sync state of an environment is stored, given its interpreter."""
    return python.parent.parent / STATE_FILENAME


def read_state(python: Path) -> dict[str, str]:
    """Return the commit of each sibling at the previous sync of an environment."""
    path = _state_path(python)
    return json.loads(path.read_text()) if path.exists() else {}


def _run(command: Sequence[str], *, dry_run: bool, env: dict[str, str] | None = None) -> None:
    """Print and run one command from the package directory."""
    print("$ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PACKAGE_DIR, check=True, env={**os.environ, **env} if env else None)  # noqa: S603


def compile_lock(python: Path, *, upgrade: bool = False, dry_run: bool = False) -> None:
    """Resolve `requirements.in` into `requirements.txt`.

    Parameters
    ----------
    python
        Interpreter of the packaging environment.
    upgrade
        Take the newest allowed version of every registry package, not the currently locked one.
    dry_run
        Print the command without running it.
    """
    # Libraries refer to each other by name or git URL; overriding with the local requirement lines points all of
    # them at the checkouts. The lines are used whole, because an override also replaces the requested extras.
    lines = REQUIREMENTS.read_text().splitlines()
    overrides = "".join(f"{line}\n" for line in lines if _LOCAL_REQUIREMENT.match(line))
    with tempfile.TemporaryDirectory() as tmp:
        overrides_path = Path(tmp) / "overrides.txt"
        overrides_path.write_text(overrides)
        command = ["uv", "pip", "compile", "--no-sources", "--universal", "--quiet", "--python", str(python)]
        command += ["--overrides", str(overrides_path), REQUIREMENTS.name, "-o", LOCK.name]
        if upgrade:
            command.append("--upgrade")
        _run(command, dry_run=dry_run)


def sync_environment(python: Path, *, upgrade: bool = False, dry_run: bool = False) -> list[str]:
    """Make the packaging environment match the lock and return the names of the rebuilt siblings.

    Parameters
    ----------
    python
        Interpreter of the packaging environment.
    upgrade
        Re-resolve the lock first, taking newer registry packages.
    dry_run
        Print the commands without changing the environment.
    """
    siblings = read_siblings()
    changed = changed_siblings(siblings, read_state(python))
    # a sibling that moved may have changed its dependencies, so the lock is resolved again (pins are kept)
    if upgrade or changed or not LOCK.exists() or LOCK.stat().st_mtime < REQUIREMENTS.stat().st_mtime:
        compile_lock(python, upgrade=upgrade, dry_run=dry_run)

    command = ["uv", "pip", "sync", "--python", str(python), LOCK.name]
    paths = {sibling.name: sibling.path for sibling in siblings}
    for name in changed:
        command += ["--reinstall-package", name]
        if not dry_run and remove_stale_build_output(paths[name]):
            print(f"Removed stale build output of {name}")
    _run(command, dry_run=dry_run, env=RUST_BUILD_ENV)

    # the Rust extension is optional at build time, so a successful install does not prove it exists
    _run((str(python), "-c", NATIVE_CHECK), dry_run=dry_run)
    if not dry_run:
        state = {sibling.name: commit for sibling in siblings if (commit := git_commit(sibling.path))}
        _state_path(python).write_text(json.dumps(state, indent=1))
    return changed

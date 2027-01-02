"""Autosave files that let an app restore its work after a crash.

Every running app owns one autosave file and holds a lock next to it. A file whose lock can be taken belongs to a
session that ended without cleaning up (a crash), so it can be offered for recovery.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from loguru import logger
from qtpy.QtCore import QLockFile

from image2image.utils._appdirs import USER_CONFIG_DIR

SUFFIX = ".i2r.json"


def get_recovery_dir() -> Path:
    """Return the folder that holds autosave files."""
    return Path(USER_CONFIG_DIR) / "recovery"


def _lock_path(path: Path) -> Path:
    return path.with_name(path.name.removesuffix(SUFFIX) + ".lock")


class RecoverySession:
    """Autosave file and lock owned by one running app."""

    def __init__(self, tool: str) -> None:
        directory = get_recovery_dir()
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{tool}-{uuid.uuid4().hex}{SUFFIX}"
        self._lock = QLockFile(str(_lock_path(self.path)))
        if not self._lock.tryLock(0):
            logger.warning(f"Could not lock autosave file '{self.path}'.")

    def discard(self) -> None:
        """Remove the autosave file and release the lock, e.g. when the app closes normally."""
        self.path.unlink(missing_ok=True)
        self._lock.unlock()


def find_orphaned(tool: str) -> list[Path]:
    """Return autosave files left behind by sessions of `tool` that crashed, newest first."""
    orphans = []
    for path in get_recovery_dir().glob(f"{tool}-*{SUFFIX}"):
        lock = QLockFile(str(_lock_path(path)))
        lock.setStaleLockTime(0)  # only a lock whose process is gone counts as stale, however old it is
        if lock.tryLock(0):  # nobody holds it, or its owner is no longer running
            lock.unlock()
            orphans.append(path)
    return sorted(orphans, key=lambda path: path.stat().st_mtime, reverse=True)

"""Recently opened projects and files, shared by every image2image app.

Each app runs in its own process, so the list lives in its own JSON file that is re-read before every change instead of
being kept in a long-lived config object that another process could overwrite.
"""

from __future__ import annotations

import json
import os
import time
import typing as ty
from dataclasses import asdict, dataclass
from pathlib import Path

from koyo.typing import PathLike
from loguru import logger

from image2image.utils._appdirs import USER_CONFIG_DIR

RECENT_FILENAME = "recent.json"
MAX_RECENT = 30

RecentKind = ty.Literal["project", "file"]

# tools whose CLI accepts `--project_dir`
PROJECT_TOOLS = ("register", "elastix", "valis")
# tools that can reopen images given with `--file`
FILE_TOOLS = ("viewer", "crop", "convert", "merge", "fusion")


@dataclass(frozen=True)
class RecentItem:
    """One recently opened project or file."""

    path: str
    tool: str
    kind: RecentKind
    timestamp: float

    @property
    def name(self) -> str:
        """Return the file or folder name."""
        return Path(self.path).name

    @property
    def exists(self) -> bool:
        """Return True when the path still exists on disk."""
        return Path(self.path).exists()


def get_recent_path() -> Path:
    """Return the location of the shared recent-items file."""
    return Path(USER_CONFIG_DIR) / RECENT_FILENAME


def load_recent(filename: PathLike | None = None) -> list[RecentItem]:
    """Load recent items, newest first; a missing or unreadable file gives an empty list."""
    filename = Path(filename) if filename else get_recent_path()
    if not filename.exists():
        return []
    try:
        data = json.loads(filename.read_text())
        return [RecentItem(**item) for item in data]
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(f"Could not read recent items from '{filename}': {exc}")
        return []


def _write_recent(items: list[RecentItem], filename: Path) -> None:
    """Write items atomically so a reader in another app never sees a partial file."""
    filename.parent.mkdir(parents=True, exist_ok=True)
    tmp = filename.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps([asdict(item) for item in items], indent=1))
    tmp.replace(filename)


def add_recent(
    path: PathLike, tool: str, kind: RecentKind, filename: PathLike | None = None, max_items: int = MAX_RECENT
) -> None:
    """Move `path` (opened in `tool`) to the top of the recent list."""
    filename = Path(filename) if filename else get_recent_path()
    path = str(Path(path).resolve())
    items = [item for item in load_recent(filename) if not (item.path == path and item.tool == tool)]
    items.insert(0, RecentItem(path=path, tool=tool, kind=kind, timestamp=time.time()))
    try:
        _write_recent(items[:max_items], filename)
    except OSError as exc:
        logger.warning(f"Could not save recent items to '{filename}': {exc}")


def remove_recent(path: PathLike, tool: str | None = None, filename: PathLike | None = None) -> None:
    """Remove `path` from the recent list (for every tool when `tool` is None)."""
    filename = Path(filename) if filename else get_recent_path()
    path = str(Path(path).resolve())
    items = [item for item in load_recent(filename) if not (item.path == path and tool in (None, item.tool))]
    try:
        _write_recent(items, filename)
    except OSError as exc:
        logger.warning(f"Could not save recent items to '{filename}': {exc}")


def clear_recent(tool: str | None = None, filename: PathLike | None = None) -> None:
    """Remove the recent items of `tool`, or every recent item when `tool` is None."""
    filename = Path(filename) if filename else get_recent_path()
    items = [item for item in load_recent(filename) if item.tool != tool] if tool else []
    try:
        _write_recent(items, filename)
    except OSError as exc:
        logger.warning(f"Could not clear recent items in '{filename}': {exc}")


def recent_for_tool(tool: str, filename: PathLike | None = None) -> list[RecentItem]:
    """Return recent items that were opened in `tool`."""
    return [item for item in load_recent(filename) if item.tool == tool]


def launch_args(item: RecentItem) -> list[str]:
    """Return the command-line arguments that reopen `item` in its tool."""
    flag = "--project_dir" if item.kind == "project" else "--file"
    return [flag, item.path]


def format_age(timestamp: float, now: float | None = None) -> str:
    """Return a short, human-readable age such as '5 min ago' or '3 days ago'."""
    seconds = max(0.0, (now or time.time()) - timestamp)
    for unit, size in (("day", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            value = int(seconds // size)
            if unit == "day":
                return f"{value} day{'s' if value > 1 else ''} ago"
            return f"{value} {unit} ago"
    return "just now"

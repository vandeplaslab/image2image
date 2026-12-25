"""Tests for the shared list of recent projects and files."""

from __future__ import annotations

from pathlib import Path

from image2image.utils.recent import (
    add_recent,
    clear_recent,
    format_age,
    launch_args,
    load_recent,
    recent_for_tool,
    remove_recent,
)


def test_add_recent_puts_newest_first_and_dedupes(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    add_recent(a, "register", "project")
    add_recent(b, "register", "project")
    add_recent(a, "register", "project")
    items = load_recent()
    assert [item.name for item in items] == ["a", "b"]
    assert all(item.exists for item in items)


def test_same_path_in_two_tools_is_kept_twice(tmp_path: Path) -> None:
    add_recent(tmp_path, "elastix", "project")
    add_recent(tmp_path, "valis", "project")
    assert [item.tool for item in load_recent()] == ["valis", "elastix"]
    assert [item.tool for item in recent_for_tool("elastix")] == ["elastix"]


def test_add_recent_respects_max_items(tmp_path: Path) -> None:
    for index in range(5):
        add_recent(tmp_path / f"f{index}.tiff", "crop", "file", max_items=3)
    assert [item.name for item in load_recent()] == ["f4.tiff", "f3.tiff", "f2.tiff"]


def test_remove_and_clear(tmp_path: Path) -> None:
    add_recent(tmp_path / "x.tiff", "viewer", "file")
    add_recent(tmp_path / "y.tiff", "viewer", "file")
    remove_recent(str(tmp_path / "x.tiff"), "viewer")
    assert [item.name for item in load_recent()] == ["y.tiff"]
    add_recent(tmp_path, "register", "project")
    clear_recent("viewer")
    assert [item.tool for item in load_recent()] == ["register"]
    clear_recent()
    assert load_recent() == []


def test_load_recent_tolerates_broken_file(tmp_path: Path) -> None:
    broken = tmp_path / "recent.json"
    broken.write_text("{not json")
    assert load_recent(broken) == []


def test_launch_args(tmp_path: Path) -> None:
    add_recent(tmp_path, "register", "project")
    add_recent(tmp_path / "img.tiff", "crop", "file")
    file_item, project_item = load_recent()
    assert launch_args(project_item) == ["--project_dir", project_item.path]
    assert launch_args(file_item) == ["--file", file_item.path]


def test_format_age() -> None:
    now = 1_000_000.0
    assert format_age(now - 10, now) == "just now"
    assert "min" in format_age(now - 600, now)
    assert "day" in format_age(now - 3 * 86400, now)

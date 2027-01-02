"""Tests for the commands that the Valis app sends to `i2reg`."""

from __future__ import annotations

import typing as ty
from pathlib import Path

import click
import pytest
from qtextra.queue.task import Task

pytest.importorskip("image2image_valis")

from image2image_reg.workflows.valis import ValisReg

from image2image.qt import _dialog_wsi
from image2image.qt.dialog_valis import ImageValisPlugin


@pytest.fixture
def make_task(tmp_path: Path) -> ty.Callable[..., Task]:
    """Return a function that makes the task of a project the way the app does."""
    project = ValisReg(name="test", output_dir=tmp_path)
    kws = {"write_transformed": True, "clip": "ignore", "cli_command_func": lambda: "custom-i2reg"}
    return lambda **kwargs: ImageValisPlugin.make_registration_task(project, **{**kws, **kwargs})


def test_commands_are_accepted_by_i2reg(make_task: ty.Callable[..., Task]) -> None:
    """Every argument used by the app exists in the command line interface of image2image-reg."""
    from image2image_reg.cli.valis import valis

    ctx = click.Context(valis)
    for command in make_task(write_attached=True, write_native=True, clip="part-remove").commands:
        assert command[0] == "custom-i2reg"
        name, *args = command[command.index("valis") + 1 :]
        parsed = valis.get_command(ctx, name).make_context(name, [arg.strip('"') for arg in args])
        if name == "write":
            assert parsed.params["clip"] == "part-remove"
            assert parsed.params["native_resolution"] is True
            assert parsed.params["overwrite"] is True


@pytest.mark.parametrize(
    "option", [{"clip": "remove"}, {"write_attached": True}, {"remove_merged": True}, {"write_native": True}]
)
def test_task_id_depends_on_export_options(make_task: ty.Callable[..., Task], option: dict) -> None:
    """Projects queued again with other export options are not treated as duplicates."""
    assert make_task().task_id != make_task(**option).task_id


@pytest.mark.parametrize(("which", "expected"), [("registration", "register"), ("transformation", "write")])
def test_copy_command(
    make_task: ty.Callable[..., Task], monkeypatch: pytest.MonkeyPatch, which: str, expected: str
) -> None:
    """The copied command is the requested one, although Valis has no pre-processing command."""
    copied: list[str] = []
    monkeypatch.setattr(_dialog_wsi.hp, "copy_text_to_clipboard", copied.append)

    class _Plugin:
        def _queue_registration_model(self, **_kwargs: ty.Any) -> Task:
            return make_task()

    _dialog_wsi.ImageWsiPluginWidget.on_copy_to_clipboard(ty.cast(ty.Any, _Plugin()), which)
    assert len(copied) == 1
    assert f"valis {expected} " in copied[0]
    assert ";" not in copied[0]

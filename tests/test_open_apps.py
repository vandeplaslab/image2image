"""Tests for opening other apps from plugin widgets."""

from __future__ import annotations

import pytest

import image2image.qt._dialog_base as dialog_base
from image2image.qt.dialog_elastix import ImageElastixPlugin
from image2image.qt.dialog_register import ImageRegistrationPlugin
from image2image.qt.dialog_warp import LandmarkWarpPlugin

APPS = {
    "on_open_launcher": "",
    "on_open_volume": "volume",
    "on_open_illumination": "illumination",
    "on_open_stains": "stains",
    "on_open_fusion": "fusion",
    "on_open_merge": "merge",
    "on_open_register": "register",
    "on_open_warp": "warp",
    "on_open_viewer": "viewer",
    "on_open_crop": "crop",
    "on_open_elastix": "elastix",
    "on_open_valis": "valis",
    "on_open_serial": "serial",
    "on_open_validate": "validate",
    "on_open_annotate": "annotate",
    "on_open_runner": "runner",
}


@pytest.mark.parametrize("plugin_cls", [ImageElastixPlugin, ImageRegistrationPlugin, LandmarkWarpPlugin])
@pytest.mark.parametrize(("method", "app"), APPS.items())
def test_plugins_can_open_apps(monkeypatch, plugin_cls, method, app) -> None:
    """Plugin widgets (not only windows) can launch other apps with CLI arguments."""
    calls = []
    monkeypatch.setattr(dialog_base, "create_new_window", lambda *args: calls.append(args))
    getattr(plugin_cls, method)("--file_dir", "path")
    assert calls == [(app, "--file_dir", "path")]

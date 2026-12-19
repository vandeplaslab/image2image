"""Tests for the package build script."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "package"


def _load_build() -> ModuleType:
    """Load package/build.py under its own name; `build` is also the name of the PyPA build frontend."""
    spec = importlib.util.spec_from_file_location("image2image_package_build", PACKAGE_DIR / "build.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_build()


@pytest.fixture
def steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace every build step with a recorder and return the list of recorded step names."""
    called: list[str] = []
    python = tmp_path / "python"
    python.write_text("")
    monkeypatch.setattr(build, "PYTHON", python)
    monkeypatch.setattr(build, "require_supported_platform", lambda: None)
    monkeypatch.setattr(build, "installed_package_dir", lambda: tmp_path)
    monkeypatch.setattr(build, "checkout_state", lambda: {"image2image": {"commit": "abc", "dirty": False}})
    monkeypatch.setattr(build, "changed_siblings", lambda *_a: [])
    for name in ("write_build_manifest", "record_expected_modules", "run_pyinstaller", "run_self_test"):
        monkeypatch.setattr(build, name, lambda *_a, _name=name, **_k: called.append(_name))
    monkeypatch.setattr(build, "sync_environment", lambda *_a, **_k: called.append("sync") or [])
    return called


def test_build_records_modules_before_pyinstaller_and_self_tests_after(steps: list[str]) -> None:
    assert build.main([]) == 0

    assert steps == ["sync", "write_build_manifest", "record_expected_modules", "run_pyinstaller", "run_self_test"]


def _dirty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "checkout_state", lambda: {"koyo": {"commit": "abc", "dirty": True}})


def test_release_build_refuses_dirty_checkouts(
    steps: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _dirty(monkeypatch)

    assert build.main([]) == 1

    assert steps == []
    assert "koyo" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [["--dev"], ["--sync-only"]])
def test_dirty_checkouts_are_allowed_for_dev_builds_and_syncs(
    steps: list[str], monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    _dirty(monkeypatch)

    assert build.main(flags) == 0

    assert steps[0] == "sync"


def test_release_build_without_sync_refuses_moved_checkouts(
    steps: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(build, "changed_siblings", lambda *_a: ["qtextra"])

    assert build.main(["--no-sync"]) == 1
    assert build.main(["--no-sync", "--dev"]) == 0

    assert "qtextra" in capsys.readouterr().err


def test_manifest_records_kind_packages_and_checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listing = json.dumps([{"name": "numpy", "version": "2.3.5"}])
    monkeypatch.setattr(
        build.subprocess, "run", lambda command, **_k: subprocess.CompletedProcess(command, 0, stdout=listing)
    )
    vcs = {"koyo": {"commit": "abc", "dirty": False}}

    build.write_build_manifest(tmp_path, vcs, release=True)

    manifest = json.loads((tmp_path / build.MANIFEST_FILENAME).read_text())
    assert manifest == {"schema_version": 1, "kind": "release", "packages": {"numpy": "2.3.5"}, "vcs": vcs}
    # package.sh checks this exact text before notarizing
    assert '"kind": "release"' in (tmp_path / build.MANIFEST_FILENAME).read_text()


def test_sync_only_stops_after_sync(steps: list[str]) -> None:
    assert build.main(["--sync-only"]) == 0

    assert steps == ["sync"]


def test_no_sync_leaves_the_environment_alone(steps: list[str]) -> None:
    assert build.main(["--no-sync"]) == 0

    assert "sync" not in steps


def test_missing_environment_fails_before_any_step(
    steps: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(build, "PYTHON", tmp_path / "missing")

    assert build.main([]) == 1

    assert steps == []
    assert "uv venv --python 3.12" in capsys.readouterr().err


def test_pyinstaller_keeps_its_cache_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(build, "_run", lambda command, env: commands.append(([str(p) for p in command], env)))

    build.run_pyinstaller(clean=False, debug=False)
    build.run_pyinstaller(clean=True, debug=True)

    assert "--clean" not in commands[0][0]
    assert commands[0][1] == {"PYINSTALLER_DEBUG": "0"}
    assert commands[1][0][-1] == "--clean"
    assert commands[1][1] == {"PYINSTALLER_DEBUG": "all"}
    assert commands[0][0][-1].endswith("image2image.spec")


def test_failed_command_raises_build_error() -> None:
    with pytest.raises(build.BuildError, match="exit code 3"):
        build._run([sys.executable, "-c", "raise SystemExit(3)"])


def test_missing_app_fails_the_self_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build, "APP_EXECUTABLE", tmp_path / "missing")

    with pytest.raises(build.BuildError, match="did not create"):
        build.run_self_test()


@pytest.mark.parametrize(
    ("platform", "machine", "message"),
    [("darwin", "x86_64", "arm64"), ("win32", "ARM64", "x64"), ("linux", "x86_64", "CI builds Linux")],
)
def test_unsupported_platforms_are_refused(
    monkeypatch: pytest.MonkeyPatch, platform: str, machine: str, message: str
) -> None:
    monkeypatch.setattr(build.sys, "platform", platform)
    monkeypatch.setattr(build, "IS_WINDOWS", platform == "win32")
    monkeypatch.setattr(build.platform, "machine", lambda: machine)

    with pytest.raises(build.BuildError, match=message):
        build.require_supported_platform()

"""Tests for the packaged-app self-test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from image2image.utils import selftest


def test_record_modules_keeps_only_importable_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "selftest_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "good.py").write_text("")
    (package / "broken.py").write_text("import module_that_does_not_exist")
    (package / "__main__.py").write_text("raise SystemExit(1)")
    monkeypatch.syspath_prepend(str(tmp_path))
    output = tmp_path / "modules.json"

    recorded = selftest.record_modules(output, packages=("selftest_pkg", "missing_pkg"))

    assert recorded == ["selftest_pkg", "selftest_pkg.good"]
    assert json.loads(output.read_text()) == recorded
    assert selftest.check_imports(output) == "2 modules imported"


def test_check_imports_reports_modules_missing_from_the_build(tmp_path: Path) -> None:
    expected = tmp_path / "modules.json"
    expected.write_text(json.dumps(["json", "module_missed_by_the_bundler"]))

    with pytest.raises(selftest.SelfTestError, match="(?s)1 of 2 modules failed.*module_missed_by_the_bundler"):
        selftest.check_imports(expected)


def test_check_imports_needs_a_recorded_list(tmp_path: Path) -> None:
    with pytest.raises(selftest.SelfTestError, match="No recorded module list"):
        selftest.check_imports(tmp_path / "missing.json")


def test_run_self_test_reports_every_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail() -> str:
        raise selftest.SelfTestError("broken")

    monkeypatch.setattr(selftest, "CHECKS", {"good": lambda: "fine", "bad": _fail})
    lines: list[str] = []

    assert not selftest.run_self_test(lines.append)
    assert lines == ["PASS good: fine", "FAIL bad: broken"]


def test_unsupported_vendor_readers_are_not_expected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selftest, "UNSUPPORTED_READERS", ("imzy._readers.bruker",))

    assert not selftest.is_packaged("imzy._readers.bruker")
    assert not selftest.is_packaged("imzy._readers.bruker.tdf")
    assert selftest.is_packaged("imzy._readers.bruker_like")
    assert selftest.is_packaged("image2image.cli")


def test_registration_recovers_known_shift() -> None:
    pytest.importorskip("itk")
    pytest.importorskip("image2image_reg")

    assert selftest.check_registration().startswith("registration recovered shift")

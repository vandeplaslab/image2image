"""PyInstaller spec for image2image on macOS, Windows and Linux.

Local builds run it through `package/build.py`; CI runs it directly with `pyinstaller package/image2image.spec`.
"""

import os
import sys
from pathlib import Path

from koyo.pyinstaller import get_runtime_hooks, load_hooks
from koyo.timer import MeasureTimer
from PyInstaller.building.build_main import COLLECT, EXE, PYZ, Analysis

import image2image
from image2image.assets import ICON_ICO

IS_MAC = sys.platform == "darwin"
BUNDLE_IDENTIFIER = "com.vandeplaslab.image2image"


def _get_pyinstaller_debug_mode() -> bool | str:
    """Return the PyInstaller bootloader debug mode from the environment."""
    debug_mode = os.getenv("PYINSTALLER_DEBUG", "").strip()
    if not debug_mode or debug_mode.lower() in {"0", "false", "no", "off", "none"}:
        return False
    if debug_mode.lower() in {"1", "true", "yes", "on"}:
        return "all"
    return debug_mode


DEBUG_MODE = _get_pyinstaller_debug_mode()
print("PyInstaller debug mode:", DEBUG_MODE)
# allowed values: hide-early, minimize-late, minimize-early, hide-late
CONSOLE_MODE = os.getenv("PYINSTALLER_CONSOLE", "hide-early")

PACKAGE_DIR = Path(SPECPATH)  # noqa: F821 - provided by PyInstaller
sys.path.insert(0, str(PACKAGE_DIR))
from itk_trim import is_unused_itk_file  # noqa: E402
from library_copies import prefer_library_copies  # noqa: E402

HOOKS_DIR = PACKAGE_DIR / "_hooks"
RUNTIMEHOOKS_DIR = PACKAGE_DIR / "_runtimehooks"
SCRIPT_FILE = PACKAGE_DIR / "launcher.py"

with MeasureTimer() as timer:
    hiddenimports, datas, binaries = load_hooks(HOOKS_DIR)
    print(f"Hooks took {timer.format(timer.elapsed_since_last())}")
    print(f"  hiddenimports: {len(hiddenimports)}, datas: {len(datas)}, binaries: {len(binaries)}")

    analysis = Analysis(
        [str(SCRIPT_FILE)],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        runtime_hooks=get_runtime_hooks(RUNTIMEHOOKS_DIR),
        excludes=["tcl", "Tkconstants", "Tkinter", "black", "mypy", "pyspa"],
    )
    n_files = len(analysis.binaries) + len(analysis.datas)
    analysis.binaries = [entry for entry in analysis.binaries if not is_unused_itk_file(entry[0])]
    analysis.datas = [entry for entry in analysis.datas if not is_unused_itk_file(entry[0])]
    print(f"Left out {n_files - len(analysis.binaries) - len(analysis.datas)} files of unused ITK modules")
    analysis.binaries = prefer_library_copies(analysis.binaries, analysis.binaries)
    analysis.datas = prefer_library_copies(analysis.datas, analysis.binaries)
    print(f"Analysis took {timer.format(timer.elapsed_since_last())}")

    pyz = PYZ(analysis.pure)
    print(f"PYZ took {timer.format(timer.elapsed_since_last())}")

    platform_options = (
        {"console": False, "entitlements_file": str(PACKAGE_DIR / "macos-pyinstaller" / "entitlements.plist")}
        if IS_MAC
        else {"console": True, "hide_console": CONSOLE_MODE}
    )
    exe = EXE(
        pyz,
        analysis.scripts,
        exclude_binaries=True,
        # macOS: the name must differ from the COLLECT directory on a case-insensitive file system
        name="image2image_" if IS_MAC else "image2image",
        debug=DEBUG_MODE,
        strip=False,
        upx=False,
        bootloader_ignore_signals=False,
        icon=str(ICON_ICO),
        bundle_identifier=BUNDLE_IDENTIFIER if IS_MAC else None,
        **platform_options,
    )
    print(f"EXE took {timer.format(timer.elapsed_since_last())}")

    collect = COLLECT(
        exe,
        analysis.binaries,
        analysis.zipfiles,
        analysis.datas,
        strip=False,
        upx=False,
        name="image2image",
    )
    print(f"COLLECT took {timer.format(timer.elapsed_since_last())}")

    if IS_MAC:
        app = BUNDLE(  # noqa: F821 - provided by PyInstaller
            collect,
            name="image2image.app",
            icon=str(ICON_ICO),
            bundle_identifier=BUNDLE_IDENTIFIER,
            info_plist={
                "CFBundleIdentifier": BUNDLE_IDENTIFIER,
                "CFBundleName": "image2image",
                "NSPrincipalClass": "NSApplication",
                "NSRequiresAquaSystemAppearance": "Yes",
                "NSHighResolutionCapable": "True",
                "LSHandlerRank": "Default",
                "NSHumanReadableCopyright": "Copyright 2023-2026 Van de Plas lab. All Rights Reserved",
                "LSMinimumSystemVersion": "10.13",
                "CFBundleShortVersionString": image2image.__version__,
                "CFBundleVersion": image2image.__version__,
            },
        )
        print(f"BUNDLE took {timer.format(timer.elapsed_since_last())}")

print(f"Built image2image in {timer()}")

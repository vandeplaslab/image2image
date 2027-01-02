# Application packaging

image2image is packaged with PyInstaller for macOS arm64 and Windows x64. CI also builds Linux on release tags.

- `build.py` is the one build script: it syncs the packaging environment, writes the build manifest, records the
  modules the self-test expects, runs PyInstaller and runs the self-test inside the packaged app.
- `sync.py` syncs the packaging environment.
- `image2image.spec` is the one PyInstaller spec, with platform branches. CI runs it directly (see below).
- `requirements.in` lists what the packaged app needs; `requirements.txt` is the lock compiled from it.
- `_hooks` and `_runtimehooks` hold the PyInstaller hooks; `itk_trim.py` leaves unused ITK modules out, and
  `library_copies.py` picks one copy of the shared libraries that rasterio and imagecodecs both ship.
- `macos-pyinstaller` and `windows-pyinstaller` hold the packaging environment (`venv_package`), the build output
  (`build`, `dist`), and the platform steps: DMG, zip, installer.

## Building

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Rust first. Windows also needs the
Visual Studio C++ build tools and the Windows SDK. The first build creates `venv_package` with Python 3.12.

```shell
package/macos-pyinstaller/build.sh         # release build
package/macos-pyinstaller/build.sh -z      # release build and DMG
package/macos-pyinstaller/build.sh -D      # dev build
package/macos-pyinstaller/build.sh -s      # sync only
```

```powershell
.\package\windows-pyinstaller\build.ps1 -zip -installer
.\package\windows-pyinstaller\build.ps1 -dev
.\package\windows-pyinstaller\build.ps1 -no_build
```

A **release build** is what gets distributed. It is refused when image2image or any sibling checkout has
uncommitted or untracked changes, and, when built without syncing, when a checkout moved since the last sync. A
**dev build** builds from whatever is checked out; do not distribute one.

| Operation | macOS | Windows |
| --- | --- | --- |
| Dev build | `-D` | `-dev` |
| Re-resolve the lock with newer registry packages | `-u` | `-upgrade` |
| Discard the PyInstaller cache | `-c` | `-clean` |
| Sync without building | `-s` | `-no_build` |
| Build without syncing | `-x` | `-no_sync` |
| PyInstaller debug output | `-g` | `-debug` |
| Package | `-z` (DMG) | `-zip`, `-installer` |
| Launch after building | `-l` | `-run` |

The wrappers call `build.py` with the packaging interpreter, which can also be run directly:
`package/macos-pyinstaller/venv_package/bin/python package/build.py --help`.

PyInstaller keeps its analysis cache in the platform `build` directory between builds. Use `-c` / `-clean` when
a build behaves oddly after changing hooks.

## Packaging environment

Every build starts with a sync, which makes `venv_package` match `requirements.txt` exactly: missing packages
are installed, extra ones removed. Sibling libraries are installed non-editably from their checkouts next to this
repository (`pytsf` from `timsMac`). A sibling is rebuilt only when its git commit moved since the previous sync,
or when it has uncommitted changes, so a sync where nothing moved takes seconds.

- Changed `requirements.in`, or want newer registry packages: build with `-u` / `-upgrade`, review the diff of
  `requirements.txt` and commit it.
- imzy is built with `IMZY_BUILD_RUST=1`; the sync fails when `imzy._imzml_rust` or `pytsf` does not import.

## Build manifest and self-test

Before PyInstaller runs, the build writes two files into the installed `image2image` package, and PyInstaller
bundles them:

- `_build_environment.json`, the build manifest: the build kind (release or dev), the version of every package and
  the git commit of every sibling. It is what is needed to rebuild a release.
- `_build_modules.json`: the modules of our own libraries that import in the packaging environment.

After PyInstaller, the build runs
`image2image self-test` inside the packaged app: it imports every recorded module and runs one small elastix
registration. A missing import or data file, a clashing shared library, or an ITK module that `itk_trim.py`
should have kept, fails the build here and not on a user's machine. Run it by hand with:

```shell
package/macos-pyinstaller/dist/image2image.app/Contents/MacOS/image2image_ self-test
```

`hook-own.py` includes every module of our own libraries. `hook-imzy.py` includes imzy's Rust extension and
`pytsf`, and collects vendor shared libraries per platform: Bruker libraries are excluded on macOS, which uses
`pytsf`, and Waters libraries are included only on Windows.

## Outputs and signing

Outputs live in each platform's `dist` directory:

- macOS: `image2image.app` and `image2image-v<VERSION>-macosx_arm64.dmg`
- Windows: `image2image/image2image.exe`, `image2image-v<VERSION>-win_amd64.zip`,
  and `image2image-<VERSION>-win_amd64-setup.exe`

`package.sh`, `zip.py` and `installer.ps1` package an existing build without rebuilding it. The DMG copies the
bundle into temporary staging and preserves the original `.app`. Set `MACOS_SIGN_IDENTITY` to sign and verify the
staged app with your Developer ID identity; without it, the DMG is for unsigned local use. Set
`MACOS_NOTARY_PROFILE` as well to notarize and staple the DMG; it names a notarytool keychain profile, created once
with `xcrun notarytool store-credentials <profile>`. Only signed release builds are notarized: `package.sh` checks
the build kind in the bundled manifest before creating the DMG.

Windows installers require Inno Setup 6. `installer.ps1` searches PATH and the standard installation directories;
pass `-InnoSetupCompiler` to override it. Windows code signing is not included.

## CI builds

`.github/workflows/ci.yml` builds macOS, Windows and Linux on release tags, and on a manual run of the workflow
(Actions > Test > Run workflow) to try a build without releasing. CI has no sibling checkouts, so it installs our own
libraries from PyPI and every other package at the version locked in `requirements.txt` (used as constraints). It
then records the expected modules, runs PyInstaller and runs the self-test in the packaged app, as a local build
does. On macOS the self-test runs after signing, then the DMG is notarized. A release tag without the Apple signing
secrets fails; a manual run builds an unsigned DMG.

## Tests

Packaging unit tests do not need GUI plugins:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_package_*.py tests/test_selftest.py
```

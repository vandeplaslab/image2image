param (
    [switch]$dev,
    [switch]$upgrade,
    [switch]$clean,
    [switch]$no_build,
    [switch]$no_sync,
    [switch]$debug,
    [switch]$zip,
    [switch]$installer,
    [string]$InnoSetupCompiler = "",
    [switch]$run,
    [switch]$help
)

$ErrorActionPreference = "Stop"

if ($help) {
    Write-Output @"
Usage: build.ps1 [-dev] [-upgrade] [-clean] [-no_build] [-no_sync] [-debug] [-zip] [-installer] [-run]

The work is done by package\build.py; this wrapper adds the zip archive and the installer.

  -dev: Dev build: uncommitted changes allowed.
  -upgrade: Re-resolve requirements.txt with newer registry packages.
  -clean: Discard the PyInstaller cache before building.
  -no_build: Sync the packaging environment without building.
  -no_sync: Do not sync the packaging environment.
  -debug: Enable PyInstaller debug output.
  -zip: Create a versioned ZIP.
  -installer: Compile an Inno Setup installer.
  -InnoSetupCompiler: Optional path to ISCC.exe.
  -run: Launch the built application.
  -help: Show help.

Creates venv_package with uv and Python 3.12 when missing.
"@
    return
}

[string]$python = Join-Path $PSScriptRoot "venv_package\Scripts\python.exe"
if (-not (Test-Path $python -PathType Leaf)) {
    & uv venv --python 3.12 (Join-Path $PSScriptRoot "venv_package")
    if ($LASTEXITCODE -ne 0) { throw "uv could not create the packaging environment." }
}

[string[]]$build_args = @()
if ($dev) { $build_args += "--dev" }
if ($upgrade) { $build_args += "--upgrade" }
if ($clean) { $build_args += "--clean" }
if ($no_build) { $build_args += "--sync-only" }
if ($no_sync) { $build_args += "--no-sync" }
if ($debug) { $build_args += "--debug" }

& $python (Join-Path $PSScriptRoot "..\build.py") @build_args
if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE." }
if ($no_build) { return }

if ($zip) {
    & $python (Join-Path $PSScriptRoot "zip.py")
    if ($LASTEXITCODE -ne 0) { throw "ZIP creation failed with exit code $LASTEXITCODE." }
}
if ($installer) {
    & (Join-Path $PSScriptRoot "installer.ps1") -PythonExecutable $python -InnoSetupCompiler $InnoSetupCompiler
}
if ($run) {
    [string]$app_dir = Join-Path $PSScriptRoot "dist\image2image"
    Start-Process (Join-Path $app_dir "image2image.exe") -WorkingDirectory $app_dir
}

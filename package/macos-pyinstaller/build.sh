#!/bin/zsh
# Build the macOS application bundle. The work is done by package/build.py; this wrapper adds the DMG step.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
python="$script_dir/venv_package/bin/python"
build_args=()
package=false
run=false

while getopts ':Ducsxgzlh' opt; do
  case "$opt" in
    D) build_args+=(--dev);;
    u) build_args+=(--upgrade);;
    c) build_args+=(--clean);;
    s) build_args+=(--sync-only);;
    x) build_args+=(--no-sync);;
    g) build_args+=(--debug);;
    z) package=true;;
    l) run=true;;
    h)
      cat <<'HELP'
Usage: build.sh [-D] [-u] [-c] [-s] [-x] [-g] [-z] [-l]
  -D  Dev build: uncommitted changes allowed, never notarized
  -u  Re-resolve requirements.txt with newer registry packages
  -c  Discard the PyInstaller cache before building
  -s  Sync the packaging environment without building
  -x  Do not sync the packaging environment
  -g  Enable PyInstaller debug output
  -z  Create a DMG after building (MACOS_SIGN_IDENTITY signs, MACOS_NOTARY_PROFILE notarizes)
  -l  Launch the app after building
  -h  Show help

Creates venv_package with uv and Python 3.12 when missing.
HELP
      exit 0;;
    *) echo "Invalid option: -$OPTARG" >&2; exit 1;;
  esac
done
shift "$((OPTIND - 1))"
if [[ $# -gt 0 ]]; then
  echo "Unexpected argument: $1" >&2
  exit 1
fi

if [[ ! -x "$python" ]]; then
  uv venv --python 3.12 "$script_dir/venv_package"
fi
"$python" "$script_dir/../build.py" "${build_args[@]}"

if $package; then
  /bin/zsh "$script_dir/package.sh"
fi
if $run; then
  open "$script_dir/dist/image2image.app"
fi

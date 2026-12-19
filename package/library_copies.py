"""Choose which copy of a shared library the packaged app uses when several wheels ship one with the same name.

rasterio and imagecodecs both vendor `libblosc` and `libzstd` under the same file and install names. PyInstaller
keeps both copies, but rewrites every library to resolve its dependencies through one symlink in the top-level
directory, so only one copy is ever loaded. imagecodecs' copies lack symbols that rasterio's GDAL needs
(`ZSTD_CCtx_setParameter`), while rasterio's copies export everything imagecodecs' copies do. The symlinks of these
libraries therefore point at rasterio's copies.

Only a symlink whose file name, version included, matches a copy of the preferred package is changed: libraries
with the same name but another version do not collide. The filter is applied in `image2image.spec`; the import
check of `image2image self-test` fails if a copy is missing symbols.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath

# library name without version -> package whose copy exports a superset of every other copy
PREFERRED_COPIES = {"libblosc": "rasterio", "libzstd": "rasterio"}

TocEntry = tuple[str, str, str]


def _path(destination: str) -> PurePosixPath:
    """Return a PyInstaller destination as a POSIX path, also on Windows."""
    return PurePosixPath(destination.replace("\\", "/"))


def prefer_library_copies(
    toc: Sequence[TocEntry], binaries: Sequence[TocEntry], preferred: dict[str, str] = PREFERRED_COPIES
) -> list[TocEntry]:
    """Point the top-level symlink of each preferred library at the copy of the preferred package with the same file name.

    Parameters
    ----------
    toc
        PyInstaller entries as `(destination, source, typecode)`; a symlink's source is the destination it links
        to. PyInstaller keeps symlinks with the data files.
    binaries
        PyInstaller binaries, where the copies of the libraries are.
    preferred
        Package whose copy to use, by library name without version.
    """
    copies = {
        (_path(dest).name, _path(dest).parts[0]): dest
        for dest, _source, typecode in binaries
        if typecode == "BINARY" and len(_path(dest).parts) > 1
    }
    result = []
    for dest, source, typecode in toc:
        filename = _path(dest).name
        key = (filename, preferred.get(filename.split(".")[0]))
        if typecode == "SYMLINK" and key in copies:
            source = copies[key]
        result.append((dest, source, typecode))
    return result

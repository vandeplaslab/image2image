"""Include every module of the libraries developed alongside image2image.

PyInstaller only follows imports it can see, and misses modules that are loaded lazily or by name.
`image2image self-test` imports every module of these libraries inside the packaged app, so all of them are listed
here. imzy data and libraries stay with `hook-imzy.py`, which filters platform-specific files.
"""

from importlib.util import find_spec

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

from image2image.utils.selftest import OWN_PACKAGES, is_packaged

# CI installs registry wheels, which may not include every library
installed = [package for package in OWN_PACKAGES if find_spec(package) is not None]

hiddenimports = [name for package in installed for name in collect_submodules(package, filter=is_packaged)]
datas = [entry for package in installed if package != "imzy" for entry in collect_data_files(package)]
datas += [entry for package in installed for entry in copy_metadata(package)]

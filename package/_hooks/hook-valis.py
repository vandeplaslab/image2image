"""image2image-valis hook (Valis registration)."""

from koyo.system import is_installed
from PyInstaller.utils.hooks import collect_submodules, copy_metadata

if is_installed("image2image_valis"):
    # extractors, matchers and non-rigid methods are imported only when selected
    hiddenimports = collect_submodules("image2image_valis")
    datas = copy_metadata("image2image-valis")

from PyInstaller.utils.hooks import collect_data_files

# napari_resources loads logos and fonts from `napari_resources.resources`, a namespace package that PyInstaller
# does not find on its own, so the whole directory is collected as files
datas = (
    collect_data_files("napari")
    + collect_data_files("napari_plot")
    + collect_data_files("napari_resources", subdir="resources", include_py_files=True)
)

import os
from importlib.util import find_spec

from PyInstaller.utils.hooks import collect_data_files

hiddenimports = ["glasbey", "freetype", "six"]
datas = (
    collect_data_files("freetype")
    + collect_data_files("glasbey")
    + collect_data_files("ome_types")
    + collect_data_files("distributed")
    + collect_data_files("xmlschema")
)

# ipykernel (interactive console) loads the debugger, which needs its vendored pydevd sources
if find_spec("debugpy") is not None:
    import debugpy._vendored

    datas += [(os.path.dirname(debugpy._vendored.__file__), "debugpy/_vendored")]

# ------------------------------------------------------------------
# Copyright (c) 2020 PyInstaller Development Team.
#
# This file is distributed under the terms of the GNU General Public
# License (version 2.0 or later).
#
# The full license is available in LICENSE.GPL.txt, distributed with
# this software.
#
# SPDX-License-Identifier: GPL-2.0-or-later
# ------------------------------------------------------------------

from PyInstaller.utils.hooks import collect_data_files, collect_submodules
from qtpy import API_NAME


def filter_vispy(name: str) -> bool:
    """Filter which hidden imports should be included."""
    if "tests" in name or "docs" in name:
        return False
    # only the backend of the Qt binding in use is included, below
    return "backends" not in name


datas = collect_data_files("vispy")
hiddenimports = [*collect_submodules("vispy", filter=filter_vispy), f"vispy.app.backends._{API_NAME.lower()}"]

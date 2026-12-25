"""Entry script of the packaged app.

PyInstaller takes a package from the directory of the entry script when the script lives inside it. Starting from
this file instead of `src/image2image/__main__.py` makes it bundle the image2image installed in the packaging
environment, which is the one whose modules the self-test recorded.
"""

import sys
from multiprocessing import freeze_support, set_start_method

from image2image.__main__ import main

if __name__ == "__main__":
    freeze_support()
    if sys.platform == "darwin":
        set_start_method("spawn", True)
    sys.exit(main())

"""Shortcuts helper for image2image."""

import qtextra.helpers as hp
from qtextra.widgets.qt_dialog import QtFramelessTool
from qtpy.QtWidgets import QWidget


class ShortcutsDialog(QtFramelessTool):
    """Provide shortcuts information."""

    TITLE = "Shortcuts"
    SHORTCUTS = ""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setMinimumWidth(250)
        self.setMinimumHeight(300)

    def set_shortcuts(self, text: str) -> None:
        """Replace the list of shortcuts."""
        self.shortcuts_label.setText(text)

    # noinspection PyAttributeOutsideInit
    def make_panel(self):
        """Make panel."""
        self.shortcuts_label = hp.make_scrollable_label(self, self.SHORTCUTS, object_name="shortcuts", wrap=True)
        layout = hp.make_v_layout(self._make_hide_handle(self.TITLE)[1], self.shortcuts_label)
        layout.setContentsMargins(6, 6, 6, 6)
        return layout


class RegisterShortcutsDialog(ShortcutsDialog):
    """Provide shortcuts information."""

    TITLE = "Fiducials App Shortcuts"
    SHORTCUTS = """
    <br><b>F1</b> - Open documentation in the browser.
    <br>
    <br><b>Ctrl+T</b> - Open the IPython console.
    <br><b>Ctrl+O</b> - Import project.
    <br><b>Ctrl+S</b> - Export project.
    <br><b>Ctrl+F</b> - Add fixed image.
    <br><b>Ctrl+M</b> - Add moving image.
    <br><b>Ctrl+Z</b> - Undo the last change to the fiducials.
    <br><b>Ctrl+Shift+Z</b> - Redo the last undone change to the fiducials.
    <br><b>Ctrl+Shift+F</b> - Show fiducials table.
    <br><b>Ctrl+Y</b> - Show this shortcuts list.
    <br>
    <br><b>1</b> - Activate zoom mode in both images.
    <br><b>2</b> - Activate add-points mode in both images.
    <br><b>3</b> - Activate move-points mode in both images.
    <br><b>A</b> - Zoom-in on previous point in both images (useful if trying to refine registration).
    <br><b>D</b> - Zoom-in on next point in both images (useful if trying to refine registration).
    <br><b>L</b> - Use currently shown area in the <b>fixed</b> image as the 'Area of interest'.
    <br><b>Z</b> - Zoom-in on the currently set 'Area of interest'.
    <br><b>T</b> - Toggle between each of the transformed <b>moving</b> images.
    <br><b>R</b> - Toggle between <b>overlay</b> and <b>random</b> view types.
    <br><b>N</b> - Increment the <b>dataset</b> in the <b>moving</b> image.
    <br><b>P</b> - Decrement the <b>dataset</b> in the <b>moving</b> image.
    <br><b>S</b> - Quickly enable/disable image synchronization.
    <br><b>V</b> - Toggle visibility of the transformed <b>moving</b> image.
    <br><b>F</b> - Start/stop blinking the transformed <b>moving</b> image (flicker comparison).
    <br><b>Q</b> - Decrease opacity of the transformed <b>moving</b> image.
    <br><b>E</b> - Increase opacity of the transformed <b>moving</b> image.
    """


class WsiPrepShortcutsDialog(ShortcutsDialog):
    """Provide shortcuts information."""

    TITLE = "WSIPREP App Shortcuts"
    SHORTCUTS = """
    <br><b>F1</b> - Open documentation in the browser.
    <br>
    <br><b>Ctrl+T</b> - Open the IPython console.
    <br><b>Ctrl+I</b> - Add image.
    <br><b>Ctrl+B</b> - Show scale bar controls.
    <br><b>Ctrl+Y</b> - Show this shortcuts list.
    <br>
    <br><b>Q</b> - Rotate images left.
    <br><b>E</b> - Rotate images right.
    <br><b>W</b> - Translate images up.
    <br><b>S</b> - Translate images down.
    <br><b>A</b> - Translate images left.
    <br><b>D</b> - Translate images right.
    <br><b>F</b> - Flip images left-right.
    <br><b>R</b> - Set currently selected image as the reference.
    <br><b>Z</b> - Accept image (use in registration).
    <br><b>X</b> - Reject image (don't use in registration).
    <br><b>L</b> - Lock image - rotation, translation, flipping will no longer be updated.
    <br><b>U</b> - Unlock image - rotation, translation, flipping will be updated.
    <br><b>N</b> - Go to the next group in the Group selection (skip 'All', 'None').
    <br><b>P</b> - Go to the previous group in the Group selection (skip 'All', 'None').
    <br><b>G</b> - Toggle between the overlay and group view.
    """

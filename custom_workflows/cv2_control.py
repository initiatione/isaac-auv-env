"""Optional OpenCV keyboard control helpers for play scripts."""

from __future__ import annotations

import cv2
import numpy as np


def create_control_window(name: str) -> bool:
    """Create a small OpenCV key-capture window when HighGUI is available.

    Returns:
        True if the window was created and keyboard input can be read through
        OpenCV. False if the installed OpenCV build has no GUI backend.
    """
    try:
        cv2.imshow(name, np.zeros((100, 100, 3), dtype=np.uint8))
        cv2.waitKey(1)
    except cv2.error as exc:
        print(
            "[WARN] OpenCV HighGUI is unavailable; keyboard controls are disabled. "
            "Isaac Sim visualization will continue."
        )
        print(f"[WARN] OpenCV error: {exc}")
        return False
    return True


def read_control_key(enabled: bool) -> int:
    """Read one OpenCV key event, or return -1 when key capture is disabled."""
    if not enabled:
        return -1
    try:
        return cv2.waitKey(1)
    except cv2.error:
        return -1

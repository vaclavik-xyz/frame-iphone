"""Where to draw the mirror: an OpenVR overlay matrix from the phone's pose.

Phone frame (fip.pose): +x along the long side towards the Dynamic Island (the top), +y
along the short side, +z out of the screen. An OpenVR overlay is a quad in its own XY
plane, picture right along +X, picture up along +Y, seen from +Z.

- Portrait picture: up = +x, out = +z, so right = up × out = -y.
- Landscape picture (the mirror is wider than tall): up is along the short side, +y or -y,
  whichever points more upward in the world (iOS turns its picture to stay upright);
  right = up × out.

Size: the physical screen (2868 x 1320 px at 460 ppi: 158.4 x 72.9 mm, computed from the
published figures). The detected outline is content dependent (docs/detection.md), so
only its centre and axes are used.
"""
from __future__ import annotations

import numpy as np

SCREEN_M = (0.1584, 0.0729)      # long, short side of the display, m (computed, see docstring)


def overlay_matrix(phone_world: np.ndarray, landscape: bool, world_up=(0.0, 1.0, 0.0),
                   lift_m: float = 0.001, offset_m=(0.0, 0.0)) -> np.ndarray:
    """4x4 overlay transform. lift_m: how far in front of the glass to draw;
    offset_m: (x, y) shift of the drawn centre in the phone frame (a calibration knob)."""
    R = phone_world[:3, :3]
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    if landscape:
        up = y if y @ np.asarray(world_up) >= 0 else -y
    else:
        up = x
    right = np.cross(up, z)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = right, up, z
    M[:3, 3] = phone_world[:3, 3] + R @ np.array([offset_m[0], offset_m[1], lift_m])
    return M


def overlay_width(landscape: bool) -> float:
    return SCREEN_M[0] if landscape else SCREEN_M[1]


def anchored_offset(detected_long_m: float, island_mm, island_from_top_mm: float) -> float:
    """Shift (m, along the phone's +x) from the detected rectangle's centre to the display's.

    The display's top edge is placed island_from_top_mm above the island's centre, and the
    display hangs SCREEN_M[0] below it. island_mm (the island's centre below the detected
    +x edge) unknown: the detected top edge is taken as the display's (what the recordings
    suggest, docs/detection.md)."""
    gap = 0.0 if island_mm is None else (island_from_top_mm - island_mm) / 1000.0
    top = detected_long_m / 2 + gap
    return top - SCREEN_M[0] / 2

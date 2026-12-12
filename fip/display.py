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

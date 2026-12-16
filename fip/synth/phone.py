"""The phone's geometry for the synthetic renderer, and the rectangle its labels mark.

Phone frame (as fip.pose and fip.phone3d.mesh): origin at the display's centre on the
front glass plane, +x along the long side towards the Dynamic Island, +y along the short
side, +z out of the display. The body spans z in [-THICK, 0]; the camera plateau stands
PLATEAU_H out of the back at the +x end.

Two rectangles on the front plane:

- the display (DISPLAY_SIZE, 158.4 x 72.9 mm, rounded corners): what the renderer lights;
- the label rectangle (LABEL_SIZE, LABEL_CENTER_X): what the real training labels mark.
  The real labels are the tracker's fitted rectangle, fip.pose.DEFAULT_SIZE times a scale
  of 0.88-0.92 in every take (docs/detection.md, "Acquiring without the island";
  bench/labels-dark scale 0.896-0.908), so 0.90 x DEFAULT_SIZE = 145.8 x 70.2 mm, centred
  across. Along the long side it is placed by the island: its centre measured 5.8-7.1 mm
  (median of the takes' medians 6.1-6.2) below the detected +x edge (docs/detection.md,
  "Where to draw"), so the label's +x edge is LABEL_TOP_FROM_ISLAND above the island's
  centre: with the island 4.9 mm below the display's edge (iOS layout, unverified for this
  model) that is 1.3 mm beyond the display (the saturated screen's glow), and the label
  ends about 13 mm short of the display's -x end (a dark toolbar or dock in the flash
  page, unverified). Synthetic labels mark the same rectangle so that they mean what the
  real ones mean when mixed in training; ``display_corners`` (the physical display) is
  written as well. A sheet of renders next to real views (tools/synth_sheet.py) showed the
  island 3 mm too close to the label's edge with the label inside the display, hence this.
"""
from __future__ import annotations

import numpy as np

from ..identity import ISLAND_FROM_TOP_MM
from ..pose import DEFAULT_SIZE

BODY_SIZE = (0.1630, 0.0776)         # m, outline of the body (fip.phone3d.mesh)
THICK = 0.00825                      # m, body thickness without the plateau
BODY_R = 0.0118                      # m, corner radius of the body seen from the front
BODY_BEVEL = 0.0011                  # m, rounding of the body's front and back edges
DISPLAY_SIZE = (0.1584, 0.0729)      # m, the active display (fip.display.SCREEN_M)
DISPLAY_R = 0.0095                   # m, the display's corner radius
ISLAND_CX = DISPLAY_SIZE[0] / 2 - ISLAND_FROM_TOP_MM / 1000.0   # island centre, x
ISLAND_HALF = (0.0031, 0.0104)       # m, half extents (x, y) of the pill (126 x 37 pt at 3x, 460 ppi)
PLATEAU_LEN = 0.0385                 # m, along x
PLATEAU_CX = BODY_SIZE[0] / 2 - 0.0016 - PLATEAU_LEN / 2   # the plateau's centre, x
PLATEAU_H = 0.0022                   # m, how far it stands out of the back
PLATEAU_R = 0.0085
PLATEAU_BEVEL = 0.0007
LENSES = ((0.0655, -0.0205), (0.0465, -0.0205), (0.0560, -0.0040))   # (x, y) of the three lenses
LENS_R = 0.0078

LABEL_SCALE = 0.90
LABEL_SIZE = (DEFAULT_SIZE[0] * LABEL_SCALE, DEFAULT_SIZE[1] * LABEL_SCALE)
LABEL_TOP_FROM_ISLAND = 0.0062       # m, the label's +x edge above the island's centre (measured)
LABEL_CENTER_X = ISLAND_CX + LABEL_TOP_FROM_ISLAND - LABEL_SIZE[0] / 2


def rect_corners(size, cx: float = 0.0, z: float = 0.0) -> np.ndarray:
    """(4, 3) corners of a rectangle on the plane z, centred at (cx, 0), in fip.pose's
    order: clockwise seen from +z, side 0-1 long, corners 1 and 2 at the +x (island) end."""
    L, S = size
    return np.array([[cx - L / 2, S / 2, z], [cx + L / 2, S / 2, z], [cx + L / 2, -S / 2, z], [cx - L / 2, -S / 2, z]])


def label_corners() -> np.ndarray:
    return rect_corners(LABEL_SIZE, LABEL_CENTER_X)


def display_corners() -> np.ndarray:
    return rect_corners(DISPLAY_SIZE)


def island_center() -> np.ndarray:
    return np.array([ISLAND_CX, 0.0, 0.0])


def label_pose(phone_from: np.ndarray) -> np.ndarray:
    """head_from_label (4x4): the frame fip.pose fits (origin at the label rectangle's
    centre, same axes) from head_from_phone."""
    T = np.eye(4)
    T[0, 3] = LABEL_CENTER_X
    return phone_from @ T


# ---- signed distances (metres), the reference the torch renderer mirrors

def sd_round_rect(p2: np.ndarray, half, r: float) -> np.ndarray:
    """Signed distance of points (..., 2) to a rounded rectangle (half extents, corner r)."""
    q = np.abs(p2) - (np.asarray(half, float) - r)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0) - r


def sd_slab(p: np.ndarray, half, r_xy: float, z0: float, z1: float, bevel: float, cx: float = 0.0) -> np.ndarray:
    """A rounded rectangle (half extents, corner r_xy, centred at (cx, 0)) extruded from
    z0 to z1 with its front and back edges rounded by bevel."""
    p = np.asarray(p, float)
    d2 = sd_round_rect(p[..., :2] - np.array([cx, 0.0]), half, r_xy) + bevel
    dz = np.abs(p[..., 2] - 0.5 * (z0 + z1)) - (0.5 * (z1 - z0) - bevel)
    w = np.stack([d2, dz], axis=-1)
    return np.minimum(np.max(w, axis=-1), 0.0) + np.linalg.norm(np.maximum(w, 0.0), axis=-1) - bevel


def phone_sdf(p: np.ndarray) -> np.ndarray:
    """Signed distance to the phone (body and camera plateau), points (..., 3) in the
    phone frame."""
    body = sd_slab(p, (BODY_SIZE[0] / 2, BODY_SIZE[1] / 2), BODY_R, -THICK, 0.0, BODY_BEVEL)
    plat = sd_slab(p, (PLATEAU_LEN / 2, BODY_SIZE[1] / 2 - 0.0012), PLATEAU_R, -THICK - PLATEAU_H, -THICK + 0.0005,
                   PLATEAU_BEVEL, cx=PLATEAU_CX)
    return np.minimum(body, plat)


def on_display(xy: np.ndarray) -> np.ndarray:
    """Points (..., 2) of the front plane that lie on the display (lit area, island
    included)."""
    return sd_round_rect(xy, (DISPLAY_SIZE[0] / 2, DISPLAY_SIZE[1] / 2), DISPLAY_R) <= 0


def on_island(xy: np.ndarray) -> np.ndarray:
    return sd_round_rect(np.asarray(xy, float) - np.array([ISLAND_CX, 0.0]), ISLAND_HALF, ISLAND_HALF[0]) <= 0

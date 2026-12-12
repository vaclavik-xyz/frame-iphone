"""Is it the screen, and which end is the top: the Dynamic Island.

The island is a black pill centred near the top edge of the screen, and it stays black
whatever the screen shows. In the side cameras it shows as a dark bar across the short
axis near one end, even on a saturated screen and at about 0.7 m (tools/crops.py
mosaics, 2026-12-12). Blurred bright blobs that pass the quad tests (a lamp, a window)
have no such bar.

Measured on an upright crop of the fitted rectangle (``rectify``, 1 px per mm, long axis
horizontal, model +x to the right): at each short end, a strip from ``near_mm`` to
``far_mm`` inside the edge is reduced to one value per row (the row's darkest pixel). The
island makes those values dip around the middle row with bright rows on both sides.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera
from .pose import Pose, model_corners

PX_PER_MM = 1.0


def rectify(img: np.ndarray, cam: Camera, pose: Pose, size, margin_mm: float = 0.0):
    """Upright crop of the fitted rectangle (grown by margin), or None if not in front of
    the camera. Long axis horizontal, model +x to the right, model +y up."""
    L, S = size[0] * pose.scale, size[1] * pose.scale
    m = margin_mm / 1000
    pts = model_corners((L + 2 * m, S + 2 * m)) @ pose.R.T + pose.t
    uv, depth = cam.project(pts)
    if (depth <= 0.05).any():
        return None
    w = int(round((L + 2 * m) * 1000 * PX_PER_MM))
    h = int(round((S + 2 * m) * 1000 * PX_PER_MM))
    if w < 20 or h < 10:
        return None
    # model_corners order: (-L,+S), (+L,+S), (+L,-S), (-L,-S)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(uv.astype(np.float32), dst)
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR)


@dataclass
class Island:
    plus: float     # dip depth (grey levels) at the +x end
    minus: float    # at the -x end
    bright: float   # the screen's own level near the ends

    @property
    def end(self) -> int:
        """+1 or -1: the end the island is at; 0 when it can't tell."""
        hi, lo = max(self.plus, self.minus), min(self.plus, self.minus)
        if hi < 40 or hi < 2 * max(lo, 1.0):
            return 0
        return 1 if self.plus > self.minus else -1


def _dip(strip: np.ndarray) -> tuple[float, float]:
    """(depth of the middle rows' dip below the rows around them, level of those rows)."""
    prof = cv2.GaussianBlur(strip.min(axis=1).astype(np.float32).reshape(-1, 1), (1, 3), 0).ravel()
    n = len(prof)
    mid = prof[int(0.42 * n):int(0.58 * n) + 1]
    side = np.concatenate([prof[int(0.18 * n):int(0.32 * n)], prof[int(0.68 * n):int(0.82 * n)]])
    if len(mid) == 0 or len(side) == 0:
        return 0.0, 0.0
    level = float(np.percentile(side, 60))
    return max(0.0, level - float(np.min(mid))), level


def island(crop: np.ndarray, near_mm: float = 2.0, far_mm: float = 10.0) -> Island:
    w = crop.shape[1]
    a, b = int(near_mm * PX_PER_MM), int(far_mm * PX_PER_MM)
    plus, lp = _dip(crop[:, w - b:w - a])
    minus, lm = _dip(crop[:, a:b])
    return Island(plus, minus, max(lp, lm))

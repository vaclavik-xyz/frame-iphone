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
from .pose import Pose

PX_PER_MM = 1.0


def rectify(img: np.ndarray, cam: Camera, pose: Pose, size, margin_mm: float = 0.0, last_mm: float = 0.0):
    """Upright crop of the fitted rectangle (grown by margin), or None if not in front of
    the camera. Long axis horizontal, model +x to the right, model +y up. Every crop pixel
    is a point on the rectangle's plane projected through the camera's own (fisheye) model:
    a homography from the four corners bends the inside by about a millimetre in these
    cameras (tests/test_tracker.py). last_mm > 0: only the last last_mm of the crop at the
    +x end (same scale and columns as the right end of the full crop)."""
    L, S = size[0] * pose.scale, size[1] * pose.scale
    m = margin_mm / 1000
    w = int(round((L + 2 * m) * 1000 * PX_PER_MM))
    h = int(round((S + 2 * m) * 1000 * PX_PER_MM))
    if w < 20 or h < 10:
        return None
    # pixel (u, v) -> model (x, y): x from -L/2-m to +L/2+m, y from +S/2+m (top row) down
    xs = (np.arange(w) + 0.5) / w * (L + 2 * m) - (L / 2 + m)
    if last_mm > 0:
        xs = xs[-int(round(last_mm * PX_PER_MM)):]
        w = len(xs)
    ys = (S / 2 + m) - (np.arange(h) + 0.5) / h * (S + 2 * m)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1) @ pose.R.T + pose.t
    uv, depth = cam.project(pts)
    if (depth <= 0.05).any():
        return None
    mapx = uv[:, 0].reshape(h, w).astype(np.float32)
    mapy = uv[:, 1].reshape(h, w).astype(np.float32)
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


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


def island_direct(img: np.ndarray, cam: Camera, pose: Pose, size,
                  near_mm: float = 2.0, far_mm: float = 10.0) -> Island | None:
    """Fast equivalent of ``island(rectify(img, cam, pose, size))``: projects and remaps
    only the two narrow end strips (near_mm..far_mm from each short edge, ~10x fewer pixels)."""
    L, S = size[0] * pose.scale, size[1] * pose.scale
    w = int(round(L * 1000 * PX_PER_MM))
    h = int(round(S * 1000 * PX_PER_MM))
    a, b = int(near_mm * PX_PER_MM), int(far_mm * PX_PER_MM)
    if w < 20 or h < 10 or b <= a or w - b < 0:
        return None
    xs_all = (np.arange(w) + 0.5) / w * L - (L / 2)
    xs_minus = xs_all[a:b]
    xs_plus = xs_all[w - b:w - a]
    nw = len(xs_minus)
    xs = np.concatenate([xs_minus, xs_plus])
    ys = (S / 2) - (np.arange(h) + 0.5) / h * S
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1) @ pose.R.T + pose.t
    uv, depth = cam.project(pts)
    if (depth <= 0.05).any():
        return None
    mapx = uv[:, 0].reshape(h, 2 * nw).astype(np.float32)
    mapy = uv[:, 1].reshape(h, 2 * nw).astype(np.float32)
    strips = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    minus, lm = _dip(strips[:, :nw])
    plus, lp = _dip(strips[:, nw:])
    return Island(plus, minus, max(lp, lm))


# The island's centre below the display's top edge: 11 pt inset plus half its 37.33 pt
# height, at 3 px per pt and 460 ppi (iOS layout figures for the Pro models, from memory:
# **unverified** for the 17 Pro Max). docs/detection.md uses it to anchor the drawn screen.
ISLAND_FROM_TOP_MM = 4.9


def island_from_edge(img, cam, pose, size, ppm: float = 4.0, margin_mm: float = 6.0):
    """mm from the fitted rectangle's +x edge (inward) to the island's centre, or None.
    Measured on an upright crop at ppm px/mm grown by margin_mm: in the middle rows
    (|y| < 4 mm) the darkness-weighted centre of the dip within 14 mm of the edge."""
    global PX_PER_MM
    old, PX_PER_MM = PX_PER_MM, ppm
    try:
        crop = rectify(img, cam, pose, size, margin_mm=margin_mm, last_mm=margin_mm + 31.0)
    finally:
        PX_PER_MM = old
    if crop is None:
        return None
    h, w = crop.shape
    mid = crop[int(h / 2 - 4 * ppm):int(h / 2 + 4 * ppm)].astype(float)
    col = np.percentile(mid, 20, axis=0)
    edge = w - margin_mm * ppm
    lo, hi = int(edge - 14 * ppm), int(edge)
    ref = col[int(edge - 30 * ppm):int(edge - 16 * ppm)]
    if lo < 0 or len(ref) == 0:
        return None
    dark = np.clip(np.percentile(ref, 50) - col[lo:hi], 0, None)
    if dark.max() < 80:
        return None
    # the island is the dark run around the darkest column; the screen's own edge, darkening
    # into the window from the right past a bright gap, is a separate run and left out
    half = 0.5 * dark.max()
    i = j = int(np.argmax(dark))
    while i > 0 and dark[i - 1] > half:
        i -= 1
    while j < len(dark) - 1 and dark[j + 1] > half:
        j += 1
    if j == len(dark) - 1:
        return None                      # the run reaches the edge: no gap, can't tell them apart
    w = dark[i:j + 1]
    c = lo + (np.arange(i, j + 1) * w).sum() / w.sum()
    return float((edge - c) / ppm)

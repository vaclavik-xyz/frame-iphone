"""Screen candidates from the segmentation network (docs/network.md), on the CPU via OpenCV.

The network (tools/nn_train.py, exported to ONNX) marks the pixels of the phone's display,
whatever it shows. Here its mask becomes ``fip.detect.Candidate``s like the lit-quad
detector's: the outline of each patch fitted with a quadrilateral (``fit_quad``). Two
passes: the whole image at ``coarse`` scale (quarter size: about 8 ms a camera on the
Frame) finds the patches; each is then looked at again at full size in a window around it,
which gives the corners to a pixel or better.
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from .detect import Candidate, find_edges, fit_quad, refine_sides

NET_LEVEL = -1     # Candidate.level of the network's candidates (lit-quad ones carry their threshold; _cross uses 0)
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'screen.onnx')
EDGES = ('partial', 'all4')
MASK_SHIFT_PX = 0.9   # the mask's outline lies this far outside the screen's edge (median, docs/detection.md)


def refine_quad(img: np.ndarray, corners: np.ndarray, edges: str = 'partial', unrefined_shift: float = 0.0) -> np.ndarray:
    """A network quad's corners moved onto the screen's edges. 'all4': only where all four
    sides are a clear step (find_edges), else unchanged; 'partial': each side that is one
    (refine_sides), the others moved inwards by unrefined_shift."""
    if edges == 'all4':
        out = find_edges(img, corners, half=6.0, min_points=10, min_step=40.0)
        return corners if out is None else out
    return refine_sides(img, corners, half=6.0, min_points=10, min_step=40.0,
                        unrefined_shift=unrefined_shift).corners


class ScreenNet:
    def __init__(self, path: str = DEFAULT_MODEL, threshold: float = 0.5, min_area: float = 250.0,
                 edges: str = 'partial'):
        if edges not in EDGES:
            raise ValueError(f'edges must be one of {EDGES}, got {edges!r}')
        self.path = path
        self.net = cv2.dnn.readNetFromONNX(path)
        self.threshold, self.min_area, self.edges = threshold, min_area, edges

    def clone(self) -> 'ScreenNet':
        return ScreenNet(self.path, threshold=self.threshold, min_area=self.min_area, edges=self.edges)

    def prob(self, img: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Probability of the display per pixel of img resized by scale (that size)."""
        x = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = x.shape
        H, W = -(-h // 32) * 32, -(-w // 32) * 32
        x = cv2.copyMakeBorder(x, 0, H - h, 0, W - w, cv2.BORDER_CONSTANT, value=0)
        self.net.setInput(x.astype(np.float32)[None, None] / 255.0 - 0.5)
        logit = self.net.forward()[0, 0]
        p = 1.0 / (1.0 + np.exp(-logit))
        return cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)[:h, :w]

    def _quads(self, p: np.ndarray, min_area: float):
        bw = (p >= self.threshold).astype(np.uint8)
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cs:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            q = fit_quad(c)
            if q is None:
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            m = np.zeros(bw.shape, np.uint8)
            cv2.drawContours(m, [c], -1, 1, -1)
            out.append((q[0], q[1], area, area / max(hull, 1.0), float(p[m > 0].mean())))
        return out

    def candidates(self, img: np.ndarray, mask: Optional[np.ndarray] = None, roi=None,
                   coarse: float = 0.25, window_px: int = 24, refine: bool = True) -> list[Candidate]:
        """Display candidates in a grey camera image (optionally only inside roi = (x0, y0,
        x1, y1) and the lens mask). refine: the sides that are a clear step down to the
        surroundings are moved onto those edges (``refine_quad``; with edges='all4' only
        when all four are, as the lit-quad detector does)."""
        x0 = y0 = 0
        sub = img
        if roi is not None:
            x0, y0, x1, y1 = (int(v) for v in roi)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
            if x1 - x0 < 16 or y1 - y0 < 16:
                return []
            sub = img[y0:y1, x0:x1]
        # coarse pass: a window that is already small is looked at full size right away
        s = coarse if roi is None or max(sub.shape) > 320 else 1.0
        found = []
        for q, _, area, _, _ in self._quads(self.prob(sub, s), self.min_area * s * s):
            if s == 1.0:
                found.append(q + [x0, y0])
                continue
            c = q / s + [x0, y0]
            lo = np.floor(c.min(axis=0) - window_px).astype(int)
            hi = np.ceil(c.max(axis=0) + window_px).astype(int)
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, [img.shape[1], img.shape[0]])
            fine = self._quads(self.prob(img[lo[1]:hi[1], lo[0]:hi[0]]), self.min_area)
            if fine:
                best = max(fine, key=lambda f: f[2])
                found.append(best[0] + lo)
            else:
                found.append(c)
        out = []
        for corners in found:
            if refine:
                corners = refine_quad(img, corners, self.edges, MASK_SHIFT_PX)
            cand = self._candidate(img, corners, mask)
            if cand is not None:
                out.append(cand)
        return out

    @staticmethod
    def _candidate(img, corners, mask) -> Optional[Candidate]:
        h, w = img.shape[:2]
        q = np.round(corners).astype(np.int32)
        pad = 5
        x0 = max(0, int(q[:, 0].min()) - pad)
        y0 = max(0, int(q[:, 1].min()) - pad)
        x1 = min(w, int(q[:, 0].max()) + pad + 1)
        y1 = min(h, int(q[:, 1].max()) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        sub = img[y0:y1, x0:x1]
        m = np.zeros(sub.shape, np.uint8)
        cv2.fillPoly(m, [q - [x0, y0]], 1)
        area = float(m.sum())
        if area < 1:
            return None
        if mask is not None:
            sub_mask = mask[y0:y1, x0:x1]
            if (m & (sub_mask > 0)).sum() < 0.9 * area:
                return None                              # mostly outside the lens circle
        ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & (m == 0)
        inside = sub[m > 0]
        return Candidate(corners=corners.astype(float), level=NET_LEVEL, area=area, solidity=1.0, fit_px=0.0,
                         mean_in=float(inside.mean()), mean_ring=float(sub[ring].mean()) if ring.any() else 0.0,
                         sat=float((inside >= 250).mean()))

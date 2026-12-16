"""Direct 4-corner keypoint detector (CornerNet) on CPU via OpenCV DNN.

Replaces the full-res segmentation + fit_quad fine pass with a fixed 256x256
MobileNetV3-Small heatmap regressor that predicts:
  1. 4 ordered display corners (sub-pixel via 2D spatial soft-argmax / DSNT)
  2. A presence logit rejecting non-phone regions (TVs, frames, face-down phone)

Because corners are regressed directly from global context rather than fitted to a
binary mask contour, fingers covering edges or corners do not break detection, and
the fixed 256x256 input keeps Frame CPU latency constant (~5-6 ms per camera).
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from .detect import Candidate, clockwise, find_edges
from .screen_net import NET_LEVEL, ScreenNet, refine_quad

CROP_SIZE = 256
DEFAULT_CORNER_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'corners.onnx',
)


def _square_crop_box(x0: float, y0: float, x1: float, y1: float, img_w: int, img_h: int,
                     margin: float = 1.65) -> tuple[int, int, int]:
    """Square crop (cx0, cy0, side) centered on [x0,y0,x1,y1] with margin."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    side = int(round(max(x1 - x0, y1 - y0) * margin))
    side = max(64, min(side, max(img_w, img_h)))
    sx0 = int(round(cx - side * 0.5))
    sy0 = int(round(cy - side * 0.5))
    return sx0, sy0, side


def extract_square_crop(img: np.ndarray, sx0: int, sy0: int, side: int, out_size: int = CROP_SIZE) -> np.ndarray:
    """Extract a (side x side) square starting at (sx0, sy0) with zero-padding and resize to out_size."""
    h, w = img.shape[:2]
    x0, y0 = max(0, sx0), max(0, sy0)
    x1, y1 = min(w, sx0 + side), min(h, sy0 + side)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((out_size, out_size), dtype=np.uint8)
    patch = img[y0:y1, x0:x1]
    top, left = y0 - sy0, x0 - sx0
    bot, right = (sy0 + side) - y1, (sx0 + side) - x1
    if top > 0 or bot > 0 or left > 0 or right > 0:
        patch = cv2.copyMakeBorder(patch, top, bot, left, right, cv2.BORDER_CONSTANT, value=0)
    if patch.shape[0] != out_size or patch.shape[1] != out_size:
        interp = cv2.INTER_AREA if patch.shape[0] > out_size else cv2.INTER_LINEAR
        patch = cv2.resize(patch, (out_size, out_size), interpolation=interp)
    return patch


def dsnt_numpy(heatmaps: np.ndarray) -> np.ndarray:
    """2D spatial soft-argmax on (4, H, W) logits -> (4, 2) normalized [0, 1] (x, y) coords."""
    k, h, w = heatmaps.shape
    flat = heatmaps.reshape(k, -1).astype(np.float64)
    flat = flat - flat.max(axis=1, keepdims=True)
    probs = np.exp(flat)
    probs /= probs.sum(axis=1, keepdims=True)
    probs = probs.reshape(k, h, w)
    xs = (np.arange(w, dtype=np.float64) + 0.5) / w
    ys = (np.arange(h, dtype=np.float64) + 0.5) / h
    cx = (probs.sum(axis=1) * xs[None, :]).sum(axis=1)
    cy = (probs.sum(axis=2) * ys[None, :]).sum(axis=1)
    return np.stack([cx, cy], axis=1)


def decode_4peaks_numpy(logit_1ch: np.ndarray, min_peak: float = 0.15, min_dist: float = 4.0) -> Optional[np.ndarray]:
    """Decode a 1-channel 4-peak corner heatmap (H, W) logits -> (4, 2) normalized [0, 1] coords.

    Completely 360-degree rotation-invariant (no 180-degree channel branch cut). Uses 3x3 NMS
    followed by a 5x5 local weighted centroid around each of the top-4 peaks for sub-pixel accuracy.
    """
    h, w = logit_1ch.shape
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit_1ch.astype(np.float32), -20.0, 20.0)))
    dil = cv2.dilate(prob, np.ones((3, 3), dtype=np.uint8))
    is_max = (prob == dil) & (prob >= min_peak)
    ys, xs = np.nonzero(is_max)
    if len(xs) < 4:
        return None
    vals = prob[ys, xs]
    order = np.argsort(-vals)
    picked: list[tuple[int, int]] = []
    min_d2 = float(min_dist * min_dist)
    for idx in order:
        py, px = int(ys[idx]), int(xs[idx])
        if all((py - qy) ** 2 + (px - qx) ** 2 >= min_d2 for qy, qx in picked):
            picked.append((py, px))
            if len(picked) == 4:
                break
    if len(picked) < 4:
        return None
    coords = np.empty((4, 2), dtype=np.float64)
    for i, (py, px) in enumerate(picked):
        y0, y1 = max(0, py - 2), min(h, py + 3)
        x0, x1 = max(0, px - 2), min(w, px + 3)
        patch = prob[y0:y1, x0:x1].astype(np.float64)
        # Sharpen slightly to suppress background floor in the 5x5 window
        w_p = patch * patch
        s = float(w_p.sum())
        if s <= 1e-12:
            coords[i] = [(px + 0.5) / w, (py + 0.5) / h]
        else:
            gy, gx = np.mgrid[y0:y1, x0:x1]
            coords[i, 0] = float((w_p * (gx + 0.5)).sum() / s) / w
            coords[i, 1] = float((w_p * (gy + 0.5)).sum() / s) / h
    return clockwise(coords)


class CornerNet:
    """Fixed 256x256 4-corner regressor (OpenCV DNN ONNX)."""

    def __init__(self, path: str = DEFAULT_CORNER_MODEL, min_conf: float = 0.85):
        self.path = path
        self.net = cv2.dnn.readNetFromONNX(path)
        self.out_names = self.net.getUnconnectedOutLayersNames()
        self.min_conf = float(min_conf)

    def clone(self) -> 'CornerNet':
        return CornerNet(self.path, min_conf=self.min_conf)

    def predict_crop(self, crop_u8: np.ndarray) -> tuple[Optional[np.ndarray], float]:
        """Run on a 256x256 uint8 crop -> (corners_norm (4,2) in [0,1] or None, presence_prob)."""
        x = crop_u8.astype(np.float32)[None, None] / 255.0 - 0.5
        self.net.setInput(x)
        outs = self.net.forward(self.out_names)
        hm = None
        pres = None
        for o in outs:
            if o.ndim == 4:
                hm = o[0]
            else:
                pres = float(o.ravel()[0])
        if hm is None or pres is None:
            raise RuntimeError(f'unexpected CornerNet outputs: {[o.shape for o in outs]}')
        prob = float(1.0 / (1.0 + np.exp(-np.clip(pres, -30.0, 30.0))))
        if hm.shape[0] == 1:
            coords = decode_4peaks_numpy(hm[0])
            if coords is None:
                return None, 0.0
            return coords, prob
        coords = dsnt_numpy(hm)
        return coords, prob

    def predict_in_box(self, img: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                       margin: float = 1.65) -> tuple[Optional[np.ndarray], float]:
        """Crop around [x0,y0,x1,y1], predict 4 corners in full-image pixel coordinates."""
        h, w = img.shape[:2]
        sx0, sy0, side = _square_crop_box(x0, y0, x1, y1, w, h, margin=margin)
        crop = extract_square_crop(img, sx0, sy0, side, CROP_SIZE)
        coords_norm, prob = self.predict_crop(crop)
        if coords_norm is None or prob < self.min_conf:
            return None, prob
        corners = coords_norm * side + np.array([sx0, sy0], dtype=np.float64)
        return clockwise(corners), prob


def _same_screen(a: np.ndarray, b: np.ndarray) -> bool:
    """Two quads (4, 2) on the same screen: centres within a quarter of a's size, areas 0.6-1.6x."""
    size = float(np.linalg.norm(a.max(axis=0) - a.min(axis=0)))
    area_a = abs(cv2.contourArea(a.astype(np.float32)))
    area_b = abs(cv2.contourArea(b.astype(np.float32)))
    if size <= 0 or area_a <= 0:
        return False
    return (float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))) < 0.25 * size
            and 0.6 < area_b / area_a < 1.6)


class HybridScreenNet:
    """Drop-in replacement for ScreenNet: coarse v4 proposal + CornerNet 4-corner refinement.

    - When tracking with a tight ROI (`roi` given): runs CornerNet directly on the ROI
      (1 forward pass, ~5-6 ms, skipping coarse segmentation altogether!).
    - When searching the whole frame (`roi is None`): runs coarse v4 (`scale=0.25`, ~5 ms)
      to propose bounding boxes (merging nearby blobs so fingers splitting the screen still
      produce one box), then refines each box with CornerNet.
    """

    def __init__(
        self,
        coarse_path: str,
        corner_path: str = DEFAULT_CORNER_MODEL,
        coarse_thresh: float = 0.5,
        min_area: float = 250.0,
        min_conf: float = 0.95,
        cascade: bool = True,
        whole_image_fallback: bool = False,
        corners_when_unlit: bool = False,
        edges: str = 'all4',
        blob_corners: bool = False,
    ):
        self.coarse_path = coarse_path
        self.corner_path = corner_path
        self.coarse = ScreenNet(coarse_path, threshold=coarse_thresh, min_area=min_area, edges=edges)
        self.edges = edges
        self.corners = CornerNet(corner_path, min_conf=min_conf)
        self.min_area = float(min_area)
        self.cascade = bool(cascade)
        self.whole_image_fallback = bool(whole_image_fallback)
        self.corners_when_unlit = bool(corners_when_unlit)
        self.blob_corners = bool(blob_corners)

    def clone(self) -> 'HybridScreenNet':
        return HybridScreenNet(
            self.coarse_path,
            self.corner_path,
            coarse_thresh=self.coarse.threshold,
            min_area=self.min_area,
            min_conf=self.corners.min_conf,
            cascade=self.cascade,
            whole_image_fallback=self.whole_image_fallback,
            corners_when_unlit=self.corners_when_unlit,
            edges=self.edges,
            blob_corners=self.blob_corners,
        )

    accepts_pred_box = True

    def candidates(
        self,
        img: np.ndarray,
        mask: Optional[np.ndarray] = None,
        roi=None,
        coarse: float = 0.25,
        refine: bool = True,
        pred_box=None,
    ) -> list[Candidate]:
        # Cascade mode: try sharp segmentation + fit_quad first (1.1 px accuracy on clean screens),
        # and fall back to CornerNet only when fingers/occlusions break mask fitting.
        if roi is not None or pred_box is not None:
            if self.cascade and roi is not None:
                seg_cands = self.coarse.candidates(img, mask=mask, roi=roi, coarse=coarse, refine=refine)
                if seg_cands:
                    return self._sharpen(seg_cands, img, mask)
            box = pred_box if pred_box is not None else roi
            margin = 1.65 if pred_box is not None else 1.15
            x0, y0, x1, y1 = (float(v) for v in box)
            if x1 - x0 >= 16 and y1 - y0 >= 16:
                q, _ = self.corners.predict_in_box(img, x0, y0, x1, y1, margin=margin)
                if q is not None:
                    # One recenter pass if crop was off-centre or oversized (e.g. palm hint)
                    qx0, qy0 = q.min(axis=0)
                    qx1, qy1 = q.max(axis=0)
                    q_span = max(float(qx1 - qx0), float(qy1 - qy0), 16.0)
                    b_span = max(float(x1 - x0), float(y1 - y0), 16.0)
                    bcx, bcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    qcx, qcy = 0.5 * (qx0 + qx1), 0.5 * (qy0 + qy1)
                    if abs(qcx - bcx) > 0.15 * b_span or abs(qcy - bcy) > 0.15 * b_span or q_span < 0.55 * b_span:
                        q2, _ = self.corners.predict_in_box(img, qx0, qy0, qx1, qy1, margin=1.65)
                        if q2 is not None:
                            q = q2
                    return self._finish([q], img, mask, refine, self.edges, 'corner')
            return []

        # Whole-image pass: run v4 once at coarse scale (1/4, ~5 ms)
        p = self.coarse.prob(img, coarse)
        if self.cascade:
            # First try sharp full-res segmentation quads on any coarse quad
            seg_found = []
            for q, _, _, _, _ in self.coarse._quads(p, self.min_area * coarse * coarse):
                c = q / coarse
                lo = np.maximum(np.floor(c.min(axis=0) - 24).astype(int), 0)
                hi = np.minimum(np.ceil(c.max(axis=0) + 24).astype(int), [img.shape[1], img.shape[0]])
                fine = self.coarse._quads(self.coarse.prob(img[lo[1]:hi[1], lo[0]:hi[0]]), self.min_area)
                seg_found.append(max(fine, key=lambda f: f[2])[0] + lo if fine else c)
            if seg_found:
                seg_cands = self._finish(seg_found, img, mask, refine, self.edges, 'mask')
                if seg_cands:
                    return self._sharpen(seg_cands, img, mask)
            if self.blob_corners:
                found = self._blob_quads(p, img, coarse)
                if found:
                    return self._finish(found, img, mask, refine, self.edges, 'corner')

        if not self.whole_image_fallback:
            return []

        # Optional fallback on whole image: morphological close merges screen halves split by a thumb
        bw = (p >= self.coarse.threshold).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_c = self.min_area * coarse * coarse * 0.5
        boxes: list[tuple[float, float, float, float]] = []
        for ct in cs:
            if cv2.contourArea(ct) < min_c:
                continue
            bx, by, bw_px, bh_px = cv2.boundingRect(ct)
            boxes.append((bx / coarse, by / coarse, (bx + bw_px) / coarse, (by + bh_px) / coarse))

        found = []
        for x0, y0, x1, y1 in boxes:
            q, _ = self.corners.predict_in_box(img, x0, y0, x1, y1, margin=1.65)
            if q is not None:
                found.append(q)
        return self._finish(found, img, mask, refine, self.edges, 'corner')

    def _blob_quads(self, p: np.ndarray, img: np.ndarray, coarse: float) -> list[np.ndarray]:
        """CornerNet's quad for each patch of the coarse mask, as a fallback when the
        segmentation gave no candidate in the whole image (all or nothing): at
        quarter size a dark-mode phone is a 15 x 35 px blob whose outline fit_quad rejects
        (16 of 40 held-out views of the 2026-12-15 still-desk take got a quad although the
        mask covered the phone in all 40, docs/network.md). Kept only when CornerNet is
        confident (min_conf) and its quad's centre lies in the patch's box."""
        bw = (p >= self.coarse.threshold).astype(np.uint8)
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for ct in cs:
            if cv2.contourArea(ct) < self.min_area * coarse * coarse:
                continue
            bx, by, bw_px, bh_px = cv2.boundingRect(ct)
            x0, y0, x1, y1 = bx / coarse, by / coarse, (bx + bw_px) / coarse, (by + bh_px) / coarse
            q, _ = self.corners.predict_in_box(img, x0, y0, x1, y1, margin=1.65)
            if q is None:
                continue
            (qx0, qy0), (qx1, qy1) = q.min(axis=0), q.max(axis=0)
            q2, _ = self.corners.predict_in_box(img, qx0, qy0, qx1, qy1, margin=1.65)   # recentred
            if q2 is not None:
                q = q2
            cx, cy = q.mean(axis=0)
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                out.append(q)
        return out

    def _sharpen(self, cands: list[Candidate], img: np.ndarray, mask: Optional[np.ndarray]) -> list[Candidate]:
        """Corners from CornerNet for segmentation candidates whose screen edges can't be
        found (find_edges: a dark app, glare, fingers on a side): there the corners are the
        mask outline's, several px off, and stereo poses of a dark-mode phone failed max_rms
        (5-60 mrad, 2026-12-15 takes dark-content and twohands-light). Lit screens keep
        their edge-refined corners (about 1 px). CornerNet's quad replaces the mask's only
        when it is confident and lies on the same screen (centre within a quarter of its
        size, area within 0.6-1.6x). Off by default: on the bench it posed more sets (2777 vs
        2451) but scored worse (19.95 vs 17.65, real-content 24.3 vs 19.3% miss, +10 ms), and
        on the dark-mode takes it only lifted v6 from 0 to 9% posed (docs/network.md)."""
        if not self.corners_when_unlit:
            return cands
        out = []
        for c in cands:
            if find_edges(img, c.corners, half=6.0, min_points=10, min_step=40.0) is None:
                (x0, y0), (x1, y1) = c.corners.min(axis=0), c.corners.max(axis=0)
                q, _ = self.corners.predict_in_box(img, x0, y0, x1, y1, margin=1.65)
                if q is not None and _same_screen(c.corners, q):
                    cand = ScreenNet._candidate(img, q, mask)
                    if cand is not None:
                        c = cand
            out.append(c)
        return out

    @staticmethod
    def _finish(quads: list[np.ndarray], img: np.ndarray, mask: Optional[np.ndarray], refine: bool,
                edges: str = 'all4', source: str = 'corner') -> list[Candidate]:
        """Candidates from quads, their sides moved onto the screen's edges (refine_quad;
        source: 'mask' for the segmentation network's quads, 'corner' for CornerNet's)."""
        out: list[Candidate] = []
        for corners in quads:
            if refine:
                corners = refine_quad(img, corners, edges, source)
            cand = ScreenNet._candidate(img, corners, mask)
            if cand is not None:
                out.append(cand)
        return out

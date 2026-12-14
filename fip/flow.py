"""Sparse optical-flow bridge for holding display corners across short detector dropouts.

When fingers, dark content, or motion blur cause the detector to miss the phone on a
frame while tracking is active, ``FlowBridge`` tracks textured points on the phone's
outer bezel/body ring (excluding the interior display so scrolling UI content cannot
drag the corners) with forward-backward Lucas-Kanade optical flow inside a tight crop
and fits a RANSAC homography to warp the 4 display corners.

Feature extraction is lazy: ``update()`` only stores a reference to the frame and corners
(zero CPU cost on normal frames where the detector succeeds); ``predict()`` runs KLT only
on dropout frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .detect import Candidate, clockwise

FLOW_LEVEL = -2   # distinct from NET_LEVEL (-1) so _by_net never treats flow as a network detection


@dataclass
class _CamState:
    t_ns: int
    img: np.ndarray
    corners: np.ndarray        # (4, 2) float64
    pts: Optional[np.ndarray] = None  # lazily seeded (N, 1, 2) float32 in full-image coords


class FlowBridge:
    """Per-camera bezel-ring KLT + RANSAC homography bridge across short detector dropouts."""

    def __init__(
        self,
        max_streak: int = 8,
        max_gap_ns: int = 200_000_000,
        fb_thresh_px: float = 1.5,
        ransac_px: float = 2.5,
        min_inliers: int = 6,
        max_pts: int = 48,
        crop_pad_px: int = 48,
    ):
        self.max_streak = int(max_streak)
        self.max_gap_ns = int(max_gap_ns)
        self.fb_thresh_px = float(fb_thresh_px)
        self.ransac_px = float(ransac_px)
        self.min_inliers = int(min_inliers)
        self.max_pts = int(max_pts)
        self.crop_pad_px = int(crop_pad_px)
        self._cams: dict[str, _CamState] = {}
        self.streak: int = 0

    def reset(self) -> None:
        self._cams.clear()
        self.streak = 0

    def update(self, t_ns: int, images: dict[str, np.ndarray], corners_by_cam: dict[str, np.ndarray],
               is_flow: bool = False) -> None:
        """Record the latest trusted frame and 2D screen corners per camera (O(1), lazy seeding)."""
        t_ns = int(t_ns)
        self.streak = (self.streak + 1) if is_flow else 0
        # Prune stale cameras rather than wiping the other camera after a mono step
        for k in list(self._cams.keys()):
            if t_ns - self._cams[k].t_ns > self.max_gap_ns:
                del self._cams[k]
        for k, q in corners_by_cam.items():
            img = images.get(k)
            if img is None:
                continue
            q64 = np.asarray(q, dtype=np.float64).reshape(4, 2)
            self._cams[k] = _CamState(t_ns=t_ns, img=img, corners=q64, pts=None)

    def _crop_bounds(self, img_shape: tuple[int, int], corners: np.ndarray) -> tuple[int, int, int, int]:
        h, w = img_shape[:2]
        center = corners.mean(axis=0)
        outer = center + (corners - center) * 1.16
        pad = self.crop_pad_px
        x0 = max(0, int(np.floor(outer[:, 0].min())) - pad)
        y0 = max(0, int(np.floor(outer[:, 1].min())) - pad)
        x1 = min(w, int(np.ceil(outer[:, 0].max())) + pad)
        y1 = min(h, int(np.ceil(outer[:, 1].max())) + pad)
        return x0, y0, x1, y1

    def _seed_bezel_points(self, sub_img: np.ndarray, corners_local: np.ndarray) -> Optional[np.ndarray]:
        """Seed KLT points ONLY on the bezel/body ring around the display (excluding interior UI)."""
        sh, sw = sub_img.shape[:2]
        if sh < 16 or sw < 16:
            return None
        mask = np.zeros((sh, sw), dtype=np.uint8)
        center = corners_local.mean(axis=0)
        outer = center + (corners_local - center) * 1.18
        inner = center + (corners_local - center) * 0.96
        cv2.fillPoly(mask, [np.round(outer).astype(np.int32)], 255)
        cv2.fillPoly(mask, [np.round(inner).astype(np.int32)], 0)
        return cv2.goodFeaturesToTrack(
            sub_img,
            maxCorners=self.max_pts,
            qualityLevel=0.01,
            minDistance=4,
            mask=mask,
            blockSize=5,
        )

    def predict(
        self,
        t_ns: int,
        images: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
    ) -> dict[str, list[Candidate]]:
        """Warp the previous screen corners into the new images via cropped bezel-ring LK + RANSAC."""
        if not self._cams or self.streak >= self.max_streak:
            return {}

        lk_kw = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        out: dict[str, list[Candidate]] = {}
        t_ns = int(t_ns)
        for k, st in self._cams.items():
            dt = t_ns - st.t_ns
            if dt <= 0 or dt > self.max_gap_ns:
                continue
            nxt = images.get(k)
            if nxt is None or nxt.shape != st.img.shape:
                continue

            x0, y0, x1, y1 = self._crop_bounds(st.img.shape, st.corners)
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            sub_prev = st.img[y0:y1, x0:x1]
            sub_next = nxt[y0:y1, x0:x1]
            off = np.array([x0, y0], dtype=np.float32)

            if st.pts is None:
                pts_local = self._seed_bezel_points(sub_prev, st.corners - off)
                if pts_local is None or len(pts_local) < self.min_inliers:
                    continue
                st.pts = pts_local + off.reshape(1, 1, 2)
            else:
                pts_local = st.pts - off.reshape(1, 1, 2)

            p1, st1, _ = cv2.calcOpticalFlowPyrLK(sub_prev, sub_next, pts_local, None, **lk_kw)
            if p1 is None or st1 is None:
                continue
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(sub_next, sub_prev, p1, None, **lk_kw)
            if p0_back is None or st2 is None:
                continue

            good = (st1.ravel() == 1) & (st2.ravel() == 1)
            fb_err = np.linalg.norm((pts_local - p0_back).reshape(-1, 2), axis=1)
            good &= fb_err <= self.fb_thresh_px
            if int(good.sum()) < self.min_inliers:
                continue

            src_pts = pts_local[good].reshape(-1, 2) + off
            dst_pts = p1[good].reshape(-1, 2) + off
            A, inliers = cv2.estimateAffinePartial2D(
                src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px,
            )
            if A is None or inliers is None or int(inliers.sum()) < self.min_inliers:
                continue

            warped = (st.corners @ A[:, :2].T) + A[:, 2]
            warped = clockwise(warped.astype(np.float64))
            cand = self._make_candidate(nxt, warped, masks.get(k))
            if cand is not None:
                out[k] = [cand]
        return out

    @staticmethod
    def _make_candidate(img: np.ndarray, corners: np.ndarray, mask: Optional[np.ndarray]) -> Optional[Candidate]:
        h, w = img.shape[:2]
        if (corners < -10).any() or (corners[:, 0] > w + 10).any() or (corners[:, 1] > h + 10).any():
            return None
        q = np.round(corners).astype(np.int32)
        if not cv2.isContourConvex(q):
            return None
        area = float(cv2.contourArea(q))
        if area < 250.0:
            return None
        if mask is not None:
            x0 = max(0, int(q[:, 0].min()))
            y0 = max(0, int(q[:, 1].min()))
            x1 = min(w, int(q[:, 0].max()) + 1)
            y1 = min(h, int(q[:, 1].max()) + 1)
            if x1 <= x0 or y1 <= y0:
                return None
            m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(m, [q - [x0, y0]], 1)
            msum = m.sum()
            if msum == 0 or (m & (mask[y0:y1, x0:x1] > 0)).sum() < 0.85 * msum:
                return None
        return Candidate(
            corners=corners.astype(float),
            level=FLOW_LEVEL,
            area=area,
            solidity=1.0,
            fit_px=0.0,
            mean_in=0.0,
            mean_ring=0.0,
            sat=0.0,
        )

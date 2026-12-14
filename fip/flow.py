"""Sparse optical-flow bridge for holding display corners across detector dropouts.

When fingers, dark content, or motion blur cause the detector to miss the phone on a
frame while tracking is active, ``FlowBridge`` tracks textured points inside/along the
display from the previous camera image with forward-backward Lucas-Kanade optical flow
and fits a RANSAC homography to warp the 4 display corners. Points covered by a moving
finger disagree with the rigid screen motion and are rejected as RANSAC outliers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .detect import Candidate, clockwise
from .screen_net import NET_LEVEL


@dataclass
class _CamState:
    img: np.ndarray
    corners: np.ndarray        # (4, 2) float64
    pts: np.ndarray            # (N, 1, 2) float32


class FlowBridge:
    """Per-camera KLT + RANSAC homography bridge across short detector dropouts."""

    def __init__(
        self,
        max_streak: int = 8,
        max_gap_ns: int = 200_000_000,
        fb_thresh_px: float = 1.5,
        ransac_px: float = 2.5,
        min_inliers: int = 6,
        max_pts: int = 48,
    ):
        self.max_streak = int(max_streak)
        self.max_gap_ns = int(max_gap_ns)
        self.fb_thresh_px = float(fb_thresh_px)
        self.ransac_px = float(ransac_px)
        self.min_inliers = int(min_inliers)
        self.max_pts = int(max_pts)
        self._cams: dict[str, _CamState] = {}
        self._t_ns: int = 0
        self.streak: int = 0

    def reset(self) -> None:
        self._cams.clear()
        self._t_ns = 0
        self.streak = 0

    def update(self, t_ns: int, images: dict[str, np.ndarray], corners_by_cam: dict[str, np.ndarray],
               is_flow: bool = False) -> None:
        """Record the latest trusted frame and 2D screen corners per camera."""
        self._t_ns = int(t_ns)
        self.streak = (self.streak + 1) if is_flow else 0
        self._cams.clear()
        for k, q in corners_by_cam.items():
            img = images.get(k)
            if img is None:
                continue
            q64 = np.asarray(q, dtype=np.float64).reshape(4, 2)
            pts = self._seed_points(img, q64)
            if pts is not None and len(pts) >= self.min_inliers:
                self._cams[k] = _CamState(img=img, corners=q64, pts=pts)

    def _seed_points(self, img: np.ndarray, corners: np.ndarray) -> Optional[np.ndarray]:
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        # Slightly expand the quad so the high-contrast display bezel edges are included
        center = corners.mean(axis=0)
        expanded = center + (corners - center) * 1.06
        cv2.fillPoly(mask, [np.round(expanded).astype(np.int32)], 255)
        pts = cv2.goodFeaturesToTrack(
            img,
            maxCorners=self.max_pts,
            qualityLevel=0.015,
            minDistance=6,
            mask=mask,
            blockSize=5,
        )
        return pts

    def predict(
        self,
        t_ns: int,
        images: dict[str, np.ndarray],
        masks: dict[str, np.ndarray],
    ) -> dict[str, list[Candidate]]:
        """Warp the previous screen corners into the new images via forward-backward LK + RANSAC."""
        if not self._cams or self.streak >= self.max_streak:
            return {}
        dt = int(t_ns) - self._t_ns
        if dt <= 0 or dt > self.max_gap_ns:
            return {}

        lk_kw = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        out: dict[str, list[Candidate]] = {}
        for k, st in self._cams.items():
            nxt = images.get(k)
            if nxt is None or nxt.shape != st.img.shape:
                continue
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(st.img, nxt, st.pts, None, **lk_kw)
            if p1 is None or st1 is None:
                continue
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(nxt, st.img, p1, None, **lk_kw)
            if p0_back is None or st2 is None:
                continue

            good = (st1.ravel() == 1) & (st2.ravel() == 1)
            fb_err = np.linalg.norm((st.pts - p0_back).reshape(-1, 2), axis=1)
            good &= fb_err <= self.fb_thresh_px
            if int(good.sum()) < self.min_inliers:
                continue

            src_pts = st.pts[good].reshape(-1, 2)
            dst_pts = p1[good].reshape(-1, 2)
            H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_px)
            if H is None or inliers is None or int(inliers.sum()) < self.min_inliers:
                continue

            warped = cv2.perspectiveTransform(st.corners.reshape(1, 4, 2).astype(np.float32), H)[0]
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
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [q], 1)
            if m.sum() == 0 or (m & (mask > 0)).sum() < 0.85 * m.sum():
                return None
        return Candidate(
            corners=corners.astype(float),
            level=NET_LEVEL,
            area=area,
            solidity=1.0,
            fit_px=0.0,
            mean_in=0.0,
            mean_ring=0.0,
            sat=0.0,
        )

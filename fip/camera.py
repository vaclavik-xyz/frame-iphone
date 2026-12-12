"""A calibrated camera: Kannala-Brandt (KB4, OpenCV fisheye) intrinsics and its pose on the head.

Frames, following Frametop's calibration file (FHCALIB1) and OpenVR:

- Head frame: OpenVR's HMD frame, +x right, +y up, -z forward, metres.
- Camera frame: +z along the optical axis, +x right in the image, +y down.
- ``head_from_cam`` (4x4) maps camera-frame points into the head frame: its rotation's
  columns are the camera axes in the head frame, its translation the camera centre.
- Pixel centres are at integer coordinates.

The projection follows Frametop's ``hands/tools/calib.py`` (MIT, Copyright (c) 2026
DeeJanuz); see THIRD_PARTY.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Camera:
    name: str                    # calibration name: slam_left, slam_right, upper_left, upper_right
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: np.ndarray                # k1..k4
    head_from_cam: np.ndarray    # 4x4
    _R: np.ndarray = field(init=False, repr=False)
    _o: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.k = np.asarray(self.k, float).reshape(4)
        self.head_from_cam = np.asarray(self.head_from_cam, float)
        self._R = self.head_from_cam[:3, :3]
        self._o = self.head_from_cam[:3, 3]

    @property
    def R(self) -> np.ndarray:
        """Camera axes in the head frame (columns)."""
        return self._R

    @property
    def origin(self) -> np.ndarray:
        """Camera centre in the head frame, metres."""
        return self._o

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def _theta_d(self, theta):
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def project_cam(self, p: np.ndarray) -> np.ndarray:
        """Camera-frame points (N,3) -> pixels (N,2)."""
        p = np.atleast_2d(np.asarray(p, float))
        r = np.hypot(p[:, 0], p[:, 1])
        theta = np.arctan2(r, p[:, 2])
        s = np.where(r > 1e-12, self._theta_d(theta) / np.maximum(r, 1e-12), 0.0)
        return np.stack([self.fx * p[:, 0] * s + self.cx, self.fy * p[:, 1] * s + self.cy], axis=1)

    def unproject(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> unit rays (N,3) in the camera frame."""
        uv = np.atleast_2d(np.asarray(uv, float))
        mx = (uv[:, 0] - self.cx) / self.fx
        my = (uv[:, 1] - self.cy) / self.fy
        td = np.hypot(mx, my)
        theta = td.copy()
        k1, k2, k3, k4 = self.k
        for _ in range(10):                      # Newton on theta_d(theta) = td
            t2 = theta * theta
            f = self._theta_d(theta) - td
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            theta = np.clip(theta - f / df, 0.0, np.pi)
        s = np.where(td > 1e-12, np.sin(theta) / np.maximum(td, 1e-12), 1.0)
        return np.stack([mx * s, my * s, np.cos(theta)], axis=1)

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> unit rays in the head frame, all from ``origin``."""
        return self.unproject(uv) @ self._R.T

    def project(self, p_head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Head-frame points (N,3) -> pixels (N,2) and depth along the optical axis (N,)."""
        p = (np.atleast_2d(np.asarray(p_head, float)) - self._o) @ self._R
        return self.project_cam(p), p[:, 2]

    def lens_mask(self, max_deg: float = 85.0) -> np.ndarray:
        """uint8 mask (255 inside) of pixels within max_deg of the optical axis."""
        v, u = np.mgrid[0:self.height, 0:self.width]
        uv = np.stack([u.ravel(), v.ravel()], axis=1).astype(float)
        ang = np.degrees(np.arccos(np.clip(self.unproject(uv)[:, 2], -1, 1)))
        return (ang.reshape(self.height, self.width) <= max_deg).astype(np.uint8) * 255

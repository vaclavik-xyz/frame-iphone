"""Smoothing and short-term prediction of the phone's world pose.

One Euro filter (Casiez et al., 2012) on the position, and the same adaptive rule on the
rotation (slerp towards each new pose by the filter's alpha, the cutoff driven by the
angular speed). At rest it smooths hard (a still phone's stereo poses scatter about 1 mm,
docs/detection.md); when the phone moves fast it hardly smooths, so it doesn't lag.

``predict(t)`` extrapolates the filtered pose to time t with the filtered velocities, for
drawing at display time rather than at the cameras' capture time (capped by ``max_ahead``).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .geom import log_rot, rodrigues


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class PoseFilter:
    def __init__(self, min_cutoff=1.0, beta=10.0, rot_min_cutoff=1.0, rot_beta=2.0, d_cutoff=2.0,
                 max_ahead=0.08, reset_after=0.5):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.rot_min_cutoff, self.rot_beta = rot_min_cutoff, rot_beta
        self.d_cutoff, self.max_ahead, self.reset_after = d_cutoff, max_ahead, reset_after
        self.t: Optional[float] = None
        self.M: Optional[np.ndarray] = None       # filtered 4x4
        self.v = np.zeros(3)                      # filtered linear velocity, m/s
        self.w = np.zeros(3)                      # filtered angular velocity (world), rad/s

    def reset(self):
        self.t, self.M = None, None
        self.v[:] = 0
        self.w[:] = 0

    def update(self, t: float, M: np.ndarray) -> np.ndarray:
        """t in seconds; M a 4x4 world pose. Returns the filtered pose."""
        if self.M is None or t - self.t > self.reset_after or t <= self.t:
            self.t, self.M = t, M.copy()
            self.v[:] = 0
            self.w[:] = 0
            return self.M.copy()
        dt = t - self.t
        p_prev, R_prev = self.M[:3, 3], self.M[:3, :3]
        # position
        v_raw = (M[:3, 3] - p_prev) / dt
        self.v += _alpha(self.d_cutoff, dt) * (v_raw - self.v)
        a = _alpha(self.min_cutoff + self.beta * np.linalg.norm(self.v), dt)
        p = p_prev + a * (M[:3, 3] - p_prev)
        # rotation
        dr = log_rot(M[:3, :3] @ R_prev.T)            # world-frame rotation from old to new
        self.w += _alpha(self.d_cutoff, dt) * (dr / dt - self.w)
        ar = _alpha(self.rot_min_cutoff + self.rot_beta * np.linalg.norm(self.w), dt)
        R = rodrigues(ar * dr) @ R_prev
        self.t = t
        self.M = np.eye(4)
        self.M[:3, :3], self.M[:3, 3] = R, p
        return self.M.copy()

    def predict(self, t: float) -> Optional[np.ndarray]:
        if self.M is None:
            return None
        ahead = float(np.clip(t - self.t, 0.0, self.max_ahead))
        M = self.M.copy()
        M[:3, 3] += self.v * ahead
        M[:3, :3] = rodrigues(self.w * ahead) @ M[:3, :3]
        return M

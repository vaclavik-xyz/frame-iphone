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
    def __init__(self, min_cutoff=1.0, beta=15.0, rot_min_cutoff=0.8, rot_beta=4.0, d_cutoff=2.0,
                 max_ahead=0.15, reset_after=0.5, depth_scale=0.6, predict_deadband_mps=0.030,
                 rot_deadband_rps=0.06):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.rot_min_cutoff, self.rot_beta = rot_min_cutoff, rot_beta
        self.d_cutoff, self.max_ahead, self.reset_after = d_cutoff, max_ahead, reset_after
        self.depth_scale = float(depth_scale)
        self.predict_deadband_mps = float(predict_deadband_mps)
        self.rot_deadband_rps = float(rot_deadband_rps)
        self.t: Optional[float] = None
        self.M: Optional[np.ndarray] = None       # filtered 4x4
        self._raw: Optional[np.ndarray] = None    # previous raw 4x4 (unbiased velocity)
        self.v = np.zeros(3)                      # filtered linear velocity, m/s
        self.w = np.zeros(3)                      # filtered angular velocity (world), rad/s

    def reset(self):
        self.t, self.M, self._raw = None, None, None
        self.v[:] = 0
        self.w[:] = 0

    def update(self, t: float, M: np.ndarray) -> np.ndarray:
        """t in seconds; M a 4x4 world pose. Returns the filtered pose."""
        if self.M is None or self._raw is None or t - self.t > self.reset_after or t <= self.t:
            self.t, self.M, self._raw = t, M.copy(), M.copy()
            self.v[:] = 0
            self.w[:] = 0
            return self.M.copy()
        dt = t - self.t
        p_prev, R_prev = self.M[:3, 3], self.M[:3, :3]
        p_raw_prev, R_raw_prev = self._raw[:3, 3], self._raw[:3, :3]
        # position: derivative from raw measurements (unbiased One Euro velocity)
        v_raw = (M[:3, 3] - p_raw_prev) / dt
        self.v += _alpha(self.d_cutoff, dt) * (v_raw - self.v)
        speed = float(np.linalg.norm(self.v))
        a_xy = _alpha(self.min_cutoff + self.beta * speed, dt)
        # depth along the screen normal jitters ~4x more than lateral X/Y; damp it harder at rest
        dp = M[:3, 3] - p_prev
        if 0.0 < self.depth_scale < 1.0:
            normal = R_prev[:, 2]
            dp_n = float(dp @ normal) * normal
            dp_t = dp - dp_n
            a_z = _alpha(self.min_cutoff * self.depth_scale + self.beta * speed, dt)
            p = p_prev + a_xy * dp_t + a_z * dp_n
        else:
            p = p_prev + a_xy * dp
        # rotation: derivative from raw measurements
        dr_raw = log_rot(M[:3, :3] @ R_raw_prev.T)
        self.w += _alpha(self.d_cutoff, dt) * (dr_raw / dt - self.w)
        ar = _alpha(self.rot_min_cutoff + self.rot_beta * np.linalg.norm(self.w), dt)
        dr = log_rot(M[:3, :3] @ R_prev.T)
        R = rodrigues(ar * dr) @ R_prev
        self.t = t
        self._raw = M.copy()
        self.M = np.eye(4)
        self.M[:3, :3], self.M[:3, 3] = R, p
        return self.M.copy()

    def predict(self, t: float) -> Optional[np.ndarray]:
        if self.M is None:
            return None
        ahead = float(np.clip(t - self.t, 0.0, self.max_ahead))
        M = self.M.copy()
        speed = float(np.linalg.norm(self.v))
        if speed > self.predict_deadband_mps:
            scale = min(1.0, (speed - self.predict_deadband_mps) / max(self.predict_deadband_mps, 1e-6))
            M[:3, 3] += self.v * (ahead * scale)
        ang_speed = float(np.linalg.norm(self.w))
        if ang_speed > self.rot_deadband_rps:
            r_scale = min(1.0, (ang_speed - self.rot_deadband_rps) / max(self.rot_deadband_rps, 1e-6))
            M[:3, :3] = rodrigues(self.w * (ahead * r_scale)) @ M[:3, :3]
        return M

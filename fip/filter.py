"""Smoothing and short-term prediction of the phone's world pose.

Two filters with the same interface (``update(t, M, kind=...)``, ``predict(t)``, ``reset()``),
picked by name with ``make_filter`` (``fip.live --filter-class``, ``tools/filter_sim.py``):

- ``PoseFilter`` ('oneeuro'): One Euro filter (Casiez et al., 2012) on the position, and the
  same adaptive rule on the rotation (slerp towards each new pose by the filter's alpha, the
  cutoff driven by the angular speed). At rest it smooths hard (a still phone's stereo poses
  scatter about 1 mm, docs/detection.md); when the phone moves fast it hardly smooths, so it
  doesn't lag.
- ``KalmanPoseFilter`` ('kalman'): constant-velocity Kalman filters on the position and on
  the rotation (small-angle error state), each pose weighted by its noise: anisotropic in
  the screen frame (depth and tilt worse than in-plane position and spin) and by the
  tracker result's kind (a mono pose counts less than a stereo one).

``predict(t)`` extrapolates the filtered pose to time t with the filtered velocities, for
drawing at display time rather than at the cameras' capture time (capped by ``max_ahead``).
With ``blend`` > 0 the jump a new tracker result makes in the drawn pose is spread over the
next ``blend`` seconds of render ticks instead of landing on one (the tracker runs at about
30 Hz, the display at 90 Hz: unblended, every third frame steps).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .geom import log_rot, rodrigues


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _Blend:
    """Spreads the step a filter update makes in the drawn pose over the next ``seconds``.

    ``predict`` reports each pose it hands out; ``update`` then measures how far the new
    estimate moved the pose drawn at that time and keeps the difference as an offset, faded
    out linearly from that time over ``seconds``."""

    def __init__(self, seconds: float):
        self.seconds = float(seconds)
        self.reset()

    def reset(self):
        self.drawn = None     # (t, pose) last handed out by predict
        self.off = None       # (t, dp, drot): the jump still being faded out

    def updated(self, t_update: float, extrapolate):
        """After an update at t_update; extrapolate(t) is the new unblended prediction."""
        self.off = None
        if self.seconds <= 0 or self.drawn is None or self.drawn[0] < t_update:
            return
        td, D = self.drawn
        N = extrapolate(td)
        self.off = (td, D[:3, 3] - N[:3, 3], log_rot(D[:3, :3] @ N[:3, :3].T))

    def apply(self, t: float, M: np.ndarray) -> np.ndarray:
        if self.off is not None:
            td, dp, dr = self.off
            k = min(1.0 - (t - td) / self.seconds, 1.0)
            if k > 0:
                M[:3, 3] += k * dp
                M[:3, :3] = rodrigues(k * dr) @ M[:3, :3]
        if self.seconds > 0:
            self.drawn = (t, M.copy())
        return M


class PoseFilter:
    def __init__(self, min_cutoff=1.0, beta=15.0, rot_min_cutoff=0.8, rot_beta=4.0, d_cutoff=2.0,
                 max_ahead=0.15, reset_after=0.5, depth_scale=0.6, predict_deadband_mps=0.030,
                 rot_deadband_rps=0.06, blend=0.0):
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
        self._blend = _Blend(blend)

    def reset(self):
        self.t, self.M, self._raw = None, None, None
        self.v[:] = 0
        self.w[:] = 0
        self._blend.reset()

    def update(self, t: float, M: np.ndarray, kind: str = 'stereo') -> np.ndarray:
        """t in seconds; M a 4x4 world pose (kind is not used here). Returns the filtered pose."""
        if self.M is None or self._raw is None or t - self.t > self.reset_after or t <= self.t:
            self.t, self.M, self._raw = t, M.copy(), M.copy()
            self.v[:] = 0
            self.w[:] = 0
            self._blend.reset()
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
        self._blend.updated(t, self._extrapolate)
        return self.M.copy()

    def predict(self, t: float) -> Optional[np.ndarray]:
        if self.M is None:
            return None
        return self._blend.apply(t, self._extrapolate(t))

    def _extrapolate(self, t: float) -> np.ndarray:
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


# --- Kalman --------------------------------------------------------------------------------

# A residual this large between two results is not motion (1350 deg/s or 4.5 m/s at 30 Hz)
# but a flipped or misfit pose: that half of the state starts over from the new pose instead
# of fusing it. Fused, a 180 degree identity flip drove the angular velocity to thousands of
# deg/s and the overlay spun (t14 log, ang_accel=1000).
SNAP_RAD = math.radians(45.0)
SNAP_M = 0.15


class _CV:
    """Constant-velocity Kalman filter of a 3-vector: state (x, v), 6x6 covariance."""

    def __init__(self, x0: np.ndarray, var_x: np.ndarray, var_v: float):
        self.x = np.zeros(6)
        self.x[:3] = x0
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = var_x
        self.P[3:, 3:] = np.eye(3) * var_v

    def predict(self, dt: float, q: float):
        """Advance by dt under white acceleration noise of spectral density q (unit^2 / s^3)."""
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        I3 = np.eye(3)
        Q = np.block([[I3 * dt ** 3 / 3, I3 * dt ** 2 / 2], [I3 * dt ** 2 / 2, I3 * dt]]) * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, r: np.ndarray, Rm: np.ndarray):
        """r: measurement minus predicted x, Rm its 3x3 covariance."""
        K = self.P[:, :3] @ np.linalg.inv(self.P[:3, :3] + Rm)
        self.x = self.x + K @ r
        self.P = self.P - K @ self.P[:3, :]
        self.P = (self.P + self.P.T) / 2

    def speed_sigmas(self) -> float:
        """Mahalanobis length of the velocity estimate: how far it stands out of its noise."""
        v = self.x[3:]
        return math.sqrt(max(float(v @ np.linalg.solve(self.P[3:, 3:], v)), 0.0))


def _screen_cov(R: np.ndarray, s_in: float, s_n: float) -> np.ndarray:
    """World covariance of a sigma s_in along the screen's x and y axes and s_n along its normal."""
    return R @ np.diag([s_in ** 2, s_in ** 2, s_n ** 2]) @ R.T


class KalmanPoseFilter:
    """Constant-velocity Kalman filter on position and rotation, weighting each pose by its noise.

    Position: state (p, v) in the world frame. Rotation: a nominal rotation and the world
    angular velocity, with a small-angle error state (rotation vector, world frame) that is
    fused and folded back into the nominal after each update.

    Measurement noise, in the measured screen frame: ``pos_sigma`` (m) in-plane and
    ``depth_sigma`` along the normal; ``tilt_sigma`` (deg) about the in-plane axes and
    ``spin_sigma`` about the normal. Depth and tilt are worse because the stereo baseline is
    short against the distance. All four are multiplied by ``mono_scale`` for a one-camera
    ('mono') result, whose depth comes from the phone's assumed size. The defaults sit in the
    range of the robust (MAD) residuals of stereo poses against a local fit of their
    neighbours on the t13/t14 pose logs (in-plane 0.3-0.6 mm, depth 0.8-1.7 mm, tilt
    0.5-1.9 deg, spin 0.2-0.4 deg); mono about 2x by the plain std (few mono samples).

    Process noise: white acceleration of ``accel`` (m/s^2/sqrt(Hz)) and ``ang_accel``
    (deg/s^2/sqrt(Hz)), how fast the filter believes a hand-held phone changes its velocity.
    The defaults are low (in one second the velocity may drift by about 0.1 m/s and 30 deg/s):
    they smooth hard and rely on the constant-velocity model to follow a steady move without
    lag. (A process noise raised with the innovations, as a manoeuvre detector, was tried and
    did not pay once the gate and the blend were in: tools/filter_sim.py on t13/t14.)

    ``predict(t)`` extrapolates with the estimated velocities only as far as they stand out
    of their own uncertainty (a still phone's velocity estimate is noise, and extrapolating
    noise is shake): by the Mahalanobis length m of the velocity, nothing for m <= ``gate_v``,
    in full from m >= 2 * ``gate_v`` (``gate_v=0``: always in full).
    """

    def __init__(self, pos_sigma=0.0006, depth_sigma=0.0015, tilt_sigma=1.5, spin_sigma=0.5,
                 mono_scale=2.0, accel=0.1, ang_accel=30.0, gate_v=3.0,
                 max_ahead=0.05, blend=0.033, reset_after=0.5):
        self.pos_sigma, self.depth_sigma = float(pos_sigma), float(depth_sigma)
        self.tilt_sigma, self.spin_sigma = math.radians(tilt_sigma), math.radians(spin_sigma)
        self.mono_scale = float(mono_scale)
        self.q_pos, self.q_rot = float(accel) ** 2, math.radians(ang_accel) ** 2
        self.gate_v = float(gate_v)
        self.max_ahead, self.reset_after = float(max_ahead), float(reset_after)
        self._blend = _Blend(blend)
        self.reset()

    def reset(self):
        self.t: Optional[float] = None
        self.M: Optional[np.ndarray] = None       # filtered 4x4 at self.t
        self._pos: Optional[_CV] = None
        self._rot: Optional[_CV] = None           # x[:3] the error rotation vector, x[3:] omega
        self._R: Optional[np.ndarray] = None      # nominal rotation
        self._blend.reset()

    @property
    def v(self) -> np.ndarray:
        """Filtered linear velocity (world), m/s."""
        return np.zeros(3) if self._pos is None else self._pos.x[3:].copy()

    @property
    def w(self) -> np.ndarray:
        """Filtered angular velocity (world), rad/s."""
        return np.zeros(3) if self._rot is None else self._rot.x[3:].copy()

    def _noise(self, R: np.ndarray, kind: str):
        k = self.mono_scale if kind == 'mono' else 1.0
        return (_screen_cov(R, k * self.pos_sigma, k * self.depth_sigma),
                _screen_cov(R, k * self.tilt_sigma, k * self.spin_sigma))

    def _start_pos(self, p, cov):
        self._pos = _CV(p, cov, 0.5 ** 2)                       # velocity unknown: 0.5 m/s

    def _start_rot(self, R, cov):
        self._rot = _CV(np.zeros(3), cov, math.radians(90) ** 2)
        self._R = R.copy()

    def update(self, t: float, M: np.ndarray, kind: str = 'stereo') -> np.ndarray:
        """t in seconds; M a 4x4 world pose; kind the tracker result's ('stereo', 'mono').

        Returns the filtered pose at t."""
        Rm = M[:3, :3]
        cov_p, cov_r = self._noise(Rm, kind)
        if self.M is None or t - self.t > self.reset_after or t <= self.t:
            self.reset()
            self._start_pos(M[:3, 3], cov_p)
            self._start_rot(Rm, cov_r)
        else:
            dt = t - self.t
            self._pos.predict(dt, self.q_pos)
            self._rot.predict(dt, self.q_rot)
            r_p = M[:3, 3] - self._pos.x[:3]
            if np.linalg.norm(r_p) > SNAP_M:
                self._start_pos(M[:3, 3], cov_p)
            else:
                self._pos.update(r_p, cov_p)
            R_pred = rodrigues(self._rot.x[:3]) @ self._R        # fold the predicted turn in
            self._rot.x[:3] = 0
            r_r = log_rot(Rm @ R_pred.T)
            if np.linalg.norm(r_r) > SNAP_RAD:
                self._start_rot(Rm, cov_r)
            else:
                self._rot.update(r_r, cov_r)
                self._R = rodrigues(self._rot.x[:3]) @ R_pred
                self._rot.x[:3] = 0
        self.t = t
        self.M = np.eye(4)
        self.M[:3, :3], self.M[:3, 3] = self._R, self._pos.x[:3]
        self._blend.updated(t, self._extrapolate)
        return self.M.copy()

    def _gain(self, cv: _CV) -> float:
        if self.gate_v <= 0:
            return 1.0
        return float(np.clip(cv.speed_sigmas() / self.gate_v - 1.0, 0.0, 1.0))

    def _extrapolate(self, t: float) -> np.ndarray:
        ahead = float(np.clip(t - self.t, 0.0, self.max_ahead))
        M = self.M.copy()
        M[:3, 3] += self._pos.x[3:] * (ahead * self._gain(self._pos))
        M[:3, :3] = rodrigues(self._rot.x[3:] * (ahead * self._gain(self._rot))) @ M[:3, :3]
        return M

    def predict(self, t: float) -> Optional[np.ndarray]:
        if self.M is None:
            return None
        return self._blend.apply(t, self._extrapolate(t))


FILTERS = {'oneeuro': PoseFilter, 'kalman': KalmanPoseFilter}


def make_filter(name: str = 'oneeuro', **params):
    """The pose filter called ``name`` (a FILTERS key), built with ``params``."""
    return FILTERS[name](**params)

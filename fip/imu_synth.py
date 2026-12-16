"""Synthetic phone motion and the IMU readings it would give: for tools/fake_phone.py and
tools/imu_sim.py (no phone needed).

- ``Trajectory``: a smooth world_from_screen pose on a dense time grid, with its rates:
  ``synthetic`` (a hand-like mix of sines) or ``from_poses`` (a live session's tracker
  poses smoothed non-causally: the motion a real hand made, without the tracker's noise).
- ``ImuModel``: noise, bias, rate and the phone clock; ``samples`` reads the trajectory
  into CoreMotion-like rows (rotation rate, gravity, user acceleration, attitude) through
  the conventions of ``fip.imu_frame``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import imu_frame as F
from .geom import log_rot


def _quat_from_mats(Rs: np.ndarray) -> np.ndarray:
    q = np.array([F.quat_xyzw(R) for R in Rs])
    for i in range(1, len(q)):                     # one hemisphere, continuous
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def _mats_from_quat(q: np.ndarray) -> np.ndarray:
    return np.array([F.quat_matrix(x) for x in q])


def _stretches(t, P, q, max_gap, jump_deg=40.0, jump_m=0.05, run=4):
    """Index arrays of the stretches without a time gap over max_gap and without a run of
    ``run`` poses that each jump from the last steady pose (by jump_deg or jump_m)."""
    out, cur, odd = [], [], []
    for i in range(len(t)):
        if cur and t[i] - t[(odd or cur)[-1]] > max_gap:
            out.append(cur)
            cur, odd = [], []
        if not cur:
            cur = [i]
            continue
        k = cur[-1]
        ang = 2 * np.degrees(np.arccos(np.clip(abs(q[i] @ q[k]), -1, 1)))
        if ang > jump_deg or np.linalg.norm(P[i] - P[k]) > jump_m:
            odd.append(i)
            if len(odd) >= run:                       # the jump stays: a new stretch from there
                out.append(cur)
                cur, odd = list(odd), []
            continue
        odd = []
        cur.append(i)
    if cur:
        out.append(cur)
    return [np.array(c) for c in out]


class Trajectory:
    """Pose on a grid of step ``dt`` from ``t0``: positions (N, 3) and rotations (N, 3, 3)
    world_from_screen; ``at`` interpolates, ``rates`` gives body angular velocity (screen
    frame, rad/s) and world acceleration (m/s^2) by finite differences on the grid."""

    def __init__(self, t0: float, dt: float, P: np.ndarray, R: np.ndarray):
        self.t0, self.dt = float(t0), float(dt)
        self.P, self.R = np.asarray(P, float), np.asarray(R, float)
        self.q = _quat_from_mats(self.R)
        n = len(self.P)
        self.t1 = self.t0 + (n - 1) * self.dt
        # body angular velocity between grid points, then at grid points
        w = np.array([log_rot(self.R[i].T @ self.R[i + 1]) / self.dt for i in range(n - 1)])
        self.w = np.vstack([w[:1], (w[1:] + w[:-1]) / 2, w[-1:]])
        a = np.zeros_like(self.P)
        a[1:-1] = (self.P[2:] - 2 * self.P[1:-1] + self.P[:-2]) / self.dt ** 2
        a[0], a[-1] = a[1], a[-2]
        self.a = a

    def _idx(self, t: float):
        x = (t - self.t0) / self.dt
        i = int(np.clip(math.floor(x), 0, len(self.P) - 2))
        return i, float(np.clip(x - i, 0.0, 1.0))

    def at(self, t: float) -> np.ndarray:
        i, f = self._idx(t)
        q = (1 - f) * self.q[i] + f * self.q[i + 1]
        M = np.eye(4)
        M[:3, :3] = F.quat_matrix(q)
        M[:3, 3] = (1 - f) * self.P[i] + f * self.P[i + 1]
        return M

    def mean_rates(self, t: float, h: float):
        """(mean body angular velocity in the screen frame, mean world acceleration) over
        [t, t + h]: what a sensor that low-passes before sampling at 1/h reports (point
        samples of a trajectory with fast wiggles would alias them into the integral). The
        interval starts at the sample's time because fip.fusion holds each sample until the
        next one; when a real sample's time marks another point of its interval, the
        difference is part of the residual time offset (docs/imu.md, "Timing")."""
        a, b = t, t + h
        Ra, Rb = self.at(a)[:3, :3], self.at(b)[:3, :3]
        e = min(self.dt, h / 4)
        va = (self.at(a + e)[:3, 3] - self.at(a - e)[:3, 3]) / (2 * e)
        vb = (self.at(b + e)[:3, 3] - self.at(b - e)[:3, 3]) / (2 * e)
        return log_rot(Ra.T @ Rb) / h, (vb - va) / h

    def rates(self, t: float):
        """(body angular velocity in the screen frame, world acceleration) at t."""
        i, f = self._idx(t)
        return (1 - f) * self.w[i] + f * self.w[i + 1], (1 - f) * self.a[i] + f * self.a[i + 1]

    # -- builders

    @classmethod
    def synthetic(cls, seconds: float, dt: float = 0.001, t0: float = 0.0, seed: int = 0,
                  center=(0.0, 1.1, -0.35), amp_m: float = 0.04, amp_deg: float = 15.0) -> 'Trajectory':
        """A phone held in front of the face, turned and moved by a mix of 0.2-1.5 Hz sines."""
        rng = np.random.default_rng(seed)
        t = np.arange(0.0, seconds + dt / 2, dt)
        P = np.tile(np.asarray(center, float), (len(t), 1))
        W = np.zeros((len(t), 3))
        for k in range(3):
            for _ in range(3):
                f, ph = rng.uniform(0.2, 1.5), rng.uniform(0, 2 * np.pi)
                P[:, k] += amp_m / 3 * np.sin(2 * np.pi * f * t + ph)
                W[:, k] += np.radians(amp_deg) / 3 * np.sin(2 * np.pi * rng.uniform(0.2, 1.5) * t + ph)
        # screen facing the viewer (+z towards +z world), long side up
        R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        from .geom import rodrigues
        R = np.array([rodrigues(w) @ R0 for w in W])
        return cls(t0, dt, P, R)

    @classmethod
    def from_poses(cls, t: np.ndarray, Ms: list, sigma: float = 0.03, dt: float = 0.001,
                   max_gap: float = 0.1, outlier_deg: float = 20.0, outlier_m: float = 0.03) -> list['Trajectory']:
        """Smoothed trajectories over the densely posed stretches of tracker poses (one per
        stretch of at least 1 s with no gap over max_gap): Gaussian-weighted (sigma) line fit
        of the positions, weighted mean of the sign-aligned quaternions (a smooth compact
        kernel). A stretch also ends where the poses jump for 4 results in a row (a flipped
        identity held for a while, docs/imu.md); single poses far from their neighbours'
        median (flips, misfits) are left out."""
        t = np.asarray(t, float)
        P = np.array([M[:3, 3] for M in Ms])
        q = _quat_from_mats(np.array([M[:3, :3] for M in Ms]))
        out = []
        for seg in _stretches(t, P, q, max_gap):
            if len(seg) < 10 or t[seg[-1]] - t[seg[0]] < 1.0:
                continue
            ts, Ps, qs = t[seg], P[seg], q[seg]
            keep = np.ones(len(seg), bool)
            for i in range(len(seg)):                       # outliers against a running median
                j = slice(max(0, i - 4), i + 5)
                if np.linalg.norm(Ps[i] - np.median(Ps[j], axis=0)) > outlier_m:
                    keep[i] = False
                qm = np.median(qs[j], axis=0)
                if 2 * np.degrees(np.arccos(np.clip(abs(qs[i] @ qm) / np.linalg.norm(qm), -1, 1))) > outlier_deg:
                    keep[i] = False
            ts, Ps, qs = ts[keep], Ps[keep], qs[keep]
            if len(ts) < 10:
                continue
            for i in range(1, len(qs)):
                if qs[i] @ qs[i - 1] < 0:
                    qs[i] = -qs[i]
            g = np.arange(ts[0] + 2 * sigma, ts[-1] - 2 * sigma, dt)
            if len(g) < 100:
                continue
            Pg = np.zeros((len(g), 3))
            Qg = np.zeros((len(g), 4))
            ok = np.ones(len(g), bool)
            for k, x in enumerate(g):
                lo, hi = np.searchsorted(ts, [x - 3 * sigma, x + 3 * sigma])
                d = ts[lo:hi] - x
                # a point needs poses on both sides (outliers left out can open a gap)
                if hi - lo < 3 or d[0] > -sigma / 2 or d[-1] < sigma / 2:
                    ok[k] = False
                    continue
                # (1 - u^2)^4 on |u| < 1 (u = d / 3 sigma): about Gaussian of width sigma, but
                # reaching zero smoothly at the window's edge, so samples entering or leaving it
                # don't kink the trajectory (its second derivative is the IMU's acceleration)
                w = np.clip(1 - (d / (3 * sigma)) ** 2, 0, None) ** 4
                A = np.stack([np.ones_like(d), d], 1) * np.sqrt(w)[:, None]
                coef, *_ = np.linalg.lstsq(A, Ps[lo:hi] * np.sqrt(w)[:, None], rcond=None)
                Pg[k] = coef[0]
                qq = w @ qs[lo:hi]
                Qg[k] = qq / np.linalg.norm(qq)
            cuts = np.flatnonzero(np.diff(ok.astype(int)) != 0) + 1
            for part in np.split(np.arange(len(g)), cuts):
                if ok[part[0]] and len(part) >= 1000:              # 1 s or more
                    out.append(cls(g[part[0]], dt, Pg[part], _mats_from_quat(Qg[part])))
        return out


@dataclass
class ImuModel:
    """How the simulated phone measures and stamps its motion.

    Noise figures are per sample (std); biases are constant per run (drawn once, std as
    given). They are assumptions, not this phone's datasheet (docs/imu.md)."""

    rate_hz: float = 100.0
    gyro_noise_dps: float = 0.15
    gyro_bias_dps: float = 0.3                 # what remains after CoreMotion's own bias correction
    acc_noise_g: float = 0.01
    acc_bias_g: float = 0.01
    clock_offset_s: float = 1000.0             # phone time = frame time - offset, times (1 + drift)
    clock_drift_ppm: float = 20.0
    seed: int = 1

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.rng = rng
        self.bg = rng.normal(0, np.radians(self.gyro_bias_dps), 3)
        self.ba = rng.normal(0, self.acc_bias_g, 3)

    def phone_time(self, frame_s: float) -> float:
        return (frame_s - self.clock_offset_s) * (1 + self.clock_drift_ppm * 1e-6)

    def frame_time(self, phone_s: float) -> float:
        return phone_s / (1 + self.clock_drift_ppm * 1e-6) + self.clock_offset_s

    def sample(self, traj: Trajectory, frame_s: float, noisy: bool = True) -> np.ndarray:
        """One protocol row (14: phone t, rotation rate, gravity, user acceleration, quat xyzw)
        of the motion at Frame time frame_s."""
        M = traj.at(frame_s)
        w_s, a_w = traj.mean_rates(frame_s, 1.0 / self.rate_hz)
        Rwd = F.world_device(M[:3, :3])
        gyro = F.SCREEN_FROM_DEVICE.T @ w_s
        ua = F.user_acc(Rwd, a_w)
        if noisy:
            gyro = gyro + self.bg + self.rng.normal(0, np.radians(self.gyro_noise_dps), 3)
            ua = ua + self.ba + self.rng.normal(0, self.acc_noise_g, 3)
        return np.concatenate([[self.phone_time(frame_s)], gyro, F.gravity_device(Rwd), ua,
                               F.attitude_quat(Rwd)])

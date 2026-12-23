"""The phone's pose from the cameras and the phone's own IMU: an error-state Kalman filter.

Same interface as the camera-only filters in fip/filter.py (``update(t, M, kind)``,
``predict(t)``, ``reset()``), so ``fip.live --imu`` swaps it in.

State (nominal): position p and velocity v (world), the rotation R = world_from_device
(CoreMotion's device frame, fip/imu_frame.py), the gyro bias bg (rad/s) and the
accelerometer bias ba (m/s^2, physical sign), both in the device frame. The error state is
15-dimensional (dp, dv, dtheta in the world frame, dbg, dba), with R = Exp(dtheta) R_nominal.

- **Propagation** at the IMU's rate: R turns by (rotation rate - bg) over each sample's
  interval; v and p follow the user acceleration rotated into the world (minus ba). Each
  sample's values hold until the next one.
- **Correction** by each camera pose: its rotation (world_from_screen, turned into
  world_from_device by the fixed screen_from_device) and position, with the same
  anisotropic noise as KalmanPoseFilter (in-plane, depth, tilt, spin; x mono_scale for a
  mono pose), times ``still_scale`` while the IMU says the phone is still
  (``_motion_scale``). That corrects orientation, position, velocity and both biases.
- **Late measurements**: a camera pose is ready 50-100 ms after its capture time (the logs
  in docs/imu.md). The filter keeps its posterior at the last camera time (the anchor);
  a new pose is fused there after propagating through the IMU samples between the two
  capture times, and the drawn pose is the anchor propagated through every newer IMU
  sample, then extrapolated with the newest rotation rate and the velocity to the render
  time (``predict``). So the drawn pose is as fresh as the newest IMU sample.
- **Outliers**: a pose whose rotation is over 45 deg or whose position is over 0.15 m off
  the prediction (a flipped identity, a misfit) is not fused; after ``max_rejects`` of
  them in a row the filter starts over from the camera.
- **Fallback**: a camera-only filter (fip/filter.py, ``camera``) is always fed too. When the
  IMU has no sample for ``imu_timeout`` s, or there was no camera pose for ``reset_after``
  s, ``predict`` returns the camera filter's pose; switching either way is faded over
  ``switch_s`` s, and each correction's step in the drawn pose over ``blend`` s.
"""
from __future__ import annotations

import collections
import math
from typing import Optional

import numpy as np

from . import imu_frame as F
from .filter import SNAP_M, SNAP_RAD, KalmanPoseFilter, _screen_cov
from .geom import log_rot, rodrigues


def skew(v) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class _State:
    __slots__ = ('p', 'v', 'R', 'bg', 'ba', 'P', 'w', 'a', 'a_s')

    def __init__(self, p, v, R, bg, ba, P):
        self.p, self.v, self.R, self.bg, self.ba, self.P = p, v, R, bg, ba, P
        self.w = np.zeros(3)        # the last bias-corrected rotation rate (device frame)
        self.a = np.zeros(3)        # the last world acceleration
        self.a_s = np.zeros(3)      # the world acceleration smoothed over about 30 ms

    def copy(self, with_cov: bool = True) -> '_State':
        s = _State(self.p.copy(), self.v.copy(), self.R.copy(), self.bg.copy(), self.ba.copy(),
                   self.P.copy() if with_cov and self.P is not None else None)
        s.w, s.a, s.a_s = self.w.copy(), self.a.copy(), self.a_s.copy()
        return s


def _segments(ts: np.ndarray, ta: float, tb: float):
    """(sample index, duration) covering (ta, tb]: sample k holds from its time to the next
    sample's; time before the first sample is covered by the first sample."""
    n = len(ts)
    start = ta
    for k in range(n):
        end = tb if k + 1 == n else min(max(ts[k + 1], ta), tb)
        if end > start:
            yield k, end - start
            start = end
        if start >= tb:
            return


class _Fade:
    """Spreads a step of the drawn pose over the following ``seconds`` (as fip.filter._Blend)."""

    def __init__(self):
        self.off = None
        self.drawn = None

    def jump(self, new_at, seconds: float):
        """The drawn pose is about to come from ``new_at(t)``: fade from the last drawn one."""
        if seconds <= 0:                               # not faded; a running fade goes on
            return
        if self.drawn is None:
            self.off = None
            return
        td, D = self.drawn
        N = new_at(td)
        if N is None:
            self.off = None
            return
        # D already includes any fade still running, so the new one starts from it
        self.off = (td, D[:3, 3] - N[:3, 3], log_rot(D[:3, :3] @ N[:3, :3].T), seconds)

    def apply(self, t: float, M: np.ndarray) -> np.ndarray:
        if self.off is not None:
            t0, dp, dr, s = self.off
            k = min(1.0 - (t - t0) / s, 1.0)
            if k > 0:
                M = M.copy()
                M[:3, 3] += k * dp
                M[:3, :3] = rodrigues(k * dr) @ M[:3, :3]
            else:
                self.off = None
        self.drawn = (t, M.copy())
        return M

    def reset(self):
        self.off = None
        self.drawn = None


class ImuPoseFilter:
    """Camera poses fused with the phone's IMU samples from an ``fip.imu.ImuBuffer``."""

    def __init__(self, imu=None, camera=None, pos_sigma=0.0006, depth_sigma=0.0015, tilt_sigma=1.5,
                 spin_sigma=0.5, mono_scale=2.0, gyro_noise=0.002, gyro_bias_walk=2e-4, acc_noise=0.03,
                 acc_bias_walk=0.001, acc_bias0=0.05, gyro_bias0=1.0, vel0=0.5, use_acc=1.0, acc_sign=F.ACC_SIGN, imu_timeout=0.15, max_ahead=0.1,
                 reset_after=0.5, max_rejects=5, blend=0.1, head_blend=0.1, switch_s=0.15,
                 still_scale=8.0, still_dps=6.0, move_dps=40.0, still_g=0.03, move_g=0.15, motion_s=0.25,
                 zupt_sigma=0.0, zupt_max_v=0.005, zupt_window=1.0, screen_from_device=None):
        self.imu = imu
        self.camera = camera if camera is not None else KalmanPoseFilter()
        self.pos_sigma, self.depth_sigma = float(pos_sigma), float(depth_sigma)
        self.tilt_sigma, self.spin_sigma = math.radians(tilt_sigma), math.radians(spin_sigma)
        self.mono_scale = float(mono_scale)
        self.q_g, self.q_bg = float(gyro_noise) ** 2, float(gyro_bias_walk) ** 2
        self.q_a, self.q_ba = float(acc_noise) ** 2, float(acc_bias_walk) ** 2
        self.use_acc = bool(use_acc)
        self.acc_bias0, self.gyro_bias0, self.vel0 = float(acc_bias0), math.radians(gyro_bias0), float(vel0)
        self.acc_sign = float(acc_sign)
        self.imu_timeout, self.max_ahead = float(imu_timeout), float(max_ahead)
        self.reset_after, self.max_rejects = float(reset_after), int(max_rejects)
        self.blend, self.head_blend, self.switch_s = float(blend), float(head_blend), float(switch_s)
        self.still_scale, self.motion_s = float(still_scale), float(motion_s)
        self.still_dps, self.move_dps = float(still_dps), float(move_dps)
        self.still_g, self.move_g = float(still_g), float(move_g)
        self.zupt_sigma, self.zupt_max_v = float(zupt_sigma), float(zupt_max_v)
        self.zupt_window = float(zupt_window)
        self.S = F.SCREEN_FROM_DEVICE if screen_from_device is None else np.asarray(screen_from_device, float)
        self.bg = np.zeros(3)                     # biases survive a restart
        self.ba = np.zeros(3)
        self.stats = dict(updates=0, fused=0, rejected=0, restarts=0, no_imu=0)
        self.reset()

    # ---- public interface

    def reset(self):
        self.camera.reset()
        self.anchor_t: Optional[float] = None
        self.anchor: Optional[_State] = None
        self.anchor_id = 0
        self._head = None                          # (anchor_id, t, state) the anchor propagated
        self.rejects = 0
        self.source = None                         # 'fused' or 'camera': what predict drew last
        self._fade = _Fade()
        self._cam_hist = collections.deque(maxlen=64)  # (capture t, position) for the zupt gate

    def update(self, t: float, M: np.ndarray, kind: str = 'stereo') -> np.ndarray:
        """t: capture time (s, Frame CLOCK_MONOTONIC); M: world_from_screen. Returns the
        camera filter's pose at t (the fused one is read with predict)."""
        out = self.camera.update(t, M, kind)
        if self.imu is None:
            return out
        self.stats['updates'] += 1
        Rm = F.world_device(M[:3, :3], self.S)
        pm = M[:3, 3]
        self._cam_hist.append((t, pm.copy()))
        m = self._motion(t)
        k = (self.mono_scale if kind == 'mono' else 1.0) * self.still_scale ** (1.0 - m)
        cov_p = _screen_cov(M[:3, :3], k * self.pos_sigma, k * self.depth_sigma)
        cov_r = _screen_cov(M[:3, :3], k * self.tilt_sigma, k * self.spin_sigma)
        ts, rows = self.imu.window(self.anchor_t if self.anchor_t is not None else t, t)
        covered = len(ts) > 0 and ts[-1] >= t - self.imu_timeout
        if not covered:
            self.stats['no_imu'] += 1
        if (self.anchor is None or not covered or t <= self.anchor_t or t - self.anchor_t > self.reset_after):
            self._start(t, Rm, pm, cov_p, cov_r)
            return out
        s = self.anchor.copy()
        self._propagate(s, ts, rows, self.anchor_t, t, with_cov=True)
        r_p = pm - s.p
        r_r = log_rot(Rm @ s.R.T)
        if np.linalg.norm(r_r) > SNAP_RAD or np.linalg.norm(r_p) > SNAP_M:
            self.rejects += 1
            self.stats['rejected'] += 1
            if self.rejects >= self.max_rejects:
                self._start(t, Rm, pm, cov_p, cov_r)
            return out
        self.rejects = 0
        # the IMU can't tell a slow steady slide from rest (no rotation, no acceleration):
        # the camera poses must agree that the phone stays put
        zupt = self.zupt_sigma > 0 and m == 0.0 and self._camera_at_rest(t)
        n = 9 if zupt else 6
        H = np.zeros((n, 15))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = np.eye(3)
        Rn = np.zeros((n, n))
        Rn[0:3, 0:3], Rn[3:6, 3:6] = cov_p, cov_r
        r = [r_p, r_r]
        if zupt:                                   # the IMU says still: velocity 0
            H[6:9, 3:6] = np.eye(3)
            Rn[6:9, 6:9] = np.eye(3) * self.zupt_sigma ** 2
            r.append(-s.v)
        Pm = s.P
        Sx = H @ Pm @ H.T + Rn
        K = Pm @ H.T @ np.linalg.inv(Sx)
        dx = K @ np.concatenate(r)
        IKH = np.eye(15) - K @ H
        s.P = IKH @ Pm @ IKH.T + K @ Rn @ K.T
        s.p = s.p + dx[0:3]
        s.v = s.v + dx[3:6]
        s.R = rodrigues(dx[6:9]) @ s.R
        s.bg = s.bg + dx[9:12]
        s.ba = s.ba + dx[12:15]
        self.bg, self.ba = s.bg.copy(), s.ba.copy()
        self._set_anchor(t, s)
        self.stats['fused'] += 1
        return out

    def predict(self, t: float) -> Optional[np.ndarray]:
        cam = self.camera.predict(t)
        fused = self._fused(t, fade_head=True) if self.imu is not None else None
        src = 'fused' if fused is not None else ('camera' if cam is not None else None)
        if src is None:
            return None
        if self.source is not None and src != self.source:
            self._fade.jump(self._fused if src == 'fused' else self.camera.predict, self.switch_s)
        self.source = src
        return self._fade.apply(t, fused if src == 'fused' else cam)

    @property
    def fused_now(self) -> bool:
        return self.source == 'fused'

    # ---- internals

    def _camera_at_rest(self, t: float) -> bool:
        """The camera poses of the last ``zupt_window`` s (at least 6) fit a straight line
        slower than ``zupt_max_v`` m/s. A slope over a second of poses is far less noisy than
        a filter's instantaneous velocity (1 mm pose noise at 15 Hz: about 1 mm/s), so a
        phone at rest passes and a slow steady slide, which the IMU can't see, does not."""
        P = [(tc, p) for tc, p in self._cam_hist if tc >= t - self.zupt_window]
        if len(P) < 6:
            return False
        ts = np.array([x[0] for x in P])
        X = np.array([x[1] for x in P])
        tt = ts - ts.mean()
        slope = (tt @ (X - X.mean(0))) / float(tt @ tt)
        return float(np.linalg.norm(slope)) < self.zupt_max_v

    def _motion_scale(self, t: float) -> float:
        return self.still_scale ** (1.0 - self._motion(t))

    def _motion(self, t: float) -> float:
        """0 (still) to 1 (moving) from the IMU over the last ``motion_s`` s before t: 0 while
        the rotation rate stays under ``still_dps`` and the user acceleration under
        ``still_g``, 1 from ``move_dps`` / ``move_g`` up, linear in between.

        A camera pose's sigmas are multiplied by ``still_scale ** (1 - m)``: a still phone's
        drawn pose then averages the camera's noise over many poses (the gyro holds its
        rotation), while a moving one follows the camera as before. With ``zupt_sigma`` > 0
        a fully still update (m == 0, and the camera poses of the last ``zupt_window`` s
        moving slower than ``zupt_max_v`` m/s: a steady slide without rotation looks still
        to the IMU, ``_camera_at_rest``) also measures the velocity as zero
        (sigma ``zupt_sigma`` m/s): the accelerometer's bias can't then walk the position
        off where the camera sees it (live 2026-12-20, docs/imu.md). Off by default:
        measured on one session only."""
        if self.imu is None or (self.still_scale == 1.0 and self.zupt_sigma <= 0):
            return 1.0
        ts, rows = self.imu.window(t - self.motion_s, t)
        if len(ts) < 3:
            return 1.0
        w = math.degrees(float(np.sqrt(np.mean(np.sum((rows[:, 0:3] - self.bg) ** 2, axis=1)))))
        ua = float(np.sqrt(np.mean(np.sum(rows[:, 6:9] ** 2, axis=1))))
        m = max(min(max((w - self.still_dps) / (self.move_dps - self.still_dps), 0.0), 1.0),
                min(max((ua - self.still_g) / (self.move_g - self.still_g), 0.0), 1.0))
        return m

    def _start(self, t, Rm, pm, cov_p, cov_r):
        P = np.zeros((15, 15))
        P[0:3, 0:3] = cov_p
        P[3:6, 3:6] = np.eye(3) * self.vel0 ** 2
        P[6:9, 6:9] = cov_r
        P[9:12, 9:12] = np.eye(3) * self.gyro_bias0 ** 2
        P[12:15, 12:15] = np.eye(3) * self.acc_bias0 ** 2
        v = self.camera.v if hasattr(self.camera, 'v') else np.zeros(3)
        s = _State(pm.copy(), np.array(v, float), Rm.copy(), self.bg.copy(), self.ba.copy(), P)
        self.rejects = 0
        self.stats['restarts'] += 1
        self._set_anchor(t, s)

    def _set_anchor(self, t, s):
        had = self.anchor is not None and self.source == 'fused'
        self.anchor_t, self.anchor = t, s
        self.anchor_id += 1
        self._head = None
        if had:
            self._fade.jump(self._fused, self.blend)

    def _propagate(self, s: _State, ts, rows, ta: float, tb: float, with_cov: bool):
        for k, dt in _segments(ts, ta, tb):
            self._step(s, rows[k], dt, with_cov)

    def _step(self, s: _State, row, dt: float, with_cov: bool):
        w = row[0:3] - s.bg
        if self.use_acc:
            f = self.acc_sign * F.G0 * row[6:9] - s.ba
            a = s.R @ f
        else:
            f, a = np.zeros(3), np.zeros(3)
        if with_cov:
            Fm = np.eye(15)
            Fm[0:3, 3:6] = np.eye(3) * dt
            Fm[3:6, 6:9] = -skew(a) * dt
            Fm[6:9, 9:12] = -s.R * dt
            if self.use_acc:
                Fm[3:6, 12:15] = -s.R * dt
            P = Fm @ s.P @ Fm.T
            P[3:6, 3:6] += np.eye(3) * self.q_a * dt
            P[6:9, 6:9] += np.eye(3) * self.q_g * dt
            P[9:12, 9:12] += np.eye(3) * self.q_bg * dt
            P[12:15, 12:15] += np.eye(3) * self.q_ba * dt
            s.P = P
        s.p = s.p + s.v * dt + 0.5 * a * dt * dt
        s.v = s.v + a * dt
        s.R = s.R @ rodrigues(w * dt)
        s.w, s.a = w, a
        s.a_s = s.a_s + (a - s.a_s) * min(1.0, dt / 0.03)

    def _fused(self, t: float, fade_head: bool = False) -> Optional[np.ndarray]:
        """The anchor propagated through the IMU samples up to t, extrapolated to t; None
        when the IMU or the camera went quiet. fade_head: when newer samples moved the
        head, fade the drawn pose's step over ``head_blend`` (the extrapolation from the
        previous head missed what the samples measured since)."""
        if self.anchor is None or t - self.anchor_t > self.reset_after:
            return None
        last = self.imu.latest()
        if last is None or t - last[0] > self.imu_timeout:
            return None
        th = min(last[0], t)
        prev = self._head
        if prev is not None and prev[0] == self.anchor_id and prev[1] <= th:
            _, t0, s = prev
            s = s.copy(with_cov=False)
        else:
            prev = None
            t0, s = self.anchor_t, self.anchor.copy(with_cov=False)
        if th > t0:
            ts, rows = self.imu.window(t0, th)
            if len(ts):
                self._propagate(s, ts, rows, t0, th, with_cov=False)
            t0 = th
        self._head = (self.anchor_id, t0, s)
        if fade_head and prev is not None and t0 > prev[1] and self.source == 'fused':
            self._fade.jump(lambda td: self._extrap(t0, s, td), self.head_blend)
        return self._extrap(t0, s, t)

    def _extrap(self, t0: float, s: _State, t: float) -> np.ndarray:
        """The head state s (at t0) carried to t with its last rotation rate, velocity and
        smoothed acceleration (back by up to max_ahead too, for fading)."""
        ahead = float(np.clip(t - t0, -self.max_ahead, self.max_ahead))
        R = s.R @ rodrigues(s.w * ahead)
        M = np.eye(4)
        M[:3, :3] = F.world_screen(R, self.S)
        # the acceleration smoothed: one sample's would swing the extrapolation (and so the
        # drawn pose) by 0.5 * its noise * ahead^2 each time a sample arrives
        M[:3, 3] = s.p + s.v * ahead + 0.5 * s.a_s * ahead * ahead
        return M

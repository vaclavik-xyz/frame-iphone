"""Checking the IMU conventions against the cameras, and the residual time offset.

From a stretch of tracked camera poses (world_from_screen, capture times) and the phone's
IMU samples (Frame times after the clock sync), all measured, nothing assumed:

- ``time_offset``: the shift tau to add to the IMU's times so its angular speed |gyro|
  lines up with the cameras' (|omega| does not depend on the frames, so this needs no
  extrinsic). It is what ``fip.live --imu-shift`` takes (in ms): whatever the clock sync,
  the camera stamps (including ``--time-shift``) and CoreMotion's own sample timing leave.
- ``screen_from_device``: the rotation that best maps the gyro's angular velocity onto the
  cameras' (Kabsch), against the convention of fip/imu_frame.py.
- ``gravity_check``: CoreMotion's gravity turned into the world by the tracked pose should
  point down (-y in SteamVR's standing universe).
- ``acc_sign``: the slope of the cameras' acceleration (smoothed positions, second
  derivative) against the user acceleration turned into the world: +-1 if the convention
  holds, and its sign is ACC_SIGN's.

``calibrate`` runs all four and returns a report (tools/imu_calib.py prints it).
"""
from __future__ import annotations

import numpy as np

from . import imu_frame as F
from .geom import log_rot


def camera_rates(t: np.ndarray, Ms, max_dt: float = 0.05, max_step_deg: float = 20.0):
    """(midpoint times, angular velocity in the screen frame (N, 3)) between consecutive
    camera poses closer than max_dt that turn less than max_step_deg (flips, misfits)."""
    tm, w = [], []
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        if not 0 < dt <= max_dt:
            continue
        r = log_rot(Ms[i][:3, :3].T @ Ms[i + 1][:3, :3])
        if np.degrees(np.linalg.norm(r)) > max_step_deg:
            continue
        tm.append((t[i] + t[i + 1]) / 2)
        w.append(r / dt)
    return np.array(tm), np.array(w).reshape(-1, 3)


def _box(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode='same')


def time_offset(cam_t, cam_w, imu_t, imu_gyro, search_s: float = 0.2, grid_hz: float = 500.0,
                cam_dt: float = 1 / 30):
    """(tau in s to add to the IMU times, peak normalised correlation) from |omega|.

    Both speeds go onto one grid; the IMU's is averaged over a camera interval (the camera
    rate is a mean over its interval too); gaps in the camera rates are left out."""
    imu_s = np.linalg.norm(imu_gyro, axis=1)
    cam_s = np.linalg.norm(cam_w, axis=1)
    g0, g1 = max(cam_t[0], imu_t[0]) + search_s, min(cam_t[-1], imu_t[-1]) - search_s
    if g1 - g0 < 2.0:
        raise ValueError('need over 2 s of overlap between the cameras and the IMU')
    grid = np.arange(imu_t[0], imu_t[-1], 1 / grid_hz)
    imu_g = _box(np.interp(grid, imu_t, imu_s), int(round(cam_dt * grid_hz)))
    use = (cam_t > g0) & (cam_t < g1)
    c = cam_s[use] - cam_s[use].mean()
    best = (0.0, -2.0)
    taus = np.arange(-search_s, search_s + 1e-9, 1 / grid_hz)
    scores = []
    for tau in taus:
        x = np.interp(cam_t[use] - tau, grid, imu_g)       # IMU time + tau = camera time
        x = x - x.mean()
        s = float(c @ x / (np.linalg.norm(c) * np.linalg.norm(x) + 1e-12))
        scores.append(s)
        if s > best[1]:
            best = (float(tau), s)
    i = int(np.argmax(scores))
    if 0 < i < len(scores) - 1:                           # parabolic refinement
        a, b, d = scores[i - 1], scores[i], scores[i + 1]
        den = a - 2 * b + d
        if den < 0:
            best = (float(taus[i] + 0.5 * (a - d) / den / grid_hz), best[1])
    return best


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """The rotation R minimising sum |A_i - R B_i|^2."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def screen_from_device(cam_t, cam_w, imu_t, imu_gyro, tau: float, min_speed_dps: float = 20.0):
    """(screen_from_device fitted, angle to the convention in deg, pairs used): gyro (shifted by
    tau and averaged over each camera interval) against camera rates faster than min_speed."""
    grid = np.arange(imu_t[0], imu_t[-1], 0.002)
    n = int(round(np.median(np.diff(cam_t)) / 0.002)) if len(cam_t) > 1 else 1
    gx = np.column_stack([np.interp(cam_t - tau, grid, _box(np.interp(grid, imu_t, imu_gyro[:, k]), n))
                          for k in range(3)])
    fast = np.degrees(np.linalg.norm(cam_w, axis=1)) > min_speed_dps
    A, B = cam_w[fast], gx[fast]
    if len(A) < 10:
        raise ValueError('too little rotation to fit the frames (%d fast pairs)' % len(A))
    R = kabsch(A, B)
    for _ in range(2):                                     # drop the worst fifth and refit
        res = np.linalg.norm(A - B @ R.T, axis=1)
        keep = res <= np.percentile(res, 80)
        R = kabsch(A[keep], B[keep])
    ang = float(np.degrees(np.linalg.norm(log_rot(R @ F.SCREEN_FROM_DEVICE.T))))
    return R, ang, int(len(A))


def gravity_check(cam_t, Ms, imu_t, imu_rows, tau: float, S=F.SCREEN_FROM_DEVICE):
    """(median angle in deg between world down and CoreMotion's gravity turned into the world,
    the mean world direction)."""
    g = np.column_stack([np.interp(cam_t - tau, imu_t, imu_rows[:, 3 + k]) for k in range(3)])
    dirs = np.array([F.world_device(M[:3, :3], S) @ gi for M, gi in zip(Ms, g)])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(dirs @ -F.WORLD_UP, -1, 1)))
    m = dirs.mean(axis=0)
    return float(np.median(ang)), m / np.linalg.norm(m)


def acc_sign(cam_t, Ms, imu_t, imu_rows, tau: float, sigma: float = 0.05, S=F.SCREEN_FROM_DEVICE):
    """(slope, correlation) of the cameras' world acceleration against G0 * R_world_device @
    user acceleration (the IMU's averaged like the cameras'); slope about ACC_SIGN when the
    convention holds. Needs the phone moved back and forth."""
    P = np.array([M[:3, 3] for M in Ms])
    t = np.asarray(cam_t)
    acc_c, acc_i = [], []
    for x in t[(t > t[0] + 3 * sigma) & (t < t[-1] - 3 * sigma)]:
        k = (t > x - 3 * sigma) & (t < x + 3 * sigma)
        if k.sum() < 8:
            continue
        d = t[k] - x
        w = np.exp(-0.5 * (d / sigma) ** 2)
        A = np.stack([np.ones_like(d), d, 0.5 * d * d], 1) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, P[k] * np.sqrt(w)[:, None], rcond=None)
        # the IMU over the same window, weighted the same: comparable bandwidth
        sel = (imu_t + tau > x - 3 * sigma) & (imu_t + tau < x + 3 * sigma)
        if sel.sum() < 5:
            continue
        wi = np.exp(-0.5 * ((imu_t[sel] + tau - x) / sigma) ** 2)
        i_near = np.argmin(np.abs(t - x))
        Rwd = F.world_device(Ms[i_near][:3, :3], S)
        ua = (wi @ imu_rows[sel, 6:9]) / wi.sum()
        acc_c.append(coef[2])
        acc_i.append(F.G0 * Rwd @ ua)
    if len(acc_c) < 20:
        raise ValueError('too few windows for the acceleration check')
    c, i = np.concatenate(acc_c), np.concatenate(acc_i)
    slope = float(c @ i / (i @ i + 1e-12))
    corr = float(np.corrcoef(c, i)[0, 1])
    return slope, corr


def calibrate(cam_t, Ms, imu_t, imu_rows) -> dict:
    """All four checks on one stretch; times in s on the Frame's clock (IMU: after the sync)."""
    cam_t = np.asarray(cam_t, float)
    # fip.fusion holds each sample from its time until the next one, so a sample stands for
    # the middle of that interval: compare there, and tau is then what the fusion needs
    imu_t = np.asarray(imu_t, float)
    imu_t = imu_t + float(np.median(np.diff(imu_t))) / 2
    tw, w = camera_rates(cam_t, Ms)
    out = {}
    tau, peak = time_offset(tw, w, imu_t, imu_rows[:, 0:3])
    out['imu_shift_ms'] = tau * 1000
    out['time_corr'] = peak
    try:
        R, ang, n = screen_from_device(tw, w, imu_t, imu_rows[:, 0:3], tau)
        out['screen_from_device'] = np.round(R, 4).tolist()
        out['frames_angle_deg'] = ang
        out['frames_pairs'] = n
    except ValueError as e:
        out['frames_error'] = str(e)
    g, gdir = gravity_check(cam_t, Ms, imu_t, imu_rows, tau)
    out['gravity_angle_deg'] = g
    out['gravity_world_dir'] = np.round(gdir, 4).tolist()
    try:
        out['acc_slope'], out['acc_corr'] = acc_sign(cam_t, Ms, imu_t, imu_rows, tau)
    except ValueError as e:
        out['acc_error'] = str(e)
    return out

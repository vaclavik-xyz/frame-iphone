#!/usr/bin/env python3
"""A live session replayed through the fusion filter: its real camera poses and real phone IMU.

Input is what ``fip.live --imu --pose-log P --imu-log I`` wrote: every tracker result with
its capture and ready times, and every IMU datagram with its arrival time. Replayed
causally on live's clock: a pose reaches the filters at its ready time (``t_done_ns``), an
IMU packet at its arrival time, and the drawn pose is read at 90 Hz render ticks (camera
only: ``KalmanPoseFilter.predict(tick + --lead)`` as live draws it; fused:
``ImuPoseFilter.predict(tick + --fused-lead)``).

There is no ground truth, so it scores what the eye sees:

- **still**: the stretches where the IMU says the phone is (nearly) not moving (gyro under
  ``--still-dps`` and user acceleration under ``--still-g`` over +-0.25 s, at least
  ``--still-min-s`` long; a hand-held phone is never quite still). There the drawn corners'
  distance from their own centred 0.5 s moving average (rms and p90, mm: the wobble, not a
  hand's slow drift) and the tick-to-tick second difference (shake). The raw camera poses'
  spread the same way (7 poses) is printed too: what the tracker gave.
- **moving**: the drawn pose against the camera poses smoothed non-causally
  (fip.imu_synth.Trajectory, sigma 30 ms), corner error and lag as tools/imu_sim.py scores
  them; the smoothed poses keep some tracker noise, so this is a guide, not truth.

usage: python tools/imu_replay.py POSES.jsonl IMU.bin [--set K=V ...] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.filter import KalmanPoseFilter  # noqa: E402
from fip.fusion import ImuPoseFilter  # noqa: E402
from fip.imu import ImuBuffer  # noqa: E402
from fip.imu_synth import Trajectory  # noqa: E402
from fip.pose_noise import corners_of  # noqa: E402
from fip.sources.imu import ImuLog  # noqa: E402
from tools.render_lag import load_runs  # noqa: E402


def still_mask(t_s, rows, at, dps, g, half=0.25):
    """For each time in ``at``: the IMU says still over [t - half, t + half]."""
    w = np.degrees(np.linalg.norm(rows[:, 0:3], axis=1))
    ua = np.linalg.norm(rows[:, 6:9], axis=1)
    lo = np.searchsorted(t_s, at - half)
    hi = np.searchsorted(t_s, at + half)
    out = np.zeros(len(at), bool)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a >= 0.8 * 2 * half * 100:
            out[i] = w[a:b].max() < dps and ua[a:b].max() < g
    return out


def stretches(mask, min_len):
    """[(start, end)] index runs of True at least min_len long."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def spread(C, runs, k):
    """Corner distance (mm) from a centred moving average of k samples, inside each still
    stretch, all stretches pooled: the wobble a hand-held phone's slow drift doesn't count in."""
    d = []
    for a, b in runs:
        X = C[a:b]
        if len(X) < k:
            continue
        ker = np.ones(k) / k
        A = np.stack([np.stack([np.convolve(X[:, i, j], ker, mode='valid') for j in range(3)], 1)
                      for i in range(4)], 1)
        h = k // 2
        d.append(np.linalg.norm(X[h:h + len(A)] - A, axis=2).mean(1) * 1000)
    return np.concatenate(d) if d else np.zeros(0)


def offset(td, C, runs, tc, raw_C, half=0.5, min_n=5):
    """Inside each still stretch: the drawn corners' distance (mm) from the raw camera poses'
    corners averaged over td +- half (at least min_n poses): how far the drawn phone sits off
    where the camera keeps seeing it, the slow wander and the 'floating' a drawn-only
    moving average can't see."""
    cs = np.concatenate([np.zeros((1, 4, 3)), np.cumsum(raw_C, axis=0)])
    d = []
    for a, b in runs:
        t = td[a:b]
        lo, hi = np.searchsorted(tc, t - half), np.searchsorted(tc, t + half)
        n = hi - lo
        ok = n >= min_n
        if not ok.any():
            continue
        M = (cs[hi[ok]] - cs[lo[ok]]) / n[ok, None, None]
        d.append(np.linalg.norm(C[a:b][ok] - M, axis=2).mean(1) * 1000)
    return np.concatenate(d) if d else np.zeros(0)


def replay(poses, log: ImuLog, a):
    buf = ImuBuffer(capacity=max(16, len(log)), shift_s=a.imu_shift / 1000)
    buf.set_fit(log.fit)
    data = np.column_stack([log.phone_t, log.rows])
    order = np.argsort(log.recv_ns, kind='stable')
    recv = log.recv_ns[order] / 1e9
    data = data[order]
    cuts = np.flatnonzero(np.diff(recv) > 0) + 1
    groups = np.split(np.arange(len(recv)), cuts)
    fused = ImuPoseFilter(buf, **a.fusion)
    cam = KalmanPoseFilter()
    cams = sorted(((r['t_done_ns'] / 1e9, r['t_ns'] / 1e9, np.asarray(r['world'], float), r.get('kind', 'stereo'))
                   for r in poses if r.get('world') is not None), key=lambda x: x[0])
    t0, t1 = cams[0][0] + 1.0, cams[-1][0]
    ticks = np.arange(t0, t1, 1 / 90)
    gi = ci = 0
    D = {'camera': [], 'fused': []}
    src = []
    for tr in ticks:
        while gi < len(groups) and recv[groups[gi][0]] <= tr:
            buf.add(data[groups[gi]], int(recv[groups[gi][0]] * 1e9))
            gi += 1
        while ci < len(cams) and cams[ci][0] <= tr:
            _, tc, M, kind = cams[ci]
            fused.update(tc, M, kind)
            cam.update(tc, M, kind)
            ci += 1
        for name, M in (('camera', cam.predict(tr + a.lead)), ('fused', fused.predict(tr + a.fused_lead))):
            D[name].append(None if M is None else corners_of(M))
        src.append(fused.source)
    return ticks, D, src, cams, fused.stats


def score(ticks, D, cams, log: ImuLog, a):
    td = ticks + a.display_ms / 1000
    imu_t = log.t_ns / 1e9
    still = still_mask(imu_t, log.rows, td, a.still_dps, a.still_g)
    out = {}
    tc = np.array([c[1] for c in cams])
    raw_C = np.array([corners_of(c[2]) for c in cams])
    raw_still = still_mask(imu_t, log.rows, tc, a.still_dps, a.still_g)
    out['raw'] = dict(still_spread=spread(raw_C, stretches(raw_still, 10), 7))
    traj = None
    trajs = Trajectory.from_poses(tc, [c[2] for c in cams], sigma=a.truth_sigma, max_gap=0.25)
    for name in D:
        ok = np.array([x is not None for x in D[name]])
        C = np.array([x if x is not None else np.full((4, 3), np.nan) for x in D[name]])
        runs = stretches(still & ok, int(a.still_min_s * 90))
        sp = spread(C, runs, 45)
        off = offset(td, C, runs, tc, raw_C)
        i = np.flatnonzero(ok[1:-1] & ok[:-2] & ok[2:]) + 1
        sh = np.linalg.norm(C[i + 1] - 2 * C[i] + C[i - 1], axis=2).mean(1) * 1000
        sh_still = sh[still[i]]
        err, lagd = [], {}
        for traj in trajs:
            m = ok & ~still & (td > traj.t0 + 0.2) & (td < traj.t1 - 0.2)
            if m.sum() < 20:
                continue
            T = np.array([corners_of(traj.at(x)) for x in td[m]])
            err.append(np.linalg.norm(C[m] - T, axis=2).mean(1) * 1000)
            for tau in range(-20, 162, 4):
                Tt = np.array([corners_of(traj.at(x - tau / 1000)) for x in td[m]])
                lagd.setdefault(tau, []).append(np.linalg.norm(C[m] - Tt, axis=2).mean(1) * 1000)
        err = np.concatenate(err) if err else np.zeros(0)
        lag = None
        if lagd:
            med = {k: float(np.median(np.concatenate(v))) for k, v in lagd.items()}
            lag = min(med, key=med.get)
        out[name] = dict(still_s=float(sum(b - a_ for a_, b in runs) / 90), still_spread=sp, still_offset=off, still_shake=sh_still,
                         moving_err=err, lag_ms=lag)
    return out


def pc(x, q):
    return float(np.percentile(x, q)) if len(x) else float('nan')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('poses')
    ap.add_argument('imu')
    ap.add_argument('--set', action='append', default=[], metavar='K=V', help='ImuPoseFilter argument')
    ap.add_argument('--imu-shift', type=float, default=0.0)
    ap.add_argument('--lead', type=float, default=0.03, help="camera-only: live's --lead")
    ap.add_argument('--fused-lead', type=float, default=0.02)
    ap.add_argument('--display-ms', type=float, default=20.0)
    ap.add_argument('--still-dps', type=float, default=8.0)
    ap.add_argument('--still-g', type=float, default=0.05)
    ap.add_argument('--still-min-s', type=float, default=1.0)
    ap.add_argument('--truth-sigma', type=float, default=0.07,
                    help='smoothing of the camera poses for the moving score (s; 3 poses a side at 15 Hz)')
    ap.add_argument('--json')
    a = ap.parse_args(argv)
    a.fusion = {k: float(v) for k, v in (s.split('=', 1) for s in a.set)}
    log = ImuLog(a.imu)
    runs = load_runs(a.poses)
    poses = max(runs, key=len)
    ticks, D, src, cams, stats = replay(poses, log, a)
    s = score(ticks, D, cams, log, a)
    summary = {'fusion': a.fusion, 'stats': stats,
               'raw_still_spread_rms_mm': float(np.sqrt(np.mean(s['raw']['still_spread'] ** 2)))
               if len(s['raw']['still_spread']) else None}
    print('raw camera poses, still: spread rms %.2f mm p90 %.2f mm (%d poses)'
          % (summary['raw_still_spread_rms_mm'] or float('nan'), pc(s['raw']['still_spread'], 90),
             len(s['raw']['still_spread'])))
    for k in ('camera', 'fused'):
        m = s[k]
        sp = m['still_spread']
        row = dict(still_s=m['still_s'], spread_rms=float(np.sqrt(np.mean(sp ** 2))) if len(sp) else None,
                   spread_p90=pc(sp, 90), offset_med=pc(m['still_offset'], 50),
                   offset_p90=pc(m['still_offset'], 90), shake_still_med=pc(m['still_shake'], 50),
                   shake_still_p90=pc(m['still_shake'], 90), moving_err_med=pc(m['moving_err'], 50),
                   moving_err_p90=pc(m['moving_err'], 90), lag_ms=m['lag_ms'])
        summary[k] = row
        print('%-7s still %5.1f s: spread rms %.2f p90 %.2f mm, offset med %.2f p90 %.2f mm, shake med %.3f p90 %.3f mm | moving: err med %.2f '
              'p90 %.2f mm, lag %s ms' % (k, row['still_s'], row['spread_rms'] or float('nan'), row['spread_p90'],
                                         row['offset_med'], row['offset_p90'], row['shake_still_med'], row['shake_still_p90'], row['moving_err_med'],
                                         row['moving_err_p90'], row['lag_ms']))
    print('fusion', stats)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()

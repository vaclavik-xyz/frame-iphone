#!/usr/bin/env python3
"""Camera-only against camera + phone IMU, on real recorded phone motion, without a phone.

The motion is a live session's tracker poses (`fip.live --pose-log`) smoothed non-causally
(fip.imu_synth.Trajectory.from_poses, sigma 30 ms): the way a real hand moved the phone,
minus the tracker's noise. On it, causally and on live's clock:

- **camera**: a pose at every real capture time of the log, ready at its real ready time
  (the log's capture-to-result latency), either the log's own raw pose (`--camera real`:
  the tracker's real noise and outliers, but also any motion faster than the smoothing) or
  the smooth motion plus Gaussian noise of KalmanPoseFilter's sigmas (`--camera synth`);
- **IMU** (fip.imu_synth.ImuModel): `--rate` Hz, gyro and accelerometer noise and bias,
  a phone clock with an offset and a drift, `--batch` samples a packet, Wi-Fi delay
  (`--net-ms` plus an exponential tail, 1% of packets 50 ms late) and `--loss`; the clock
  is synced from simulated pings through fip.imu.fit_clock with the same delays (the
  uplink `--asym-ms` slower, which the sync cannot see);
- **render**: 90 Hz ticks; camera-only draws KalmanPoseFilter.predict(tick + `--lead`) as
  live does; fused draws ImuPoseFilter.predict(tick + `--fused-lead`).

Scored against the motion at display time (tick + `--display-ms`, unverified): corner error
(median and p90, all ticks and moving ticks), **lag** (the delay tau at which the drawn pose
matches the motion best, moving ticks), and **shake** (corner second difference between
ticks, median and p90; and the motion's own).

usage: python tools/imu_sim.py POSES.jsonl [--camera real|synth] [--rate 100] [--loss 0.02]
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
from fip.geom import rodrigues  # noqa: E402
from fip.imu import ImuBuffer, fit_clock  # noqa: E402
from fip.imu_synth import ImuModel, Trajectory  # noqa: E402
from fip.pose_noise import corners_of  # noqa: E402
from tools.render_lag import load_runs  # noqa: E402


class Net:
    """One-way Wi-Fi delays (s): base + exponential tail, a few late spikes."""

    def __init__(self, base_ms, tail_ms, spike=0.01, seed=0):
        self.base, self.tail, self.spike = base_ms / 1000, tail_ms / 1000, spike
        self.rng = np.random.default_rng(seed)

    def delay(self, extra=0.0):
        d = self.base + extra + self.rng.exponential(self.tail)
        if self.rng.random() < self.spike:
            d += 0.05
        return d


def imu_stream(traj, model: ImuModel, a, net: Net, rng):
    """[(arrival time, rows)] of the packets that arrive, in arrival order."""
    ts = np.arange(traj.t0, traj.t1, 1 / model.rate_hz)
    rows = np.array([model.sample(traj, t) for t in ts])
    out = []
    for i in range(0, len(ts) - a.batch + 1, a.batch):
        sent = ts[i + a.batch - 1] + 0.001                  # handler delay after the last sample
        if rng.random() < a.loss:
            continue
        out.append((sent + net.delay(a.asym_ms / 1000), rows[i:i + a.batch]))
    out.sort(key=lambda x: x[0])
    return out


def ping_fits(traj, model, net: Net, a):
    """[(time the fit is available, ClockFit)] from 10 Hz pings, refitted every second."""
    t1s, t2s, t3s, t4s = [], [], [], []
    fits = []
    t = traj.t0 - 5.0                                       # the sync ran a few seconds before
    while t < traj.t1:
        down, up = net.delay(), net.delay(a.asym_ms / 1000)
        t1s.append(int(t * 1e9))
        t2s.append(model.phone_time(t + down))
        t3s.append(model.phone_time(t + down + 0.0002))
        t4s.append(int((t + down + 0.0002 + up) * 1e9))
        if len(t1s) % 10 == 0:
            keep = [i for i in range(len(t1s)) if t4s[-1] - t4s[i] < 60e9]
            fits.append((t4s[-1] / 1e9, fit_clock(np.array(t1s)[keep], np.array(t2s)[keep],
                                                  np.array(t3s)[keep], np.array(t4s)[keep])))
        t += 0.1
    return fits


def camera_poses(traj, run, a, rng):
    """[(ready time, capture time, pose, kind)] of the run's results inside the trajectory."""
    out = []
    for r in run:
        if r.get('world') is None:
            continue
        tc, tdone = r['t_ns'] / 1e9, r['t_done_ns'] / 1e9
        if not traj.t0 <= tc <= traj.t1:
            continue
        if a.camera == 'real':
            M = np.asarray(r['world'], float)
        else:
            M = traj.at(tc)
            R = M[:3, :3]
            k = 2.0 if r.get('kind') == 'mono' else 1.0
            M[:3, 3] += R @ (rng.normal(0, 1, 3) * k * np.array([0.0006, 0.0006, 0.0015]))
            M[:3, :3] = rodrigues(R @ (rng.normal(0, 1, 3) * k * np.radians([1.5, 1.5, 0.5]))) @ R
        out.append((tdone, tc, M, r.get('kind', 'stereo')))
    out.sort(key=lambda x: x[0])
    return out


def run_segment(traj, run, a, seed):
    rng = np.random.default_rng(seed)
    model = ImuModel(rate_hz=a.rate, gyro_noise_dps=a.gyro_noise, gyro_bias_dps=a.gyro_bias,
                     acc_noise_g=a.acc_noise, acc_bias_g=a.acc_bias, clock_offset_s=-1234.5,
                     clock_drift_ppm=a.drift, seed=seed)
    net = Net(a.net_ms, a.tail_ms, seed=seed)
    packets = imu_stream(traj, model, a, net, rng)
    fits = ping_fits(traj, model, net, a)
    cams = camera_poses(traj, run, a, rng)
    buf = ImuBuffer(capacity=1 << 16, shift_s=a.imu_shift / 1000)
    fused = ImuPoseFilter(buf, **a.fusion)
    camonly = KalmanPoseFilter()
    ip = fp = cp = 0
    res = {'camera': [], 'fused': []}
    for tr in np.arange(traj.t0 + 1.0, traj.t1 - 0.1, 1 / 90):
        while fp < len(fits) and fits[fp][0] <= tr:
            buf.set_fit(fits[fp][1])
            fp += 1
        while ip < len(packets) and packets[ip][0] <= tr:
            buf.add(packets[ip][1], int(packets[ip][0] * 1e9))
            ip += 1
        while cp < len(cams) and cams[cp][0] <= tr:
            _, tc, M, kind = cams[cp]
            fused.update(tc, M, kind)
            camonly.update(tc, M, kind)
            cp += 1
        td = tr + a.display_ms / 1000
        for name, M in (('camera', camonly.predict(tr + a.lead)), ('fused', fused.predict(tr + a.fused_lead))):
            res[name].append((td, None if M is None else corners_of(M), name == 'fused' and fused.source == 'fused'))
    return res, fused.stats


def score(traj, ticks, moving=0.1, taus=np.arange(-40, 162, 2)):
    td = np.array([x[0] for x in ticks])
    ok = np.array([x[1] is not None for x in ticks])
    D = np.array([x[1] if x[1] is not None else np.zeros((4, 3)) for x in ticks])
    T = np.array([corners_of(traj.at(x)) for x in td])
    err = np.linalg.norm(D - T, axis=2).mean(1) * 1000
    v = np.array([np.linalg.norm(traj.at(x + 0.005)[:3, 3] - traj.at(x - 0.005)[:3, 3]) / 0.01 for x in td])
    w = np.array([np.linalg.norm(traj.rates(x)[0]) for x in td])
    mov = ok & ((v > moving) | (w > np.radians(30)))
    lag_err = {}
    if mov.sum() > 20:
        for tau in taus:
            Tt = np.array([corners_of(traj.at(x - tau / 1000)) for x in td[mov]])
            lag_err[int(tau)] = float(np.median(np.linalg.norm(D[mov] - Tt, axis=2).mean(1) * 1000))
    lag = min(lag_err, key=lag_err.get) if lag_err else None
    i = np.flatnonzero(ok[1:-1] & ok[:-2] & ok[2:]) + 1
    sh = np.linalg.norm(D[i + 1] - 2 * D[i] + D[i - 1], axis=2).mean(1) * 1000
    sht = np.linalg.norm(T[i + 1] - 2 * T[i] + T[i - 1], axis=2).mean(1) * 1000
    return dict(ticks=int(ok.sum()), moving=int(mov.sum()), err=err[ok], err_mov=err[mov], lag=lag,
                shake=sh, shake_truth=sht, still=~mov[i])


def summarise(parts):
    cat = lambda k: np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)  # noqa: E731
    err, mov, sh, sht, still = cat('err'), cat('err_mov'), cat('shake'), cat('shake_truth'), cat('still')
    lags = [p['lag'] for p in parts if p['lag'] is not None]
    w = [p['moving'] for p in parts if p['lag'] is not None]
    pc = lambda x, q: float(np.percentile(x, q)) if len(x) else float('nan')  # noqa: E731
    return dict(ticks=int(len(err)), moving=int(len(mov)),
                err_med=pc(err, 50), err_p90=pc(err, 90), mov_med=pc(mov, 50), mov_p90=pc(mov, 90),
                lag_ms=float(np.average(lags, weights=w)) if lags else float('nan'),
                shake_med=pc(sh, 50), shake_p90=pc(sh, 90), shake_still_p90=pc(sh[still.astype(bool)], 90),
                shake_truth_med=pc(sht, 50))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('poses', nargs='+')
    ap.add_argument('--camera', choices=('real', 'synth'), default='synth')
    ap.add_argument('--rate', type=float, default=100.0)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--loss', type=float, default=0.02)
    ap.add_argument('--net-ms', type=float, default=3.0, help='one-way Wi-Fi delay floor')
    ap.add_argument('--tail-ms', type=float, default=4.0, help='mean of its exponential tail')
    ap.add_argument('--asym-ms', type=float, default=2.0, help='uplink slower by this (a clock-sync bias of half)')
    ap.add_argument('--drift', type=float, default=20.0, help='phone clock drift, ppm')
    ap.add_argument('--gyro-noise', type=float, default=0.15, help='deg/s per sample')
    ap.add_argument('--gyro-bias', type=float, default=0.3, help='deg/s')
    ap.add_argument('--acc-noise', type=float, default=0.01, help='g per sample')
    ap.add_argument('--acc-bias', type=float, default=0.01, help='g')
    ap.add_argument('--imu-shift', type=float, default=0.0, help='ms added to IMU times in the filter')
    ap.add_argument('--lead', type=float, default=0.03, help="camera-only: live's --lead")
    ap.add_argument('--fused-lead', type=float, default=0.02)
    ap.add_argument('--display-ms', type=float, default=20.0)
    ap.add_argument('--set', action='append', default=[], metavar='K=V', help='ImuPoseFilter argument')
    ap.add_argument('--min-s', type=float, default=3.0, help='skip smooth stretches shorter than this')
    ap.add_argument('--max-segments', type=int, default=40)
    ap.add_argument('--json', help='write the summary here')
    a = ap.parse_args(argv)
    a.fusion = {k: float(v) for k, v in (s.split('=', 1) for s in a.set)}
    parts = {'camera': [], 'fused': []}
    stats = []
    nseg = 0
    for path in a.poses:
        for run in load_runs(path):
            posed = [r for r in run if r.get('world') is not None]
            if len(posed) < 60:
                continue
            posed.sort(key=lambda r: r['t_ns'])
            trajs = Trajectory.from_poses(np.array([r['t_ns'] / 1e9 for r in posed]),
                                          [np.asarray(r['world']) for r in posed])
            for tr in trajs:
                if tr.t1 - tr.t0 < a.min_s or nseg >= a.max_segments:
                    continue
                res, st = run_segment(tr, run, a, seed=nseg)
                stats.append(st)
                for k in parts:
                    parts[k].append(score(tr, res[k]))
                nseg += 1
    out = {'segments': nseg, 'seconds': None, 'args': {k: v for k, v in vars(a).items() if k not in ('poses',)}}
    for k in parts:
        out[k] = summarise(parts[k])
    out['fusion_stats'] = {k: int(sum(s[k] for s in stats)) for k in stats[0]} if stats else {}
    for k in ('camera', 'fused'):
        m = out[k]
        print('%-7s err %.2f / %.2f mm  moving %.2f / %.2f mm  lag %4.0f ms  shake %.3f / %.3f mm (still p90 %.3f; '
              'motion %.3f)  ticks %d (%d moving)' % (k, m['err_med'], m['err_p90'], m['mov_med'], m['mov_p90'],
                                                     m['lag_ms'], m['shake_med'], m['shake_p90'], m['shake_still_p90'],
                                                     m['shake_truth_med'], m['ticks'], m['moving']))
    print('segments %d, fusion %s' % (nseg, out['fusion_stats']))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""How far behind the real phone a live session drew the overlay: lag and shake per session.

Reads `fip.live --pose-log` and `--render-log` (both may hold several runs appended; a run
ends where the clock jumps back or pauses for over 30 s). The phone's motion is the tracker's
raw poses smoothed non-causally (Gaussian-weighted line fit, sigma `--truth-sigma`), read
at each render tick's display time (tick + `--display-ms`, unverified). For each run:

- **lag**: the delay tau (ms) for which the drawn pose best matches the motion tau earlier,
  over ticks where the phone moves faster than `--moving` m/s (median corner distance,
  scanned in 2 ms steps). 0 means the overlay sits where the phone is when it is shown.
- **err@0 / err@lag**: that median corner distance (mm) at tau = 0 and at the best tau.
- **shake**: median corner second difference between consecutive ticks (mm), drawn and
  of the smoothed motion itself, over all shown ticks with truth.
- tracker rate, capture-to-result latency.

The truth is made of the tracker's own poses, so detection errors are invisible here: this
measures what the filter and the prediction add (lag, overshoot, shake).

usage: python tools/render_lag.py POSES.jsonl RENDER.jsonl [--display-ms 20] [--moving 0.1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.pose_noise import corners_of, gaussian_average  # noqa: E402


def load_runs(path: str, gap_s: float = 30.0) -> list[list[dict]]:
    """JSON lines split into runs where t_ns goes back or pauses longer than gap_s."""
    runs: list[list[dict]] = []
    last = None
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # a live log read while it is written
                continue
            t = int(r['t_ns'])
            if last is None or t < last or t - last > gap_s * 1e9:
                runs.append([])
            runs[-1].append(r)
            last = t
    return runs


class Motion:
    """The smoothed raw poses as corners, readable at any time inside densely posed stretches."""

    def __init__(self, poses: list[dict], sigma: float):
        posed = [r for r in poses if r.get('world') is not None]
        self.t = np.array([r['t_ns'] / 1e9 for r in posed])
        self.C = np.array([corners_of(np.asarray(r['world'])) for r in posed]) if posed else np.zeros((0, 4, 3))
        self.sigma = sigma

    def at(self, x: float):
        if len(self.t) < 4:
            return None
        return gaussian_average(self.t, self.C, x, self.sigma, linear=True)


def score_run(poses: list[dict], renders: list[dict], display_ms=20.0, sigma=0.04, moving=0.1,
              taus_ms=np.arange(-40, 202, 2)) -> dict | None:
    mo = Motion(poses, sigma)
    if len(mo.t) < 20:
        return None
    ticks = [r for r in renders if r.get('shown') and r.get('drawn') is not None
             and mo.t[0] <= r['t_ns'] / 1e9 <= mo.t[-1]]
    if len(ticks) < 50:
        return None
    td = np.array([r['t_ns'] / 1e9 for r in ticks]) + display_ms / 1000
    D = np.array([corners_of(np.asarray(r['drawn'])) for r in ticks])
    T0 = [mo.at(x) for x in td]
    ok = np.array([c is not None for c in T0])
    # speed of the motion at display time (centre, m/s) from a 20 ms central difference
    spd = np.full(len(td), np.nan)
    for i, x in enumerate(td):
        if not ok[i]:
            continue
        a, b = mo.at(x - 0.01), mo.at(x + 0.01)
        if a is not None and b is not None:
            spd[i] = np.linalg.norm(b.mean(0) - a.mean(0)) / 0.02
    mov = ok & (spd > moving)
    errs = {}
    idx = np.flatnonzero(mov)
    if len(idx) >= 20:
        for tau in taus_ms:
            e = []
            for i in idx:
                T = mo.at(td[i] - tau / 1000)
                if T is not None:
                    e.append(np.linalg.norm(D[i] - T, axis=1).mean() * 1000)
            if len(e) >= 20:
                errs[int(tau)] = float(np.median(e))
    lag = min(errs, key=errs.get) if errs else None
    # shake: second difference over consecutive ticks (both drawn and truth), all shown ticks with truth
    t_tick = td - display_ms / 1000
    sh_d, sh_t = [], []
    for i in range(1, len(td) - 1):
        if not (ok[i - 1] and ok[i] and ok[i + 1]):
            continue
        if t_tick[i + 1] - t_tick[i - 1] > 0.03:          # not consecutive 90 Hz ticks
            continue
        sh_d.append(np.linalg.norm(D[i + 1] - 2 * D[i] + D[i - 1], axis=1).mean() * 1000)
        sh_t.append(np.linalg.norm(T0[i + 1] - 2 * T0[i] + T0[i - 1], axis=1).mean() * 1000)
    tp = np.array([r['t_ns'] for r in poses if r.get('world') is not None]) / 1e9
    lat = np.array([(r['t_done_ns'] - r['t_ns']) / 1e6 for r in poses if r.get('world') is not None])
    dp = np.diff(tp)
    return {
        'start_s': float(mo.t[0]), 'dur_s': float(mo.t[-1] - mo.t[0]),
        'posed': int(len(tp)), 'pose_hz': float(1 / np.median(dp[dp < 0.1])) if (dp < 0.1).any() else None,
        'latency_ms': (float(np.median(lat)), float(np.percentile(lat, 90))),
        'ticks': int(ok.sum()), 'moving_ticks': int(mov.sum()),
        'lag_ms': lag, 'err0_mm': errs.get(0), 'err_lag_mm': errs.get(lag) if lag is not None else None,
        'shake_drawn_mm': float(np.median(sh_d)) if sh_d else None,
        'shake_drawn_p90_mm': float(np.percentile(sh_d, 90)) if sh_d else None,
        'shake_truth_mm': float(np.median(sh_t)) if sh_t else None,
    }


def match_runs(pose_runs, render_runs):
    """Pairs of (poses, renders) runs that overlap in time."""
    out = []
    for p in pose_runs:
        a, b = p[0]['t_ns'], p[-1]['t_ns']
        rs = [r for r in render_runs if r[0]['t_ns'] < b and r[-1]['t_ns'] > a]
        if rs:
            out.append((p, [x for r in rs for x in r]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('poses')
    ap.add_argument('render')
    ap.add_argument('--display-ms', type=float, default=20.0, help='tick to photons, ms (unverified)')
    ap.add_argument('--truth-sigma', type=float, default=0.04, help='s')
    ap.add_argument('--moving', type=float, default=0.1, help='m/s: ticks scored for lag')
    ap.add_argument('--min-s', type=float, default=20.0, help='skip runs shorter than this (s)')
    a = ap.parse_args(argv)
    for poses, renders in match_runs(load_runs(a.poses), load_runs(a.render)):
        m = score_run(poses, renders, a.display_ms, a.truth_sigma, a.moving)
        if m is None or m['dur_s'] < a.min_s:
            continue
        print(json.dumps(m))


if __name__ == '__main__':
    main()

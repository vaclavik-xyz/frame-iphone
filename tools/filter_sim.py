#!/usr/bin/env python3
"""Replay a live session's tracker poses through pose filter variants: shake against accuracy.

The live overlay's shake is what the filter and the prediction let through of the tracker's
pose noise. This replays `fip.live --pose-log` (every tracker result, with capture and
ready times) on live's clock: render ticks at 90 Hz, each result fed to the filter when it
was ready, the overlay drawn at predict(tick + lead), shown while the last pose is younger
than hold. Two numbers per variant, over the ticks inside densely posed stretches:

- **error**: mean corner distance (mm) of the drawn pose from a non-causal Gaussian
  average of the raw poses (sigma `--truth-sigma`) at display time (tick + display_ms).
  The truth is the raw poses themselves smoothed, so it measures lag and overshoot
  against what the tracker saw, not the tracker's own errors.
- **shake**: corner second difference between consecutive ticks (mm per tick^2), the
  part of the drawn motion that is not smooth.

Each pose is fed with its kind (stereo / mono), which KalmanPoseFilter weighs by.

usage: python tools/filter_sim.py POSES.jsonl [--filter-class kalman] [--set rot_beta=1 ...] [--grid]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.filter import FILTERS, make_filter  # noqa: E402
from fip.pose import DEFAULT_SIZE, model_corners  # noqa: E402

TICK_S = 1 / 90


def load(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return [(r['t_ns'] / 1e9, r['t_done_ns'] / 1e9, None if r['world'] is None else np.array(r['world']),
             r.get('kind', 'stereo')) for r in rows]


def corners_of(M):
    return model_corners(DEFAULT_SIZE) @ M[:3, :3].T + M[:3, 3]


def truth_at(times, posed, sigma):
    """Gaussian-weighted average of the raw poses around each time (None where too sparse)."""
    t = np.array([p[0] for p in posed])
    C = np.array([corners_of(p[2]) for p in posed])      # (N, 4, 3), averaging corners keeps it simple
    out = []
    for x in times:
        lo, hi = np.searchsorted(t, [x - 2 * sigma, x + 2 * sigma])
        if hi - lo < 4 or t[lo] > x - sigma or t[hi - 1] < x + sigma:
            out.append(None)
            continue
        w = np.exp(-0.5 * ((t[lo:hi] - x) / sigma) ** 2)
        out.append((w[:, None, None] * C[lo:hi]).sum(0) / w.sum())
    return out


def simulate(results, params, lead=0.03, hold=0.8, display_ms=20.0, truth_sigma=0.05, filter_class='oneeuro'):
    f = make_filter(filter_class, **params)
    posed = [r for r in results if r[2] is not None]
    t0, t1 = results[0][1], results[-1][1]
    ticks = np.arange(t0, t1, TICK_S)
    order = sorted(results, key=lambda r: r[1])
    k = 0
    last_pose_t = None
    drawn = []
    for tk in ticks:
        while k < len(order) and order[k][1] <= tk:
            tc, _, M, kind = order[k]
            if M is not None:
                f.update(tc, M, kind=kind)
                last_pose_t = tc
            k += 1
        if last_pose_t is not None and tk - last_pose_t < hold:
            M = f.predict(tk + lead)
            drawn.append(None if M is None else corners_of(M))
        else:
            drawn.append(None)
    truth = truth_at(ticks + display_ms / 1000, posed, truth_sigma)
    err, shake = [], []
    for i in range(1, len(ticks) - 1):
        if truth[i] is None or drawn[i] is None:
            continue
        err.append(np.linalg.norm(drawn[i] - truth[i], axis=1).mean() * 1000)
        if drawn[i - 1] is not None and drawn[i + 1] is not None:
            shake.append(np.linalg.norm(drawn[i + 1] - 2 * drawn[i] + drawn[i - 1], axis=1).mean() * 1000)
    err, shake = np.array(err), np.array(shake)
    return {
        'ticks': len(err),
        'err_med': float(np.median(err)), 'err_p90': float(np.percentile(err, 90)),
        'shake_med': float(np.median(shake)), 'shake_p90': float(np.percentile(shake, 90)),
    }


def parse_set(items):
    out = {}
    for s in items:
        k, v = s.split('=', 1)
        out[k] = float(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('poses')
    ap.add_argument('--set', action='append', default=[], metavar='K=V', help='pose filter argument')
    ap.add_argument('--filter-class', choices=sorted(FILTERS), default='oneeuro')
    ap.add_argument('--lead', type=float, default=0.03)
    ap.add_argument('--hold', type=float, default=0.8)
    ap.add_argument('--truth-sigma', type=float, default=0.05, help='s, the truth smoother')
    ap.add_argument('--grid', action='store_true', help='sweep the One Euro rotation and position filter')
    a = ap.parse_args(argv)
    results = load(a.poses)
    base = parse_set(a.set)
    variants = [base]
    if a.grid:
        variants = []
        for rb, rc, b, mc in itertools.product((4.0, 1.0, 0.3), (0.8, 0.4), (15.0, 5.0), (1.0, 0.5)):
            variants.append({**base, 'rot_beta': rb, 'rot_min_cutoff': rc, 'beta': b, 'min_cutoff': mc})
    for p in variants:
        m = simulate(results, p, lead=a.lead, hold=a.hold, truth_sigma=a.truth_sigma, filter_class=a.filter_class)
        print(json.dumps(p), '-> err %.2f / %.2f mm  shake %.3f / %.3f mm  (%d ticks)' % (
            m['err_med'], m['err_p90'], m['shake_med'], m['shake_p90'], m['ticks']), flush=True)


if __name__ == '__main__':
    main()

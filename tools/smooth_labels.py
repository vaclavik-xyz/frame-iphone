"""Smooth pseudo-labels over time (tools/dark_labels.py output): each set's pose stereo-fitted
on its own jitters (still-desk take, 2026-12-15: 2.5 deg / 4.5 mm median from one set to the
next, the tracker 1.5 deg / 2.2 mm, docs/network.md), which a benchmark against them counts
as miss. Per labelled set, over the labelled sets within +-window (consecutive, no gap
larger than 2 sets): position from a straight-line fit in time (keeps motion), rotation the
chordal mean (top ends aligned). The outline is projected again into each camera.

usage: python tools/smooth_labels.py REC|VIEWS LABELS.jsonl OUT.jsonl [--window 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.geom import angle_deg  # noqa: E402
from fip.pose import DEFAULT_SIZE  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.sources.views import ViewsSource, is_views_dir  # noqa: E402
from fip.tracker import SIDE  # noqa: E402
from tools.nn_labels import project  # noqa: E402


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(sum(Rs))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def smooth(labs, window=3):
    by_i = {lab['i']: lab for lab in labs}
    out = []
    for lab in labs:
        i = lab['i']
        idx = [i]
        for step in (-1, 1):
            j, last = i, i
            while abs(j - i) < window + 2:
                j += step
                if j in by_i:
                    if abs(j - last) > 2 or abs(j - i) > window:
                        break
                    idx.append(j)
                    last = j
        W0 = np.array(lab['world'])
        Rs, ts, ps = [], [], []
        for j in sorted(idx):
            W = np.array(by_i[j]['world'])
            R = W[:3, :3]
            if angle_deg(R, W0[:3, :3]) > 90:
                R = R @ np.diag([-1.0, -1.0, 1.0])
            Rs.append(R)
            ts.append((by_i[j]['t_ns'] - lab['t_ns']) / 1e9)
            ps.append(W[:3, 3])
        W = W0.copy()
        if len(idx) >= 3:
            ts, ps = np.array(ts), np.array(ps)
            A = np.stack([np.ones_like(ts), ts], axis=1)
            coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
            W[:3, 3] = coef[0]
            W[:3, :3] = chordal_mean(Rs)
        out.append((lab, W, len(idx)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('labels')
    ap.add_argument('out')
    ap.add_argument('--window', type=int, default=3)
    a = ap.parse_args()
    src = ViewsSource(a.rec) if is_views_dir(a.rec) else RecordingSource(a.rec)
    cams = src.cameras()
    with open(a.labels) as f:
        labs = [json.loads(line) for line in f if line.strip()]
    n = 0
    with open(a.out, 'w') as f:
        for lab, W, k in smooth(labs, a.window):
            fs = src.read(lab['i'])
            fr = fs.frames.get(SIDE[0]) or fs.frames.get(SIDE[1])
            if fr is None or fr.head_pose is None:
                continue
            s = lab['scale']
            corners, vis = project(cams, fr.head_pose, W, (DEFAULT_SIZE[0] * s, DEFAULT_SIZE[1] * s))
            rec = dict(lab, world=W.tolist(), corners=corners, vis=vis, smoothed=k)
            f.write(json.dumps(rec) + '\n')
            n += 1
    print('%s: %d labels smoothed (window +-%d) -> %s' % (os.path.basename(a.rec.rstrip('/')), n, a.window, a.out))


if __name__ == '__main__':
    main()

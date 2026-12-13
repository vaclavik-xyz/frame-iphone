"""Fit the camera-to-head time shift from a live run with a still phone and a turning head.

fip.live --log FILE --head-log HEADS logs, per tracker result, the phone's world position
computed with the head pose at the frame's capture time, and every head pose. If the
capture stamps are off from the head poses' clock by d, a still phone seen while the head
turns wanders in the world in step with the head's angular speed. This re-places each
result with the head pose at t + d instead (phone_head = H(t)^-1 world; world' = H(t+d)
phone_head) and reports how much the still phone wanders for each d.

usage: python tools/time_shift.py LIVE.csv HEADS.jsonl [--from S] [--to S] [--still-mm 30]
  --from/--to: seconds since the log's first line; default: the longest stretch where the
  phone stays within --still-mm of that stretch's median position.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fip.source import PoseHistory  # noqa: E402


def load_live(path):
    t, p = [], []
    for line in open(path):
        r = line.strip().split(',')
        if len(r) < 5:
            continue
        t.append(int(r[0]))
        p.append([float(r[2]), float(r[3]), float(r[4])])
    return np.array(t), np.array(p)


def still_stretch(t, p, still_m, min_s=5.0):
    """Longest run of results within still_m of the position most results are near."""
    step = max(1, len(p) // 2000)
    s = p[::step]
    counts = [(np.linalg.norm(s - q, axis=1) < still_m).sum() for q in s]
    anchor = s[int(np.argmax(counts))]
    near = np.linalg.norm(p - anchor, axis=1) < still_m
    best, i = (0, 0), None
    for k, ok in enumerate(np.r_[near, False]):
        if ok and i is None:
            i = k
        elif not ok and i is not None:
            if (t[k - 1] - t[i]) / 1e9 >= min_s and k - i > best[1] - best[0]:
                best = (i, k)
            i = None
    return best


def wander(t, p, heads, shift_ns):
    out = []
    for tt, pw in zip(t, p):
        H0, H1 = heads.at(int(tt)), heads.at(int(tt + shift_ns))
        if H0 is None or H1 is None:
            continue
        ph = np.linalg.inv(H0) @ np.r_[pw, 1.0]
        out.append((H1 @ ph)[:3])
    q = np.array(out)
    e = np.linalg.norm(q - np.median(q, axis=0), axis=1) * 1000
    return e, len(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('live')
    ap.add_argument('heads')
    ap.add_argument('--from', dest='t0', type=float)
    ap.add_argument('--to', dest='t1', type=float)
    ap.add_argument('--still-mm', type=float, default=30.0)
    a = ap.parse_args()
    t, p = load_live(a.live)
    heads = PoseHistory.from_jsonl(a.heads)
    rel = (t - t[0]) / 1e9
    if a.t0 is not None or a.t1 is not None:
        m = (rel >= (a.t0 or 0)) & (rel <= (a.t1 if a.t1 is not None else np.inf))
    else:
        i, j = still_stretch(t, p, a.still_mm / 1000)
        m = np.zeros(len(t), bool)
        m[i:j] = True
    t, p = t[m], p[m]
    print('still stretch: %.1f-%.1f s, %d results' % ((t[0] - t[0]) / 1e9 + rel[m][0], rel[m][-1], len(t)))
    rows = []
    for ms in np.arange(-40, 41, 2):
        e, n = wander(t, p, heads, ms * 1e6)
        rows.append((ms, np.median(e), np.percentile(e, 90), e.max(), n))
        print('shift %+4d ms  wander median %5.2f  p90 %5.2f  max %5.2f mm  (%d)' % rows[-1])
    best = min(rows, key=lambda r: r[2])
    print('best (lowest p90): %+d ms' % best[0])


if __name__ == '__main__':
    main()

"""Phase 1, step 1: how often and how well the side cameras see a phone-sized lit quad.

For each sampled set, the bright patches of slam_left and slam_right (screen_survey.patches)
are paired by triangulating their centres. A pair counts as a phone candidate when the two
rays nearly meet (``--max-miss``), the point is 0.12-1.0 m from the head, and the patch's
long and short sides, measured in metres from the rays at that distance, are phone-like
(``--long``, ``--short`` ranges). Static screens in the room (laptops, monitors) are bigger or
further away. This is a measuring tool: the detector of step 2 will use the quad's corners.

Prints per take: share of sets with a candidate, its distance, its size in mm, pixel size,
fill, solidity, whether its hull simplified to 4 corners, and the share of saturated pixels.

usage: python tools/phone_stats.py REC... [--every N] [--csv OUT.csv]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fip.sources.recording import RecordingSource  # noqa: E402
from screen_survey import patches  # noqa: E402


def closest_point(o1, d1, o2, d2):
    """Midpoint of the shortest segment between two rays, and its length."""
    w = o1 - o2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None, np.inf
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    if s <= 0 or t <= 0:
        return None, np.inf
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def sides_m(cam, p, X):
    """Long and short side of patch p in metres, at the 3D point X (head frame)."""
    rect = cv2.minAreaRect(p['contour'])
    box = cv2.boxPoints(rect)
    r = cam.rays(box)
    dist = np.linalg.norm(X - cam.origin)
    e = [float(np.arccos(np.clip(r[i] @ r[(i + 1) % 4], -1, 1))) * dist for i in range(4)]
    a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    return max(a, b), min(a, b)


def analyse(rec, every, a, rows):
    src = RecordingSource(rec, use_poses=False)
    cams = src.cameras()
    L, R = cams['slam_left'], cams['slam_right']
    masks = {k: cams[k].lens_mask(80) for k in ('slam_left', 'slam_right')}
    take = os.path.basename(rec.rstrip('/'))
    n = found = 0
    stats = []
    for i in range(0, len(src), every):
        fs = src.read(i)
        if 'slam_left' not in fs.frames or 'slam_right' not in fs.frames:
            continue
        n += 1
        pl, _ = patches(fs.frames['slam_left'].image, masks['slam_left'])
        pr, _ = patches(fs.frames['slam_right'].image, masks['slam_right'])
        rl = L.rays(np.array([[p['cx'], p['cy']] for p in pl])) if pl else []
        rr = R.rays(np.array([[p['cx'], p['cy']] for p in pr])) if pr else []
        best = None
        for i_l, p in enumerate(pl):
            for i_r, q in enumerate(pr):
                X, miss = closest_point(L.origin, rl[i_l], R.origin, rr[i_r])
                if X is None or miss > a.max_miss:
                    continue
                dist = float(np.linalg.norm(X))
                if not 0.12 < dist < 1.0:
                    continue
                ll, sl = sides_m(L, p, X)
                lr, sr = sides_m(R, q, X)
                lo, so = (ll + lr) / 2, (sl + sr) / 2
                if not (a.long[0] < lo < a.long[1] and a.short[0] < so < a.short[1]):
                    continue
                score = miss + abs(lo - 0.16) + abs(so - 0.075)
                if best is None or score < best[0]:
                    best = (score, dist, miss, lo, so, p, q)
        if best is None:
            continue
        found += 1
        _, dist, miss, lo, so, p, q = best
        for side, pp in (('L', p), ('R', q)):
            stats.append(dict(cx=pp['cx'], cy=pp['cy'], dist=dist, miss=miss, long_mm=lo * 1000, short_mm=so * 1000,
                              px_long=pp['rect_w'], px_short=pp['rect_h'], fill=pp['fill'],
                              solidity=pp['solidity'], quad=pp['corners'] == 4, sat=pp['sat'],
                              mean_in=pp['mean_in'], mean_ring=pp['mean_ring']))
            rows.append(dict(take=take, set=i, cam=side, **stats[-1]))
    print('\n%s: %d of %d sampled sets (%.0f%%) have a stereo phone-sized quad'
          % (take, found, n, 100 * found / max(n, 1)))
    if stats:
        def q(k):
            v = np.array([s[k] for s in stats], float)
            return 'p10 %.3g  median %.3g  p90 %.3g' % tuple(np.percentile(v, [10, 50, 90]))
        for k in ('dist', 'miss', 'long_mm', 'short_mm', 'px_long', 'px_short', 'fill', 'solidity', 'sat',
                  'mean_in', 'mean_ring'):
            print('  %-10s %s' % (k, q(k)))
        print('  4 corners  %.0f%% of views' % (100 * np.mean([s['quad'] for s in stats])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+')
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--max-miss', type=float, default=0.02)
    ap.add_argument('--long', type=float, nargs=2, default=(0.10, 0.22))
    ap.add_argument('--short', type=float, nargs=2, default=(0.04, 0.11))
    ap.add_argument('--csv')
    a = ap.parse_args()
    rows = []
    for r in a.recs:
        analyse(r, a.every, a, rows)
    if a.csv and rows:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()

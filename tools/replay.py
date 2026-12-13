"""Run the tracker over recordings offline and report how it did (phase 1, step 3).

For each recording: how many sets got a stereo pose, a one-camera pose or none; the fitted
size against the model; the corner ray misfit; jumps (consecutive poses within 100 ms that
moved more than 5 cm: not a hand); and, in the world frame when head poses are recorded,
how far the poses spread around their median position (the number that matters for a
phone lying still). Optionally writes overlay sheets: both side cameras with every
candidate (grey), the chosen ones (green) and the fitted screen projected back (magenta,
its "top" end marked).

usage: python tools/replay.py REC... [--every N] [--sheets K] [--out DIR] [--csv FILE]
                                   [--net MODEL.onnx] [--no-lit]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402


def overlay(fs, res, tracker, path):
    tiles = []
    for k in SIDE:
        f = fs.frames.get(k)
        if f is None:
            continue
        img = cv2.cvtColor(f.image, cv2.COLOR_GRAY2BGR)
        cam = tracker.cams[k]
        if res.pose is not None:
            uv, depth = cam.project(res.pose.corners(tracker.size))
            if (depth > 0).all():
                q = np.round(uv).astype(np.int32)
                cv2.polylines(img, [q], True, (255, 0, 255), 1)
                cv2.line(img, tuple(q[1]), tuple(q[2]), (255, 0, 255), 3)     # model +x end
        c = res.chosen.get(k)
        if c is not None:
            cv2.polylines(img, [np.round(c.corners).astype(np.int32)], True, (0, 255, 0), 1)
        tiles.append(img)
    canvas = np.hstack(tiles)
    txt = '%s  cand %s  ' % (res.kind, res.ncand)
    if res.pose is not None:
        txt += 'dist %.2f m  scale %.3f  rms %.2f mrad' % (np.linalg.norm(res.pose.t), res.pose.scale,
                                                         res.pose.rms_rad * 1000)
    cv2.putText(canvas, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.imwrite(path, canvas)


def run(rec, a, rows):
    src = RecordingSource(rec, use_poses=not a.no_poses)
    net = None
    if a.net:
        from fip.screen_net import ScreenNet
        net = ScreenNet(a.net)
    tr = PhoneTracker(src.cameras(), net=net, lit=not a.no_lit)
    take = os.path.basename(rec.rstrip('/'))
    od = os.path.join(a.out, take) if a.out else None
    if od:
        os.makedirs(od, exist_ok=True)
    n = len(src)
    pick = set(int(i) for i in np.linspace(0, n - 1, a.sheets)) if a.sheets and n else set()
    results = []
    for i in range(0, n, a.every):
        fs = src.read(i)
        r = tr.step(fs)
        results.append(r)
        row = dict(take=take, set=i, t_ms=round((r.t_ns - results[0].t_ns) / 1e6, 1), kind=r.kind,
                   cand_l=r.ncand.get('slam_left', 0), cand_r=r.ncand.get('slam_right', 0))
        if r.pose is not None:
            row.update(island=round(r.island, 1), island_turned=int(r.island_turned), steady=int(r.steady), dist=round(float(np.linalg.norm(r.pose.t)), 4), scale=round(r.pose.scale, 4),
                       rms_mrad=round(r.pose.rms_rad * 1000, 3))
            if r.world is not None:
                row.update(wx=r.world[0, 3], wy=r.world[1, 3], wz=r.world[2, 3])
        rows.append(row)
        if od and i in pick:
            overlay(fs, r, tr, os.path.join(od, 'set-%04d.png' % i))
    kinds = [r.kind for r in results]
    tot = len(results)
    print('\n%s: %d sets  stereo %.0f%%  mono %.0f%%  none %.0f%%' % (
        take, tot, 100 * kinds.count('stereo') / tot, 100 * kinds.count('mono') / tot, 100 * kinds.count('none') / tot))
    st = [r for r in results if r.kind == 'stereo']
    if st:
        sc = np.array([r.pose.scale for r in st])
        rm = np.array([r.pose.rms_rad for r in st]) * 1000
        print('  stereo: scale p10 %.3f median %.3f p90 %.3f (outline %.1f x %.1f mm at the median)  rms median %.2f mrad'
              % (*np.percentile(sc, [10, 50, 90]), np.median(sc) * tr.size[0] * 1000, np.median(sc) * tr.size[1] * 1000,
                 np.median(rm)))
    posed = [r for r in results if r.pose is not None]
    if posed:
        isl = np.array([r.island for r in posed])
        print('  island seen in %.0f%% of posed sets; it turned the continuity choice 180 deg in %d'
              % (100 * np.mean(np.abs(isl) >= tr.island_score), sum(r.island_turned for r in posed)))
        print('  acquired without the island (steady): %d times' % sum(r.steady for r in posed))
        print('  acquired without the island (network pair): %d times' % sum(getattr(r, 'by_net', False) for r in posed))
    jumps = 0
    for p, q in zip(posed, posed[1:]):
        if q.t_ns - p.t_ns < 100_000_000:
            A = p.world if p.world is not None else None
            B = q.world if q.world is not None else None
            d = np.linalg.norm(B[:3, 3] - A[:3, 3]) if A is not None and B is not None else np.linalg.norm(q.pose.t - p.pose.t)
            jumps += d > 0.05
    print('  jumps over 5 cm between poses < 100 ms apart: %d of %d' % (jumps, max(len(posed) - 1, 0)))
    W = np.array([r.world[:3, 3] for r in posed if r.world is not None])
    if len(W) >= 5:
        d = np.linalg.norm(W - np.median(W, axis=0), axis=1) * 1000
        print('  world position spread around the median: median %.1f  p90 %.1f  max %.1f mm' % (
            np.median(d), np.percentile(d, 90), d.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--sheets', type=int, default=0)
    ap.add_argument('--out')
    ap.add_argument('--csv')
    ap.add_argument('--no-poses', action='store_true')
    ap.add_argument('--net', help='also the screen network (ONNX), docs/network.md')
    ap.add_argument('--no-lit', action='store_true', help='without the lit-quad detector')
    a = ap.parse_args()
    rows = []
    for r in a.recs:
        run(r, a, rows)
    if a.csv and rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()

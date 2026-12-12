"""How still a phone lying still looks in the world frame, and which frame-time offset makes
it stillest.

Per set: the phone's centre from the stereo pair (tools/phone_stats.py's rule), taken to
the world frame with the head pose at the frame's time plus an offset. A phone that lies
still must stay put however the head moves. Wander that follows head motion means the
pose is taken at the wrong moment (a timestamp offset, or frames older than their
timestamps, the problem phone-screen's camd patch fixed). Scanning the offset finds the
one that keeps it stillest: that is the cameras' effective delay against the pose log.

usage: python tools/still_wander.py REC [--offsets -60:61:5] (ms)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fip.geom import log_rot  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from phone_stats import closest_point, sides_m  # noqa: E402
from screen_survey import patches  # noqa: E402


def centres(src):
    """[(t_ns, X head frame)] of the best stereo phone pair per set."""
    cams = src.cameras()
    L, R = cams['slam_left'], cams['slam_right']
    masks = {k: cams[k].lens_mask(80) for k in ('slam_left', 'slam_right')}
    out = []
    for i in range(len(src)):
        fs = src.read(i)
        fl, fr = fs.frames.get('slam_left'), fs.frames.get('slam_right')
        if fl is None or fr is None:
            continue
        pl, _ = patches(fl.image, masks['slam_left'])
        pr, _ = patches(fr.image, masks['slam_right'])
        best = None
        for p in pl:
            rl = L.rays(np.array([[p['cx'], p['cy']]]))[0]
            for q in pr:
                if p['mean_in'] < 150 or q['mean_in'] < 150:
                    continue
                rr = R.rays(np.array([[q['cx'], q['cy']]]))[0]
                X, miss = closest_point(L.origin, rl, R.origin, rr)
                if X is None or miss > 0.01 or not 0.12 < np.linalg.norm(X) < 1.2:
                    continue
                lo, so = sides_m(L, p, X)
                if not (0.12 < lo < 0.2 and 0.05 < so < 0.1):
                    continue
                if best is None or miss < best[0]:
                    best = (miss, X)
        if best is not None:
            out.append(((fl.t_ns + fr.t_ns) // 2, best[1]))
    return out


def world(src, obs, off_ns):
    pts, ts = [], []
    for t, X in obs:
        M = src.poses.at(t + off_ns)
        if M is None:
            continue
        pts.append(M[:3, :3] @ X + M[:3, 3])
        ts.append(t)
    return np.array(ts), np.array(pts)


def head_speed(src, ts):
    """Head turn rate (deg/s) at each time."""
    out = []
    for t in ts:
        A, B = src.poses.at(t - 10_000_000), src.poses.at(t + 10_000_000)
        out.append(np.degrees(np.linalg.norm(log_rot(A[:3, :3].T @ B[:3, :3]))) / 0.02
                   if A is not None and B is not None else np.nan)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--offsets', default='-60:61:5')
    a = ap.parse_args()
    src = RecordingSource(a.rec)
    if src.poses is None:
        sys.exit('no poses.jsonl')
    obs = centres(src)
    print('%s: %d of %d sets with a stereo phone' % (os.path.basename(a.rec.rstrip('/')), len(obs), len(src)))
    lo, hi, st = (int(x) for x in a.offsets.split(':'))
    rows = []
    for off in range(lo, hi, st):
        ts, P = world(src, obs, off * 1_000_000)
        if len(P) < 10:
            continue
        d = np.linalg.norm(P - np.median(P, axis=0), axis=1) * 1000
        rows.append((off, np.median(d), np.percentile(d, 90), d.max()))
    for off, med, p90, mx in rows:
        print('  offset %+4d ms: distance from the median position  median %5.1f  p90 %5.1f  max %6.1f mm'
              % (off, med, p90, mx))
    if not rows:
        sys.exit('fewer than 10 sets with a stereo phone (and a head pose): nothing to scan')
    best = min(rows, key=lambda r: r[2])
    print('  stillest (p90) at %+d ms' % best[0])
    ts, P = world(src, obs, best[0] * 1_000_000)
    d = np.linalg.norm(P - np.median(P, axis=0), axis=1) * 1000
    sp = head_speed(src, ts)
    for lo_, hi_ in ((0, 20), (20, 60), (60, 1e9)):
        m = (sp >= lo_) & (sp < hi_)
        if m.any():
            print('  head turning %3.0f-%s deg/s: %4d sets, wander median %5.1f p90 %5.1f mm'
                  % (lo_, '%.0f' % hi_ if hi_ < 1e8 else 'inf', m.sum(), np.median(d[m]), np.percentile(d[m], 90)))


if __name__ == '__main__':
    main()

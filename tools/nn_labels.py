"""Screen outlines for training the detector network (docs/network.md), from recordings.

The lit-quad tracker labels the sets where it is sure: a stereo pose with a good ray fit
and the screen's size ("anchors"). In a take recorded with frame/flash (the screen
alternating full white and arbitrary content) the content sets lie between white ones;
their pose is interpolated in the world frame from the anchors around them (cubic in
position, geodesic in rotation) when the gap is short and the motion smooth. Each labelled
set gets the outline (model size x the take's median scale) projected into both side
cameras with that set's head pose.

Output, one JSON line per labelled set: {"i": set index, "t_ns": ..., "src": "anchor" |
"interp", "scale": ..., "world": 4x4 rows, "corners": {cam: [[u, v] x 4] or null}, "vis": {cam: "in" | "out" |
"partial"}}: corners when the screen is wholly in that camera's image; "out" when wholly
off it (behind, or beyond one edge), so that view shows no screen.

usage: python tools/nn_labels.py REC [--out labels.jsonl] [--max-gap 0.35] [--flash]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.geom import angle_deg, interp_pose  # noqa: E402
from fip.pose import DEFAULT_SIZE, model_corners  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402

ANCHOR_RMS = 0.002          # rad
ANCHOR_SCALE = (0.86, 0.97)  # the detected outline is 0.88-0.92 of the model in every take
ANCHOR_LIT = 150.0          # mean grey inside both chosen candidates


def anchors(src: RecordingSource, every: int = 1):
    """[(set index, t_ns, world 4x4, scale)] where the tracker is sure."""
    tr = PhoneTracker(src.cameras())
    out = []
    for i in range(0, len(src), every):
        fs = src.read(i)
        r = tr.step(fs)
        if r.kind != 'stereo' or r.world is None:
            continue
        p = r.pose
        if p.rms_rad > ANCHOR_RMS or not ANCHOR_SCALE[0] < p.scale < ANCHOR_SCALE[1]:
            continue
        if len(r.chosen) < 2 or any(c.mean_in < ANCHOR_LIT for c in r.chosen.values()):
            continue                                   # a cross-camera pose or a dim screen
        out.append((i, r.t_ns, r.world.copy(), p.scale))
    return out


def independent_anchors(src: RecordingSource, near_m: float = 0.05, near_s: float = 0.6, max_rms: float = ANCHOR_RMS):
    """Like anchors(), but every set on its own: the lit-quad candidates at full size in
    both cameras and the best stereo pose of the screen's size, without the tracker's
    continuity or the island. For flash takes, where the tracker loses the screen in every
    content phase and a white phase is too short to acquire it again. A pose counts only
    when another one lies within near_m of it within near_s (a lone pose may be a lamp)."""
    from fip.detect import find_candidates
    tr = PhoneTracker(src.cameras())
    raw = []
    for i in range(len(src)):
        fs = src.read(i)
        f = fs.frames.get(SIDE[0]) or fs.frames.get(SIDE[1])
        if f is None or f.head_pose is None:
            continue
        cands = {k: find_candidates(fs.frames[k].image, tr.masks[k]) for k in SIDE if k in fs.frames}
        ok = [(p, ch) for p, ch in tr._stereo(cands)
              if p.rms_rad <= max_rms and ANCHOR_SCALE[0] < p.scale < ANCHOR_SCALE[1]
              and all(c.mean_in >= ANCHOR_LIT for c in ch.values())]
        if not ok:
            continue
        p = min(ok, key=lambda pc: pc[0].rms_rad)[0]
        raw.append((i, fs.t_ns, f.head_pose @ tr._to4(p), p.scale))
    out = []
    for k, (i, t, W, sc) in enumerate(raw):
        if any(j != k and abs(raw[j][1] - t) < near_s * 1e9 and np.linalg.norm(raw[j][2][:3, 3] - W[:3, 3]) < near_m
               for j in range(max(0, k - 20), min(len(raw), k + 21))):
            out.append((i, t, W, sc))
    return out


def _hermite(p0, p1, m0, m1, a):
    a2, a3 = a * a, a * a * a
    return (2 * a3 - 3 * a2 + 1) * p0 + (a3 - 2 * a2 + a) * m0 + (-2 * a3 + 3 * a2) * p1 + (a3 - a2) * m1


def interpolate(anc, times, max_gap=0.35, max_bend_m=0.004):
    """{set index: (world 4x4, 'anchor' | 'interp')} for anchors and the sets between two
    anchors at most max_gap s apart, unless the cubic and the straight path between them
    part by more than max_bend_m (a sudden movement: the label would be a guess)."""
    out = {i: (W, 'anchor') for i, _, W, _ in anc}
    # one top for the whole take: the tracker may turn its pose 180 deg between anchors
    Ws = [anc[0][2]] if anc else []
    for _, _, W, _ in anc[1:]:
        if angle_deg(W[:3, :3], Ws[-1][:3, :3]) > 90:
            W = W.copy()
            W[:3, :3] = W[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
        Ws.append(W)
    ts = [t for _, t, _, _ in anc]
    for k in range(len(anc) - 1):
        (i0, t0), (i1, t1) = anc[k][:2], anc[k + 1][:2]
        dt = (t1 - t0) / 1e9
        if i1 - i0 < 2 or dt > max_gap:
            continue
        P0, P1 = Ws[k][:3, 3], Ws[k + 1][:3, 3]
        # Catmull-Rom tangents from the anchors on either side (scaled to this interval)
        prev = Ws[k - 1][:3, 3] if k > 0 and (t0 - ts[k - 1]) / 1e9 < max_gap else None
        nxt = Ws[k + 2][:3, 3] if k + 2 < len(anc) and (ts[k + 2] - t1) / 1e9 < max_gap else None
        if prev is None or nxt is None:
            continue
        m0 = (P1 - prev) * dt / ((t1 - ts[k - 1]) / 1e9)
        m1 = (nxt - P0) * dt / ((ts[k + 2] - t0) / 1e9)
        if np.linalg.norm(_hermite(P0, P1, m0, m1, 0.5) - (P0 + P1) / 2) > max_bend_m:
            continue
        for i in range(i0 + 1, i1):
            a = (times[i] - t0) / (t1 - t0)
            if not 0 < a < 1:
                continue
            W = interp_pose(Ws[k], Ws[k + 1], a)
            W[:3, 3] = _hermite(P0, P1, m0, m1, a)
            out[i] = (W, 'interp')
    return out


def project(cams, head, world, size):
    """({cam: corners (4,2) or None}, {cam: 'in' | 'out' | 'partial'}) of the outline at
    world (4x4) seen with head (4x4): corners only when it is wholly in the image."""
    P = np.linalg.inv(head) @ world
    pts = model_corners(size) @ P[:3, :3].T + P[:3, 3]
    out, vis = {}, {}
    for k in SIDE:
        cam = cams[k]
        uv, depth = cam.project(pts)
        inside = (depth > 0.05) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] < cam.height)
        if inside.all():
            out[k], vis[k] = uv.tolist(), 'in'
        else:
            # wholly off the image (all corners beyond one edge, or behind): a negative view
            off = (depth <= 0.05).all() or (uv[:, 0] < 0).all() or (uv[:, 1] < 0).all() \
                or (uv[:, 0] >= cam.width).all() or (uv[:, 1] >= cam.height).all()
            out[k], vis[k] = None, 'out' if off else 'partial'
    return out, vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--out')
    ap.add_argument('--max-gap', type=float, default=0.35)
    ap.add_argument('--anchor-rms', type=float, default=ANCHOR_RMS, help='with --flash (rad)')
    ap.add_argument('--flash', action='store_true',
                    help='a frame/flash take: anchors set by set (independent_anchors), gaps up to 0.45 s')
    a = ap.parse_args()
    src = RecordingSource(a.rec)
    anc = independent_anchors(src, max_rms=a.anchor_rms) if a.flash else anchors(src)
    if a.flash and a.max_gap == 0.35:
        a.max_gap = 0.45
    if not anc:
        print('%s: no anchors' % a.rec)
        return
    scale = float(np.median([s for *_, s in anc]))
    size = (DEFAULT_SIZE[0] * scale, DEFAULT_SIZE[1] * scale)
    times, heads = [], []
    for i in range(len(src)):
        fs = src.read(i)
        f = fs.frames.get(SIDE[0]) or fs.frames.get(SIDE[1])
        times.append(fs.t_ns)
        heads.append(None if f is None else f.head_pose)
    lab = interpolate(anc, times, a.max_gap)
    out = a.out or os.path.join(a.rec, 'labels.jsonl')
    n = {'anchor': 0, 'interp': 0}
    with open(out, 'w') as f:
        for i in sorted(lab):
            if heads[i] is None:
                continue
            W, kind = lab[i]
            n[kind] += 1
            corners, vis = project(src.cameras(), heads[i], W, size)
            f.write(json.dumps({'i': i, 't_ns': times[i], 'src': kind, 'scale': scale, 'world': W.tolist(),
                                'corners': corners, 'vis': vis}) + '\n')
    print('%s: %d sets, %d anchors, %d interpolated, scale %.3f -> %s'
          % (os.path.basename(a.rec.rstrip('/')), len(src), n['anchor'], n['interp'], scale, out))


if __name__ == '__main__':
    main()

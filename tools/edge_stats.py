#!/usr/bin/env python3
"""How the network candidates' corners are refined onto the screen's edges, and the tracker's
pose noise, per take, without labels.

Runs PhoneTracker (network only, like tools/bench.py with lit=false) over every n-th set of
the positive takes in a take list and reports per take:

- refinement per candidate, by source (``mask``: the segmentation network's quads,
  ``corner``: the corner network's): how often find_edges finds all four sides (the old
  rule), and how many sides refine_sides moves onto an edge (whichever --edges is used);
- the refinement's own time per candidate (ms, the call the nets make); the step time
  printed includes this tool's extra find_edges/refine_sides calls per candidate, so it
  is not the tracker's latency (tools/bench.py measures that);
- the raw poses' noise (fip.pose_noise): residual from the Gaussian average of the
  neighbouring poses (mm), tilt against it and frame-to-frame normal change (degrees).

``--compare A.json B.json`` prints the pose noise of two runs over the sets both posed.

usage: python tools/edge_stats.py --net models/screen.onnx --corners models/corners-v7-peaks-large.onnx
                                  [--edges partial|all4] [--every N] [--out FILE]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from fip import corner_net, screen_net  # noqa: E402
from fip.detect import find_edges, refine_sides  # noqa: E402
from fip.pose_noise import pose_noise  # noqa: E402


class RefineLog:
    """Wraps screen_net.refine_quad where the nets call it and counts what it did."""

    def __init__(self, mask_edges=None):
        self.mask_edges = mask_edges           # experiment: the mask's quads refined another way
        self.lock = threading.Lock()
        self.take = None
        self.rows: dict = collections.defaultdict(list)

    def install(self):
        orig = screen_net.refine_quad

        def wrapped(img, corners, edges='all4', source='mask'):
            if source == 'mask' and self.mask_edges is not None:
                edges = self.mask_edges
            t0 = time.perf_counter()
            out = orig(img, corners, edges, source)
            ms = (time.perf_counter() - t0) * 1000
            old = find_edges(img, corners, half=6.0, min_points=10, min_step=40.0) is not None
            fit = refine_sides(img, corners, half=6.0, min_points=10, min_step=40.0)
            with self.lock:
                self.rows[self.take].append((source, old, fit.path, int(sum(fit.sides)), ms))
            return out

        screen_net.refine_quad = wrapped
        corner_net.refine_quad = wrapped

    def summary(self, take) -> dict:
        out = {}
        rows = self.rows.get(take, [])
        for src in ('mask', 'corner', 'all'):
            r = [x for x in rows if src == 'all' or x[0] == src]
            if not r:
                continue
            n = len(r)
            out[src] = {
                'candidates': n,
                'all4_old': sum(x[1] for x in r) / n,
                'paths': {p: sum(x[2] == p for x in r) / n for p in ('all4', 'partial', 'none')},
                'sides': np.bincount([x[3] for x in r], minlength=5).tolist(),
                'ms_median': float(np.median([x[4] for x in r])),
                'ms_p90': float(np.percentile([x[4] for x in r], 90)),
            }
        return out


def run(a) -> dict:
    from fip.corner_net import HybridScreenNet
    from fip.screen_net import ScreenNet
    from fip.sources.recording import RecordingSource
    from fip.tracker import PhoneTracker

    log = RefineLog(a.mask_edges)
    log.install()
    if a.corners:
        net = HybridScreenNet(a.net, a.corners, edges=a.edges)
    else:
        net = ScreenNet(a.net, edges=a.edges)
    with open(a.takes) as f:
        takes = [t for t in json.load(f)['takes'] if t.get('role', 'positive') == 'positive']
    result = {'params': {'net': a.net, 'corners': a.corners, 'edges': a.edges, 'every': a.every,
                         'sigma': a.sigma, 'mask_edges': a.mask_edges},
              'takes': {}}
    for take in takes:
        name = take['name']
        log.take = name
        src = RecordingSource(take['path'])
        tracker = PhoneTracker(src.cameras(), net=net, lit=False)
        start = int(take.get('from_set') or 0)
        stop = len(src) if take.get('to_set') is None else min(len(src), int(take['to_set']) + 1)
        poses, step_ms = [], []
        for i in range(start, stop, a.every):
            fs = src.read(i)
            t0 = time.perf_counter()
            res = tracker.step(fs)
            step_ms.append((time.perf_counter() - t0) * 1000)
            if res.world is not None:
                poses.append({'i': i, 't_ns': int(fs.t_ns), 'kind': res.kind,
                              'world': np.round(np.asarray(res.world), 7).tolist()})
        tracker.close()
        noise = pose_noise([p['t_ns'] / 1e9 for p in poses], [np.array(p['world']) for p in poses], a.sigma)
        m = {'sets': len(range(start, stop, a.every)), 'posed': len(poses),
             'step_ms': {'median': float(np.median(step_ms)), 'p90': float(np.percentile(step_ms, 90))},
             'refine': log.summary(name), 'noise': noise, 'poses': poses}
        result['takes'][name] = m
        print(_line(name, m), flush=True)
    return result


def _f(v, spec='.2f'):
    return '-' if v is None else format(v, spec)


def _line(name, m) -> str:
    r = m['refine'].get('all', {})
    n = m['noise']
    parts = [f"{name[:44]:44s} posed {m['posed']}/{m['sets']}  step incl. diagnostics {_f(m['step_ms']['median'], '.1f')} ms"]
    for src in ('mask', 'corner'):
        s = m['refine'].get(src)
        if s:
            parts.append(f"{src} n={s['candidates']} all4-old {100 * s['all4_old']:.0f}% "
                         f"all4/partial/none {'/'.join('%.0f' % (100 * s['paths'][p]) for p in ('all4', 'partial', 'none'))}% "
                         f"sides {s['sides']}")
    if r:
        parts.append(f"refine {_f(r['ms_median'], '.3f')}/{_f(r['ms_p90'], '.3f')} ms")
    parts.append(f"resid {_f(n['residual_mm']['median'])}/{_f(n['residual_mm']['p90'])} mm  "
                 f"tilt {_f(n['tilt_deg']['median'])}/{_f(n['tilt_deg']['p90'])} deg  "
                 f"step {_f(n['step_deg']['median'])}/{_f(n['step_deg']['p90'])} deg")
    return '\n    '.join(parts)


def compare(paths, sigma=None) -> None:
    """Pose noise of each run over the sets every run posed."""
    runs = [json.load(open(p)) for p in paths]
    names = [n for n in runs[0]['takes'] if all(n in r['takes'] for r in runs)]
    sig = sigma or runs[0]['params'].get('sigma', 0.05)
    pooled = [collections.defaultdict(list) for _ in runs]
    for name in names:
        common = set.intersection(*[{p['i'] for p in r['takes'][name]['poses']} for r in runs])
        print(f'{name[:44]}: {len(common)} sets posed by all')
        for path, r, pl in zip(paths, runs, pooled):
            ps = [p for p in r['takes'][name]['poses'] if p['i'] in common]
            n = pose_noise([p['t_ns'] / 1e9 for p in ps], [np.array(p['world']) for p in ps], sig)
            print(f"    {os.path.basename(path):28s} resid {_f(n['residual_mm']['median'])}/{_f(n['residual_mm']['p90'])} mm  "
                  f"tilt {_f(n['tilt_deg']['median'])}/{_f(n['tilt_deg']['p90'])} deg  "
                  f"step {_f(n['step_deg']['median'])}/{_f(n['step_deg']['p90'])} deg  ({n['scored']} scored)")
            pl['n'].append(n)
    print('pooled over takes (median of per-take values):')
    for path, pl in zip(paths, pooled):
        ns = pl['n']
        med = lambda key, q: float(np.median([x[key][q] for x in ns if x[key][q] is not None]))  # noqa: E731
        print(f"    {os.path.basename(path):28s} resid {med('residual_mm', 'median'):.2f}/{med('residual_mm', 'p90'):.2f} mm  "
              f"tilt {med('tilt_deg', 'median'):.2f}/{med('tilt_deg', 'p90'):.2f} deg  "
              f"step {med('step_deg', 'median'):.2f}/{med('step_deg', 'p90'):.2f} deg")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--takes', default=os.path.join(REPO_ROOT, 'bench', 'takes.json'))
    ap.add_argument('--net', default=os.path.join(REPO_ROOT, 'models', 'screen.onnx'))
    ap.add_argument('--corners', default=None, help='CornerNet ONNX for the ROI cascade (HybridScreenNet)')
    ap.add_argument('--edges', choices=screen_net.EDGES, default='all4')
    ap.add_argument('--mask-edges', choices=screen_net.EDGES, default=None,
                    help='experiment: refinement for the segmentation mask quads only')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--sigma', type=float, default=0.05, help='s, the pose smoother')
    ap.add_argument('--out')
    ap.add_argument('--compare', nargs='+', metavar='RUN.json')
    a = ap.parse_args(argv)
    if a.compare:
        compare(a.compare)
        return
    result = run(a)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(result, f)


if __name__ == '__main__':
    main()

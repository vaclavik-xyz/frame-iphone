"""How the screen network (fip.screen_net) does on recordings, against the labels of
tools/nn_labels.py where they exist.

Per take: views with the labelled screen wholly in view, how often a network candidate
matches it (centre within a third of its short side) and the matched corners' error
(px, full size, corners paired in order); extra candidates per view; and the time per
whole-image search. With --all, every set's views are searched (no labels needed): for
takes without a phone that counts false candidates. --lit compares the lit-quad detector.

usage: python tools/nn_eval.py REC... [--model models/screen.onnx] [--every 5] [--all] [--lit] [--from-set I]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.detect import clockwise, find_candidates  # noqa: E402
from fip.screen_net import DEFAULT_MODEL, ScreenNet  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402


def corner_error(a, b):
    """Mean corner distance, the best of the four cyclic pairings of two clockwise quads."""
    a, b = clockwise(np.asarray(a, float)), clockwise(np.asarray(b, float))
    return min(float(np.linalg.norm(a - np.roll(b, k, axis=0), axis=1).mean()) for k in range(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--lit', action='store_true', help='the lit-quad detector instead')
    ap.add_argument('--from-set', type=int, default=0, help='only sets from this index on')
    ap.add_argument('--no-refine', action='store_true', help="the network's corners without find_edges")
    a = ap.parse_args()
    net = None if a.lit else ScreenNet(a.model)
    for rec in a.recs:
        src = RecordingSource(rec, use_poses=False)
        masks = {k: c.lens_mask(85) for k, c in PhoneTracker(src.cameras()).cams.items()}
        labs = {}
        lp = os.path.join(rec, 'labels.jsonl')
        if os.path.exists(lp):
            with open(lp) as f:
                for line in f:
                    lab = json.loads(line)
                    labs[lab['i']] = lab
        idx = range(a.from_set, len(src), a.every) if a.all else [i for i in sorted(labs) if i >= a.from_set][::a.every]
        views = found = extra = 0
        errs, ms, cands = [], [], 0
        for i in idx:
            fs = src.read(i)
            for k in SIDE:
                f = fs.frames.get(k)
                if f is None:
                    continue
                t0 = time.perf_counter()
                cs = find_candidates(f.image, masks[k], downscale=2) if a.lit else net.candidates(f.image, masks[k], refine=not a.no_refine)
                ms.append((time.perf_counter() - t0) * 1000)
                cands += len(cs)
                lab = labs.get(i)
                if lab is None or lab['vis'][k] != 'in':
                    continue
                q = np.array(lab['corners'][k])
                views += 1
                short = min(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1))
                hit = [c for c in cs if np.linalg.norm(c.centre - q.mean(axis=0)) < short / 3]
                if hit:
                    found += 1
                    errs.append(min(corner_error(c.corners, q) for c in hit))
                extra += len(cs) - len(hit)
        name = os.path.basename(rec.rstrip('/'))
        e = np.array(errs) if errs else np.zeros(1)
        print('%s: %d labelled views, found %.0f%%, corner error median %.2f p90 %.2f px, extra %.2f/view; '
              '%d candidates in %d searches, %.1f ms median'
              % (name, views, 100 * found / max(views, 1), np.median(e), np.percentile(e, 90),
                 extra / max(views, 1), cands, len(ms), np.median(ms) if ms else 0), flush=True)


if __name__ == '__main__':
    main()

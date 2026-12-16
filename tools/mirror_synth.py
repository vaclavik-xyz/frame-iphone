"""A synthetic take with a mirror (fip/mirror_synth.py), painted into real recorded views at
their labelled poses, for checking tools/mirror_labels.py (docs/recording.md).

BASE: recordings with labels.jsonl (tools/nn_labels.py format), e.g. small cuts made with
tools/mini_take.py. Every labelled set of the side cameras is a background, reused --reps
times with the phone moved a little; the screen gets a scrolling light or dark picture,
thumbs and glare; the mirror log gets the picture with --latency-ms.

usage: python tools/mirror_synth.py BASE... --out DIR [--dark] [--reps 15] [--latency-ms 110]
           [--seed 0] [--top-inset-mm 1.5]
then:  python tools/mirror_labels.py DIR --labels DIR/labels.jsonl --out DIR/labels --truth
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.mirror_synth import build_take  # noqa: E402
from fip.pose import Pose  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402

SIDE = ('slam_left', 'slam_right')


def bases_of(d):
    src = RecordingSource(d)
    out = []
    with open(os.path.join(d, 'labels.jsonl')) as f:
        labels = [json.loads(line) for line in f if line.strip()]
    for r in labels:
        fs = src.read(int(r['i']))
        f = fs.frames.get('slam_left') or fs.frames.get('slam_right')
        if f is None or f.head_pose is None or not all(k in fs.frames for k in SIDE):
            continue
        P = np.linalg.inv(f.head_pose) @ np.asarray(r['world'], float)
        out.append(dict(images={k: fs.frames[k].image for k in SIDE}, cams=src.cameras(), head=f.head_pose,
                        pose=Pose(P[:3, :3], P[:3, 3], float(r.get('scale', 1.0)))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dark', action='store_true')
    ap.add_argument('--reps', type=int, default=15)
    ap.add_argument('--latency-ms', type=float, default=110.0)
    ap.add_argument('--top-inset-mm', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    bases = [b for d in a.base for b in bases_of(d)]
    if not bases:
        sys.exit('no labelled sets with both side cameras and a head pose')
    os.makedirs(a.out, exist_ok=True)
    for name in ('xrservice.json', 'device_config.json'):
        shutil.copy(os.path.join(a.base[0], name), a.out)
    truth = build_take(bases, a.out, np.random.default_rng(a.seed), dark=a.dark, reps=a.reps,
                       latency_ms=a.latency_ms, top_inset_mm=a.top_inset_mm)
    print(json.dumps(dict(truth, bases=len(bases), out=a.out)))


if __name__ == '__main__':
    main()

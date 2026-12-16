"""Export side-camera images and screen outlines for training (docs/network.md).

For each recording with a labels.jsonl (tools/nn_labels.py): the views where the screen is
wholly in the image (positives, with its four corners) and those where it is wholly off it
(negatives), every --every-th labelled set. --negatives RECs adds every --neg-every-th set
of takes with no phone in them, both cameras, as negatives. Images are written full size as
JPEG (quality 95 unless --quality) to keep the transfer off the headset small.

usage: python tools/nn_export.py OUT REC... [--every 1] [--negatives REC...] [--neg-every 3] [--quality 95]
                                  [--labels L.jsonl ...] [--to-set N]
writes OUT/img/<take>_<set>_<cam>.jpg and OUT/manifest.jsonl:
{"file", "take", "i", "cam", "src": "anchor" | "interp" | "none", "corners": [[u, v] x 4] | null}
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('recs', nargs='*')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--negatives', nargs='*', default=[])
    ap.add_argument('--neg-every', type=int, default=3)
    ap.add_argument('--quality', type=int, default=95, help='JPEG quality (85 keeps the transfer small)')
    ap.add_argument('--labels', nargs='*', default=[], metavar='LABELS.jsonl',
                    help='labels file per REC, in order (default REC/labels.jsonl), e.g. tools/dark_labels.py output')
    ap.add_argument('--to-set', type=int, default=None, help='only sets below this index (hold the rest out)')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'img'), exist_ok=True)
    man = open(os.path.join(a.out, 'manifest.jsonl'), 'a')

    last = {}

    def write(src, take, i, k, kind, corners):
        if last.get('key') != (take, i):                 # both cameras of a set: read it once
            last.update(key=(take, i), fs=src.read(i))
        f = last['fs'].frames.get(k)
        if f is None:
            return 0
        name = 'img/%s_%05d_%s.jpg' % (take, i, k)
        cv2.imwrite(os.path.join(a.out, name), f.image, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        man.write(json.dumps({'file': name, 'take': take, 'i': i, 'cam': k, 'src': kind, 'corners': corners}) + '\n')
        return 1

    for r, rec in enumerate(a.recs):
        take = os.path.basename(rec.rstrip('/'))
        src = RecordingSource(rec, use_poses=False)
        pos = neg = 0
        with open(a.labels[r] if r < len(a.labels) else os.path.join(rec, 'labels.jsonl')) as f:
            labs = [json.loads(line) for line in f]
        if a.to_set is not None:
            labs = [lab for lab in labs if lab['i'] < a.to_set]
        for n, lab in enumerate(labs):
            if n % a.every:
                continue
            for k in SIDE:
                if lab['vis'][k] == 'in':
                    pos += write(src, take, lab['i'], k, lab['src'], lab['corners'][k])
                elif lab['vis'][k] == 'out':
                    neg += write(src, take, lab['i'], k, 'none', None)
        print('%s: %d positive, %d negative views' % (take, pos, neg), flush=True)
    for rec in a.negatives:
        take = os.path.basename(rec.rstrip('/'))
        src = RecordingSource(rec, use_poses=False)
        neg = 0
        for i in range(0, len(src) if a.to_set is None else min(len(src), a.to_set), a.neg_every):
            for k in SIDE:
                neg += write(src, take, i, k, 'none', None)
        print('%s: %d negative views' % (take, neg), flush=True)


if __name__ == '__main__':
    main()

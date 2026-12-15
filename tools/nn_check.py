"""Sheets of a recording's training labels (tools/nn_labels.py) drawn on its images: the
outline in green for anchors, yellow for interpolated sets, each in a window around it.

usage: python tools/nn_check.py REC OUT.jpg [--n 12] [--src interp] [--seed 0] [--labels L.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.sources.recording import RecordingSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--src')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--labels', help='labels file (default REC/labels.jsonl)')
    a = ap.parse_args()
    with open(a.labels or os.path.join(a.rec, 'labels.jsonl')) as f:
        labs = [json.loads(line) for line in f]
    views = [(lab, k) for lab in labs for k, c in lab['corners'].items()
             if c is not None and (a.src is None or lab['src'] == a.src)]
    random.Random(a.seed).shuffle(views)
    src = RecordingSource(a.rec, use_poses=False)
    tiles = []
    for lab, k in views[:a.n]:
        img = cv2.cvtColor(src.read(lab['i']).frames[k].image, cv2.COLOR_GRAY2BGR)
        q = np.array(lab['corners'][k])
        lo = np.maximum(q.min(axis=0).astype(int) - 40, 0)
        hi = q.max(axis=0).astype(int) + 40
        cv2.polylines(img, [np.round(q * 4).astype(np.int32)], True,
                      (0, 255, 0) if lab['src'] == 'anchor' else (0, 255, 255), 1, cv2.LINE_AA, shift=2)
        crop = img[lo[1]:hi[1], lo[0]:hi[0]]
        crop = cv2.resize(crop, (300, int(300 * crop.shape[0] / max(crop.shape[1], 1))), interpolation=cv2.INTER_NEAREST)
        crop = cv2.resize(crop, (300, 300)) if crop.shape[0] > 300 else cv2.copyMakeBorder(crop, 0, 300 - crop.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(crop, '%d %s %s' % (lab['i'], k[5], lab['src'][0]), (4, 14), 0, 0.45, (0, 0, 255), 1)
        tiles.append(crop)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == '__main__':
    main()

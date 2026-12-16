"""Sheets of labels drawn on a views directory (tools/views_export.py): like tools/nn_check.py
for recordings. Anchors green, interpolated yellow, propagated anchors cyan.

usage: python tools/views_check.py VIEWS LABELS.jsonl OUT.jpg [--n 16] [--seed 0] [--sets A B]
"""
from __future__ import annotations

import argparse
import json
import os
import random

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('views')
    ap.add_argument('labels')
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sets', type=int, nargs=2, help='only sets in [A, B)')
    ap.add_argument('--wide', type=int, default=120, help='context around the outline (px)')
    a = ap.parse_args()
    with open(os.path.join(a.views, 'views.jsonl')) as f:
        views = {r['i']: r for r in map(json.loads, f)}
    with open(a.labels) as f:
        labs = [json.loads(line) for line in f]
    items = [(lab, k) for lab in labs for k, c in lab['corners'].items()
             if c is not None and lab['i'] in views and k in views[lab['i']]['frames']
             and (a.sets is None or a.sets[0] <= lab['i'] < a.sets[1])]
    random.Random(a.seed).shuffle(items)
    tiles = []
    for lab, k in sorted(items[:a.n], key=lambda x: x[0]['i']):
        img = cv2.imread(os.path.join(a.views, views[lab['i']]['frames'][k]['file']))
        q = np.array(lab['corners'][k])
        col = (0, 255, 255) if lab['src'] == 'interp' else (255, 255, 0) if lab.get('kind') == 'prop' else (0, 255, 0)
        cv2.polylines(img, [np.round(q * 4).astype(np.int32)], True, col, 1, cv2.LINE_AA, shift=2)
        lo = np.maximum(q.min(axis=0).astype(int) - a.wide, 0)
        hi = q.max(axis=0).astype(int) + a.wide
        crop = cv2.resize(img[lo[1]:hi[1], lo[0]:hi[0]], (320, 320))
        cv2.putText(crop, '%d %s %s' % (lab['i'], k[5], lab['src'][0]), (4, 14), 0, 0.45, (0, 0, 255), 1)
        tiles.append(crop)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == '__main__':
    main()

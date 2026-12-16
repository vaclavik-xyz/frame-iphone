"""Sheets of synthetic views next to real ones, to judge the renderer's look (docs/network.md,
"Synthetic renderer").

Two images: OUT/crops.jpg, rows of crops around the phone (synthetic and real alternating
by row, the same scale: 2.2 x the outline's long side, labels drawn green, the island
red); OUT/full.jpg, whole views at quarter size. With --masks, the synthetic crops get
their class mask beside them.

usage: python tools/synth_sheet.py OUT --synth DIR --real DATA... [--n 16] [--seed 0] [--masks]
           [--real-take SUBSTR ...]
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

C = 192


def load(dirs, synth):
    out = []
    for d in dirs:
        for line in open(os.path.join(d, 'manifest.jsonl')):
            it = json.loads(line)
            if it.get('corners') is None and not synth:
                continue
            if synth != (it.get('src') == 'synth'):
                continue
            it['path'] = os.path.join(d, it['file'])
            if 'mask' in it:
                it['mask_path'] = os.path.join(d, it['mask'])
            out.append(it)
    return out


def crop(it, with_mask):
    img = cv2.imread(it['path'], cv2.IMREAD_GRAYSCALE)
    q = np.asarray(it.get('corners') or it.get('outline'), np.float64)
    long_side = max(np.linalg.norm(q - np.roll(q, -1, 0), axis=1))
    side = max(48.0, 2.2 * long_side)
    c = q.mean(0)
    s = C / side
    M = np.array([[s, 0, C / 2 - s * c[0]], [0, s, C / 2 - s * c[1]]])
    out = cv2.cvtColor(cv2.warpAffine(img, M, (C, C), flags=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    if it.get('corners') is not None:
        qq = q @ M[:, :2].T + M[:, 2]
        cv2.polylines(out, [np.round(qq * 4).astype(np.int32)], True, (0, 200, 0), 1, cv2.LINE_AA, shift=2)
    if 'island' in it and it.get('front', True):
        u, v = np.asarray(it['island']) @ M[:, :2].T + M[:, 2]
        cv2.circle(out, (int(round(u)), int(round(v))), 2, (0, 0, 255), -1)
    if with_mask and 'mask_path' in it:
        m = cv2.imread(it['mask_path'], cv2.IMREAD_GRAYSCALE)
        lut = np.array([[0, 0, 0], [255, 255, 255], [0, 0, 255], [90, 90, 90], [160, 160, 0], [0, 140, 255],
                        [255, 0, 255], [80, 200, 255], [0, 255, 0]] + [[0, 0, 0]] * 247, np.uint8)
        mc = cv2.warpAffine(lut[m], M, (C, C), flags=cv2.INTER_NEAREST)
        out = np.hstack([out, mc])
    cv2.putText(out, '%s %s' % (it.get('scenario', it['take'][-14:]), it.get('content', '')), (3, C - 5),
                cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--synth', nargs='+', required=True)
    ap.add_argument('--real', nargs='+', required=True)
    ap.add_argument('--real-take', nargs='*', default=[])
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--per-row', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--masks', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    syn = load(a.synth, True)
    real = [it for it in load(a.real, False) if not a.real_take or any(s in it['take'] for s in a.real_take)]
    S = [syn[k] for k in rng.choice(len(syn), min(a.n, len(syn)), replace=False)]
    R = [real[k] for k in rng.choice(len(real), min(a.n, len(real)), replace=False)]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    k = a.per_row
    for j in range(0, min(len(S), len(R)), k):
        sr = [crop(it, a.masks) for it in S[j:j + k]]
        rr = [crop(it, False) for it in R[j:j + k]]
        w = sr[0].shape[1]
        rr = [np.hstack([r, np.zeros((C, w - C, 3), np.uint8)]) if r.shape[1] < w else r for r in rr]
        rows.append(np.hstack(sr))
        rows.append(np.hstack(rr))
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.zeros((C, width - r.shape[1], 3), np.uint8)]) for r in rows]
    cv2.imwrite(os.path.join(a.out, 'crops.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    full = []
    for j in range(0, min(8, len(S), len(R)), 4):
        full.append(np.hstack([cv2.resize(cv2.imread(it['path']), (264, 256)) for it in S[j:j + 4]]))
        full.append(np.hstack([cv2.resize(cv2.imread(it['path']), (264, 256)) for it in R[j:j + 4]]))
    cv2.imwrite(os.path.join(a.out, 'full.jpg'), np.vstack(full), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('wrote', a.out, '(synthetic rows first, then real)')


if __name__ == '__main__':
    main()

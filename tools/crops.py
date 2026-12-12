"""Rectified crops of what the tracker took for the screen, for looking at front against back.

Runs the tracker over a recording; for every set with a pose, each side camera's view of
the fitted rectangle (projected back into the image) is warped to a canonical upright
crop, long side horizontal, about 1 px per mm (plus a margin), model +x to the right.
Writes a mosaic per recording.

usage: python tools/crops.py REC... --out DIR [--every N] [--max K] [--margin MM]
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.pose import model_corners  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402


def rectify(img, cam, pose, size, px_per_mm=1.0, margin_mm=8.0):
    """Warp the fitted rectangle (grown by margin) to an upright crop. None if behind."""
    L, S = size[0] * pose.scale, size[1] * pose.scale
    m = margin_mm / 1000
    big = model_corners((L + 2 * m, S + 2 * m))
    pts = big @ pose.R.T + pose.t
    uv, depth = cam.project(pts)
    if (depth <= 0.05).any():
        return None
    w, h = int(round((L + 2 * m) * 1000 * px_per_mm)), int(round((S + 2 * m) * 1000 * px_per_mm))
    # model_corners order: (-L,+S), (+L,+S), (+L,-S), (-L,-S); +y (short axis) up in the crop
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(uv.astype(np.float32), dst)
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--max', type=int, default=24)
    ap.add_argument('--margin', type=float, default=8.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for rec in a.recs:
        src = RecordingSource(rec)
        tr = PhoneTracker(src.cameras())
        tiles = []
        for i in range(0, len(src), a.every):
            fs = src.read(i)
            r = tr.step(fs)
            if r.pose is None:
                continue
            row = []
            for k in SIDE:
                f = fs.frames.get(k)
                c = rectify(f.image, tr.cams[k], r.pose, tr.size, margin_mm=a.margin) if f is not None else None
                row.append(c if c is not None else np.zeros((94, 178), np.uint8))
            h = max(t.shape[0] for t in row)
            row = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=0) for t in row]
            tile = np.hstack(row)
            cv2.putText(tile, '%d %s' % (i, r.kind[0]), (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, 255, 1)
            tiles.append(tile)
        if not tiles:
            print(os.path.basename(rec), 'no poses')
            continue
        pick = [tiles[int(j)] for j in np.linspace(0, len(tiles) - 1, min(a.max, len(tiles)))]
        W = max(t.shape[1] for t in pick)
        H = max(t.shape[0] for t in pick)
        pick = [cv2.copyMakeBorder(t, 0, H - t.shape[0] + 3, 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=0)
                for t in pick]
        cols = 3
        while len(pick) % cols:
            pick.append(np.zeros_like(pick[0]))
        mosaic = np.vstack([np.hstack(pick[j:j + cols]) for j in range(0, len(pick), cols)])
        path = os.path.join(a.out, os.path.basename(rec.rstrip('/')) + '.png')
        cv2.imwrite(path, cv2.resize(mosaic, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))
        print(path, len(tiles), 'posed sets')


if __name__ == '__main__':
    main()

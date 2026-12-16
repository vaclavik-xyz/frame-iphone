"""Synthetic views (tools/synth_render.py) warped to the finger net's screen grid, with exact
finger labels (docs/fingers.md, docs/network.md "Synthetic renderer").

Every front view with a label: the camera's view of the labelled rectangle sampled on the
grid exactly as the live system does (fip.fingers.plane_maps with the label's pose: the
fisheye projection of every cell), and the class mask sampled the same way (nearest): a
cell is finger where a hand, sleeve or pen covers it (fip.synth.labels.HAND).

writes OUT/synth.npz (img, finger: N x 96 x 224 uint8) and OUT/synth.json (per view take,
i, cam, scenario, content), the format tools/finger_train.py --synth reads.

usage: python tools/synth_grid.py DIR... --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip import factory_calib  # noqa: E402
from fip.fingers import GRID, plane_maps  # noqa: E402
from fip.pose import DEFAULT_SIZE, Pose  # noqa: E402
from fip.synth import labels as lb  # noqa: E402
from fip.synth import phone as ph  # noqa: E402


def to_grid(img: np.ndarray, mask: np.ndarray, cam, label_pose: np.ndarray):
    """(grid image, finger cells) or None when the rectangle is not in front of the camera."""
    pose = Pose(np.asarray(label_pose)[:3, :3], np.asarray(label_pose)[:3, 3], ph.LABEL_SCALE)
    maps = plane_maps(cam, pose, DEFAULT_SIZE, GRID, step=1)
    if maps is None:
        return None
    mx, my = maps
    g = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return g, np.isin(m, lb.HAND).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--calib', required=True, help='the calibration the views were rendered with')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cams = factory_calib.load_dir(a.calib)
    imgs, fings, meta = [], [], []
    for d in a.dirs:
        for line in open(os.path.join(d, 'manifest.jsonl')):
            it = json.loads(line)
            if it.get('corners') is None or it.get('src') != 'synth':
                continue
            img = cv2.imread(os.path.join(d, it['file']), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(os.path.join(d, it['mask']), cv2.IMREAD_GRAYSCALE)
            r = to_grid(img, mask, cams[it['cam']], it['label_pose'])
            if r is None:
                continue
            imgs.append(r[0])
            fings.append(r[1])
            meta.append({k: it.get(k) for k in ('take', 'i', 'cam', 'scenario', 'content')})
        print(d, len(imgs), flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'synth.npz'), img=np.stack(imgs), finger=np.stack(fings))
    with open(os.path.join(a.out, 'synth.json'), 'w') as f:
        json.dump({'meta': meta, 'grid': GRID}, f)
    fr = np.array([f.mean() for f in fings])
    print('views %d, with a finger %d (%.0f%%), finger cells median %.1f%% where any'
          % (len(imgs), (fr > 0).sum(), 100 * (fr > 0).mean(), 100 * np.median(fr[fr > 0]) if (fr > 0).any() else 0))


if __name__ == '__main__':
    main()

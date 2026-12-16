"""Training data for the finger net (fip/fingers.py GridNet, docs/fingers.md), in the screen's
own frame.

From the screen network's exports (tools/nn_export.py, views directories with
``manifest.jsonl``): every labelled view's screen quad is warped to the canonical grid
(long side horizontal, GRID cells) by the homography of its four corners (the cameras'
fisheye bends this by about a millimetre over the screen, which doesn't matter here), and a
modal segmentation network (screen-f2, ``--seg``) gives each cell's screen probability
there as a pseudo-label. Then, from the pseudo-labels:

- backgrounds: views without a hole (no cell below ``--clean`` inside the edge band), for
  pasting fingers onto;
- fingers: holes that come in from the edge, of a finger's size, in views whose other
  camera (same set) also shows a hole, cut out with their pixels and a soft mask;
- real: every view with its pseudo-label, for training on real fingers directly.

Held out of everything, whatever the exports hold: ``--exclude`` takes (substring) and
``--until TAKE:SET`` (only sets below SET of that take).

usage: python tools/finger_data.py DATA... (--seg screen-f2.onnx | --label-grid fingers-g1.onnx) --out DIR
           [--until 20261213-161537-inhand-desk:300 ...] [--exclude real-content ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.fingers import GRID, GridNet, MaskParams, holes_to_alpha  # noqa: E402
from fip.screen_net import ScreenNet  # noqa: E402

W, H = GRID
RECT_M = (0.146, 0.070)          # a typical tracked rectangle (DEFAULT_SIZE x scale 0.9), for mm per cell


def long_first(q: np.ndarray) -> np.ndarray:
    """Corners rolled so that 0 -> 1 is a long side (fip.tracker.screen_levels)."""
    q = np.asarray(q, np.float32)
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    return q


def grid_homography(q: np.ndarray) -> np.ndarray:
    """Image -> grid homography for a quad (long side first), cell centres at integers."""
    dst = np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, H - 0.5], [-0.5, H - 0.5]], np.float32)
    return cv2.getPerspectiveTransform(long_first(q), dst)


def rectify_quad(img: np.ndarray, q: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(img, grid_homography(q), (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def screen_prob_on_grid(net: ScreenNet, img: np.ndarray, q: np.ndarray, pad: int = 16, max_side: int = 384):
    """The network's screen probability on the camera's window around q, warped to the grid."""
    q = np.asarray(q, np.float32)
    x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int) - pad, 0)
    x1, y1 = np.minimum(np.ceil(q.max(axis=0)).astype(int) + pad + 1, [img.shape[1], img.shape[0]])
    sub = img[y0:y1, x0:x1]
    s = min(1.0, max_side / max(sub.shape))
    p = net.prob(sub, s)
    sc = p.shape[1] / float(sub.shape[1])
    # window pixel (u, v) at scale sc <-> image ((u + 0.5) / sc - 0.5 + x0, ...)
    A = np.array([[1 / sc, 0, 0.5 / sc - 0.5 + x0], [0, 1 / sc, 0.5 / sc - 0.5 + y0], [0, 0, 1]], np.float64)
    Hm = grid_homography(q) @ A
    return cv2.warpPerspective(p.astype(np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def hole_components(p: np.ndarray, thresh: float, params: MaskParams):
    """Cleaned holes (fip.fingers.holes_to_alpha without grow/feather) and their labels."""
    q = MaskParams(thresh=thresh, band=params.band, min_area=params.min_area, grow=0.0, feather=0.0)
    a = holes_to_alpha(p < thresh, RECT_M, q)
    holes = (a < 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    return holes, n, lab, stats


def edges_touched(m: np.ndarray, rim: int = 2) -> list[int]:
    """Which sides of the grid a mask reaches: 0 top (+y), 1 right (+x), 2 bottom, 3 left."""
    out = []
    if m[:rim].any():
        out.append(0)
    if m[:, -rim:].any():
        out.append(1)
    if m[-rim:].any():
        out.append(2)
    if m[:, :rim].any():
        out.append(3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='+')
    ap.add_argument('--seg', help='modal segmentation network (pseudo-labels on the camera window)')
    ap.add_argument('--label-grid', help='or a finger net (GridNet) for the pseudo-labels, on the grid: '
                                         'a second round trained on the first one')
    ap.add_argument('--out', required=True)
    ap.add_argument('--exclude', nargs='*', default=[], metavar='SUBSTR')
    ap.add_argument('--until', nargs='*', default=[], metavar='TAKE:SET')
    ap.add_argument('--thresh', type=float, default=0.6, help='hole threshold on the pseudo-label')
    ap.add_argument('--clean', type=float, default=0.75,
                    help='a background has no cell inside the band below this')
    a = ap.parse_args()
    until = {t: int(s) for t, s in (v.rsplit(':', 1) for v in a.until)}
    if bool(a.seg) == bool(a.label_grid):
        ap.error('give one of --seg and --label-grid')
    net = ScreenNet(a.seg) if a.seg else None
    gnet = GridNet(a.label_grid) if a.label_grid else None
    params = MaskParams(band=5.0)
    os.makedirs(a.out, exist_ok=True)
    imgs, probs, meta = [], [], []
    for d in a.data:
        with open(os.path.join(d, 'manifest.jsonl')) as f:
            items = [json.loads(line) for line in f if line.strip()]
        for it in items:
            if it.get('corners') is None or any(s in it['take'] for s in a.exclude):
                continue
            if it['take'] in until and it['i'] >= until[it['take']]:
                continue
            img = cv2.imread(os.path.join(d, it['file']), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            q = np.asarray(it['corners'], np.float32)
            crop = rectify_quad(img, q)
            imgs.append(crop)
            p = gnet.screen(crop) if gnet is not None else screen_prob_on_grid(net, img, q)
            probs.append((np.clip(p, 0, 1) * 255).astype(np.uint8))
            meta.append({'take': it['take'], 'i': int(it['i']), 'cam': it.get('cam', '')})
        print(d, len(imgs), flush=True)
    imgs, probs = np.stack(imgs), np.stack(probs)
    # cross-camera: which (take, i) have a hole in each camera
    holes_by = {}
    comps = []
    for k in range(len(imgs)):
        p = probs[k].astype(np.float32) / 255.0
        holes, n, lab, stats = hole_components(p, a.thresh, params)
        comps.append((holes, n, lab, stats))
        holes_by.setdefault((meta[k]['take'], meta[k]['i']), {})[meta[k]['cam']] = bool(holes.any())
    bg, fingers = [], []
    band = int(round(params.band / (RECT_M[1] * 1000 / H)))
    for k, (holes, n, lab, stats) in enumerate(comps):
        p = probs[k].astype(np.float32) / 255.0
        inner = p[band:H - band, band:W - band]
        if not holes.any() and inner.min() >= a.clean:
            bg.append(k)
            continue
        others = holes_by[(meta[k]['take'], meta[k]['i'])]
        if not any(v for c, v in others.items() if c != meta[k]['cam']):
            continue                                   # a hole the other camera doesn't see: not trusted
        for c in range(1, n):
            m = lab == c
            area_mm2 = stats[c, cv2.CC_STAT_AREA] * (RECT_M[0] * 1000 / W) * (RECT_M[1] * 1000 / H)
            ed = edges_touched(m)
            if not ed or not 20.0 <= area_mm2 <= 2500.0:
                continue
            x, y, w, h = (int(v) for v in stats[c, :4])
            soft = np.clip((0.75 - p) / 0.5, 0, 1) * cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
            fingers.append(dict(k=k, box=(x, y, w, h), edges=ed, area_mm2=float(area_mm2),
                                pix=imgs[k][y:y + h, x:x + w].copy(),
                                alpha=(soft[y:y + h, x:x + w] * 255).astype(np.uint8)))
    np.savez_compressed(os.path.join(a.out, 'views.npz'), img=imgs, prob=probs)
    with open(os.path.join(a.out, 'meta.json'), 'w') as f:
        json.dump({'meta': meta, 'backgrounds': bg, 'args': vars(a), 'grid': GRID}, f)
    np.savez_compressed(os.path.join(a.out, 'fingers.npz'),
                        **{'pix_%d' % j: fi['pix'] for j, fi in enumerate(fingers)},
                        **{'alpha_%d' % j: fi['alpha'] for j, fi in enumerate(fingers)})
    with open(os.path.join(a.out, 'fingers.json'), 'w') as f:
        json.dump([{k: v for k, v in fi.items() if k not in ('pix', 'alpha')} for fi in fingers], f)
    takes = sorted({m['take'] for m in meta})
    print('views %d, backgrounds %d, fingers %d, takes %d' % (len(imgs), len(bg), len(fingers), len(takes)))


if __name__ == '__main__':
    main()

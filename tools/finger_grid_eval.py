"""Finger nets (fip.fingers.GridNet) on synthetic grid views with exact finger cells
(tools/synth_grid.py), per view as live does it for one camera: screen score -> holes
(score < thresh) -> holes_to_alpha cleanup without grow / feather / max_hole.

Per content kind (or overall): IoU of the cleaned holes with the true finger cells (views
with a finger), recall / precision over cells, views with a finger and no hole (missed),
views without a finger that get a hole (false) and how large it is.

usage: python tools/finger_grid_eval.py MODEL.onnx ... --data GRID_DIR [--json F]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.fingers import GridNet, MaskParams, holes_to_alpha  # noqa: E402
from fip.synth import phone as ph  # noqa: E402

RECT_M = ph.LABEL_SIZE


def evaluate(model: str, img: np.ndarray, fin: np.ndarray, meta: list[dict]) -> dict:
    net = GridNet(model)
    p = MaskParams(grow=0.0, feather=0.0, max_hole=1.0)
    groups = {}
    for k in range(len(img)):
        holes = holes_to_alpha(net.screen(img[k]) < p.thresh, RECT_M, p) < 0.5
        t = fin[k] > 0
        for key in ('all', meta[k].get('content') or '?'):
            g = groups.setdefault(key, dict(ious=[], tp=0, fp=0, fn=0, pos=0, missed=0, neg=0, false=0, false_pct=[]))
            g['tp'] += int((holes & t).sum())
            g['fp'] += int((holes & ~t).sum())
            g['fn'] += int((~holes & t).sum())
            if t.any():
                g['pos'] += 1
                g['ious'].append(float((holes & t).sum()) / max(1, int((holes | t).sum())))
                g['missed'] += int(not (holes & t).any())
            else:
                g['neg'] += 1
                if holes.any():
                    g['false'] += 1
                    g['false_pct'].append(100.0 * holes.mean())
    out = {}
    for key, g in groups.items():
        out[key] = dict(pos=g['pos'], iou_median=float(np.median(g['ious'])) if g['ious'] else None,
                        precision=g['tp'] / max(1, g['tp'] + g['fp']), recall=g['tp'] / max(1, g['tp'] + g['fn']),
                        missed=g['missed'], neg=g['neg'], false=g['false'],
                        false_hole_pct_median=float(np.median(g['false_pct'])) if g['false_pct'] else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--data', required=True)
    ap.add_argument('--json')
    a = ap.parse_args()
    z = np.load(os.path.join(a.data, 'synth.npz'))
    meta = json.load(open(os.path.join(a.data, 'synth.json')))['meta']
    res = {}
    for m in a.models:
        r = evaluate(m, z['img'], z['finger'], meta)
        res[os.path.basename(m)] = r
        print('==', os.path.basename(m))
        for key in sorted(r, key=lambda k: (k != 'all', k)):
            v = r[key]
            print('  %-8s with finger %3d: IoU %s P %.2f R %.2f missed %d | without %3d: false %d (median %.1f%% of the screen)' % (
                key, v['pos'], '%.2f' % v['iou_median'] if v['iou_median'] is not None else '-', v['precision'],
                v['recall'], v['missed'], v['neg'], v['false'], v['false_hole_pct_median']))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()

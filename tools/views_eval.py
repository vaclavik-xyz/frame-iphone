"""Whole-image detection on exported views (manifest.jsonl directories), against their labels:
the offline proxy for tools/nn_eval.py where only JPEG exports are at hand (GB10).

Per view group (take, or synthetic content/scenario with --by): views with a labelled
screen: found (a candidate's centre within a third of the screen's short side of the
label's) and the found candidate's corner error (px, mean of the 4 corners, best cyclic
pairing); extra candidates per view. Views without a label (no phone, or a synthetic
phone's back): candidates per view (false). HybridScreenNet whole-image search, as live.

usage: python tools/views_eval.py DATA... --seg S.onnx [--corners C.onnx] [--hybrid K=V ...]
           [--take SUBSTR ...] [--from TAKE:SET ...] [--every 1] [--by take|content|scenario]
           [--json F]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def quad_err(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return min(min(float(np.linalg.norm(np.roll(a, s, 0) - bb, axis=1).mean()) for s in range(4))
               for bb in (b, b[::-1]))


def match(cands, corners):
    """(error px of the matching candidate or None, extra candidates)."""
    if corners is None:
        return None, len(cands)
    q = np.asarray(corners, float)
    c = q.mean(0)
    short = min(np.linalg.norm(q - np.roll(q, -1, 0), axis=1))
    best = None
    for cd in cands:
        if np.linalg.norm(np.asarray(cd.corners).mean(0) - c) < short / 3:
            e = quad_err(cd.corners, q)
            best = e if best is None else min(best, e)
    return best, len(cands) - (best is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='+')
    ap.add_argument('--seg', required=True)
    ap.add_argument('--corners')
    ap.add_argument('--hybrid', action='append', default=[], metavar='K=V')
    ap.add_argument('--take', nargs='*', default=[], help='only takes containing one of these')
    ap.add_argument('--from', dest='from_', nargs='*', default=[], metavar='TAKE:SET',
                    help="only a take's sets from SET on (its held-out tail)")
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--by', default='take', choices=('take', 'content', 'scenario'))
    ap.add_argument('--json')
    a = ap.parse_args()
    if a.corners:
        from fip.corner_net import HybridScreenNet
        net = HybridScreenNet(a.seg, a.corners, **{k: json.loads(v) for k, v in (s.split('=', 1) for s in a.hybrid)})
    else:
        from fip.screen_net import ScreenNet
        net = ScreenNet(a.seg)
    frm = {t: int(i) for t, i in (v.rsplit(':', 1) for v in a.from_)}
    groups = {}
    n = 0
    t_all = []
    for d in a.data:
        for line in open(os.path.join(d, 'manifest.jsonl')):
            it = json.loads(line)
            if a.take and not any(s in it['take'] for s in a.take):
                continue
            if it['take'] in frm and it['i'] < frm[it['take']]:
                continue
            if a.from_ and not a.take and it['take'] not in frm:
                continue
            n += 1
            if (n - 1) % a.every:
                continue
            img = cv2.imread(os.path.join(d, it['file']), cv2.IMREAD_GRAYSCALE)
            t0 = time.time()
            cands = net.candidates(img)
            t_all.append(time.time() - t0)
            err, extra = match(cands, it['corners'])
            key = it.get(a.by) or it['take']
            if a.by != 'take' and it.get('src') == 'synth' and it['corners'] is None:
                key = 'synth-negative' if not it.get('back') else 'synth-back'
            g = groups.setdefault(key, {'pos': 0, 'found': 0, 'errs': [], 'extra': 0, 'neg': 0, 'false': 0})
            if it['corners'] is None:
                g['neg'] += 1
                g['false'] += extra
            else:
                g['pos'] += 1
                g['extra'] += extra
                if err is not None:
                    g['found'] += 1
                    g['errs'].append(err)
    out = {}
    for k in sorted(groups):
        g = groups[k]
        e = np.array(g['errs']) if g['errs'] else np.array([np.nan])
        r = {'pos': g['pos'], 'found': g['found'], 'found_pct': 100.0 * g['found'] / max(g['pos'], 1),
             'err_median': float(np.nanmedian(e)), 'err_p90': float(np.nanpercentile(e, 90)) if g['errs'] else None,
             'extra_per_view': g['extra'] / max(g['pos'], 1), 'neg': g['neg'], 'false_per_view': g['false'] / max(g['neg'], 1)}
        out[k] = r
        print('%-48s pos %4d found %5.1f%% err %.2f / %s px extra %.2f | neg %4d false %.3f' % (
            k[-48:], r['pos'], r['found_pct'], r['err_median'], '%.2f' % r['err_p90'] if r['err_p90'] else '-',
            r['extra_per_view'], r['neg'], r['false_per_view']))
    print('median search %.1f ms per view' % (1000 * np.median(t_all)))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()

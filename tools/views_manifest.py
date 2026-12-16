"""A training manifest (tools/nn_train.py, tools/corner_train.py) for a views directory
(tools/views_export.py) and its labels (tools/dark_labels.py or nn_labels.py): the views
whose outline is wholly in the image are positives, wholly off it negatives, as
tools/nn_export.py does; unlabelled sets are left out (the phone may be there).

usage: python tools/views_manifest.py VIEWS LABELS.jsonl [--to-set N] [--every 1] [--src anchor,interp]
writes VIEWS/manifest.jsonl
"""
from __future__ import annotations

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('views')
    ap.add_argument('labels')
    ap.add_argument('--to-set', type=int)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--src', default='anchor,interp')
    ap.add_argument('--outlier-mm', type=float, default=15.0,
                    help='drop a set whose position is this far from the midpoint of its two neighbours '
                         '(sets i-1 and i+1 both labelled); a pseudo-label slid along the phone (2026-12-15)')
    a = ap.parse_args()
    take = os.path.basename(a.views.rstrip('/'))
    with open(os.path.join(a.views, 'views.jsonl')) as f:
        views = {r['i']: r for r in map(json.loads, f) if r}
    srcs = set(a.src.split(','))
    with open(a.labels) as f:
        labs = [json.loads(line) for line in f if line.strip()]
    pos_of = {lab['i']: [row[3] for row in lab['world'][:3]] for lab in labs}
    drop = set()
    for i, p in pos_of.items():
        if i - 1 in pos_of and i + 1 in pos_of:
            mid = [(u + v) / 2 for u, v in zip(pos_of[i - 1], pos_of[i + 1])]
            if sum((x - m) ** 2 for x, m in zip(p, mid)) ** 0.5 * 1000 > a.outlier_mm:
                drop.add(i)
    pos = neg = 0
    with open(os.path.join(a.views, 'manifest.jsonl'), 'w') as out:
        for n, lab in enumerate(labs):
            i = lab['i']
            if (a.to_set is not None and i >= a.to_set) or n % a.every or lab['src'] not in srcs or i not in views \
                    or i in drop:
                continue
            for cam, fr in views[i]['frames'].items():
                vis = lab['vis'].get(cam)
                if vis == 'in':
                    out.write(json.dumps({'file': fr['file'], 'take': take, 'i': i, 'cam': cam, 'src': lab['src'],
                                          'corners': lab['corners'][cam]}) + '\n')
                    pos += 1
                elif vis == 'out':
                    out.write(json.dumps({'file': fr['file'], 'take': take, 'i': i, 'cam': cam, 'src': 'none',
                                          'corners': None}) + '\n')
                    neg += 1
    print('%s: %d positive, %d negative views (%d outlier sets dropped: %s)' % (take, pos, neg, len(drop), sorted(drop)))


if __name__ == '__main__':
    main()

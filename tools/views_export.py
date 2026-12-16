"""Export a recording's side-camera views as JPEG with their head poses and the headset's
calibration (fip.sources.views), so that pseudo-labelling (tools/dark_labels.py) and
training can run off the headset without the raw recording.

usage: python tools/views_export.py REC OUT [--every 1] [--quality 90] [--from-set 0] [--to-set N]
writes OUT/<take>/{views.jsonl, img/<set>_<cam>.jpg, xrservice.json, device_config.json}
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('out')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--quality', type=int, default=90)
    ap.add_argument('--from-set', type=int, default=0)
    ap.add_argument('--to-set', type=int)
    a = ap.parse_args()
    take = os.path.basename(a.rec.rstrip('/'))
    od = os.path.join(a.out, take)
    os.makedirs(os.path.join(od, 'img'), exist_ok=True)
    for name in ('xrservice.json', 'device_config.json', 'meta.json', 'sides.json'):
        p = os.path.join(a.rec, name)
        if os.path.exists(p):
            shutil.copy(p, od)
    src = RecordingSource(a.rec)
    stop = len(src) if a.to_set is None else min(len(src), a.to_set)
    n = 0
    with open(os.path.join(od, 'views.jsonl'), 'w') as man:
        for k, fs in enumerate(src.sets(a.from_set, stop, a.every)):
            i = a.from_set + k * a.every
            row = {'i': i, 't_ns': fs.t_ns, 'frames': {}}
            for cid in SIDE:
                f = fs.frames.get(cid)
                if f is None:
                    continue
                name = 'img/%05d_%s.jpg' % (i, cid)
                cv2.imwrite(os.path.join(od, name), f.image, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
                row['frames'][cid] = {'file': name, 't_ns': f.t_ns,
                                      'head': None if f.head_pose is None else f.head_pose.tolist()}
                n += 1
            man.write(json.dumps(row) + '\n')
    print('%s: %d views -> %s' % (take, n, od))


if __name__ == '__main__':
    main()

"""Copy every N-th frame set of a recording, with its calibration, poses and notes, into a
small recording that can be moved off the headset and replayed the same way.

usage: python tools/cut.py REC OUT [--every N] [--from S] [--to S]   (S: set index)
Imports fip (numpy): on the Frame run it with the container venv (scripts/in-box).
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.sources.recording import index_sets, set_files  # noqa: E402

KEEP = ('meta.json', 'labels.json', 'xrservice.json', 'device_config.json', 'poses.jsonl', 'sides.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('out')
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--from', dest='start', type=int, default=0)
    ap.add_argument('--to', type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    idx = [(p, off, n) for p in set_files(a.rec) for off, n in index_sets(p)]
    pick = idx[a.start:a.to:a.every]
    with open(os.path.join(a.out, 'sets.bin'), 'wb') as out:
        cur, fh = None, None
        for p, off, n in pick:
            if p != cur:
                fh = open(p, 'rb')
                cur = p
            fh.seek(off)
            out.write(fh.read(n))
    for k in KEEP:
        if os.path.exists(os.path.join(a.rec, k)):
            shutil.copy2(os.path.join(a.rec, k), a.out)
    with open(os.path.join(a.out, 'cut.txt'), 'w') as f:
        f.write('from %s: sets %d:%s:%d (%d of %d)\n' % (a.rec, a.start, a.to, a.every, len(pick), len(idx)))
    print('%d of %d sets -> %s' % (len(pick), len(idx), a.out))


if __name__ == '__main__':
    main()

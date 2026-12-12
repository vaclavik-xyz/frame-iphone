"""Where the Dynamic Island sits relative to the detected outline's top edge.

The detected outline is shorter than the display along the long axis (150 against 158.4
mm, docs/detection.md). If the island's centre lies a known distance below the display's
top edge, its measured distance from the detected top edge says how much of the
shortfall is at the top, and so where the drawn screen's centre belongs.

Per posed set and side camera: fip.identity.island_from_edge.

usage: python tools/island_position.py REC...
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fip.identity as ident  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402

def main():
    for rec in sys.argv[1:]:
        src = RecordingSource(rec)
        tr = PhoneTracker(src.cameras())
        vals, lengths = [], []
        for i in range(len(src)):
            fs = src.read(i)
            r = tr.step(fs)
            if r.pose is None or r.island < tr.island_score:
                continue
            for k in SIDE:
                d = ident.island_from_edge(fs.frames[k].image, tr.cams[k], r.pose, tr.size)
                if d is not None:
                    vals.append(d)
                    lengths.append(tr.size[0] * r.pose.scale * 1000)
        name = os.path.basename(rec.rstrip('/'))
        if vals:
            v = np.array(vals)
            print('%-38s views %3d  island centre below the detected top edge: p10 %.1f  median %.1f  p90 %.1f mm'
                  '  (outline %.1f mm long)' % (name, len(v), *np.percentile(v, [10, 50, 90]), np.median(lengths)))
        else:
            print('%-38s no island measured' % name)


if __name__ == '__main__':
    main()

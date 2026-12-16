"""Replay takes through the tracker with a segmentation (+ CornerNet) pair and report what
the dark-mode takes need (docs/network.md, "Dark-mode phone in front of a laptop"):

- posed / stereo fraction of the sets (in a set range, e.g. a take's held-out last third);
- the stereo poses' ray misfit (median, p90) and scale;
- pose noise: the world position's second difference between consecutive posed sets
  (median, p90, mm; a still phone and a smooth hand give ~0), and jumps over 5 cm;
- flips: consecutive posed sets whose +x end turned over (> 120 degrees about the normal);
- with --labels (tools/dark_labels.py or nn_labels.py output): for labelled sets, how many
  are posed and the posed outline's distance from the label in each camera (px, mean of
  the 4 corners, either end on top), and posed sets > 20 px off the label ("wrong");
- --sheets N: N overlay images (labels green, pose magenta, chosen quads cyan).

REC may be a views directory (tools/views_export.py: JPEG q90 copies, so a little softer
than the raw images; step times are the machine's, not the Frame's).

usage: python tools/dark_eval.py REC... --seg A.onnx [--corners C.onnx] [--from-frac 0.67]
                                 [--labels-dir DIR] [--sheets 8] [--out DIR] [--json F]
                                 [--set tracker.max_rms=0.004 ...]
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
from fip.geom import angle_deg  # noqa: E402
from fip.pose import DEFAULT_SIZE  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.sources.views import ViewsSource, is_views_dir  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402


def make_net(seg, corners, **kw):
    if corners:
        from fip.corner_net import HybridScreenNet
        return HybridScreenNet(seg, corners, **kw)
    from fip.screen_net import ScreenNet
    return ScreenNet(seg)


def _quad_err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return min(float(np.linalg.norm(np.roll(a, s, axis=0) - b, axis=1).mean()) for s in range(4))


def _sheet(fs, res, tr, lab, path):
    tiles = []
    for k in SIDE:
        f = fs.frames.get(k)
        if f is None:
            continue
        img = cv2.cvtColor(f.image, cv2.COLOR_GRAY2BGR)
        boxes = []
        if lab is not None and lab['corners'].get(k) is not None:
            q = np.array(lab['corners'][k])
            cv2.polylines(img, [np.round(q * 4).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA, shift=2)
            boxes.append(q)
        c = res.chosen.get(k)
        if c is not None:
            cv2.polylines(img, [np.round(c.corners * 4).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA, shift=2)
        if res.pose is not None:
            uv, depth = tr.cams[k].project(res.pose.corners(tr.size))
            if (depth > 0).all():
                q = np.round(uv * 4).astype(np.int32)
                cv2.polylines(img, [q], True, (255, 0, 255), 1, cv2.LINE_AA, shift=2)
                cv2.line(img, tuple(q[1] // 4), tuple(q[2] // 4), (255, 0, 255), 3)
                boxes.append(uv)
        if boxes:
            allp = np.concatenate(boxes)
            lo = np.maximum(allp.min(axis=0).astype(int) - 120, 0)
            hi = np.minimum(allp.max(axis=0).astype(int) + 120, [img.shape[1], img.shape[0]])
            img = img[lo[1]:hi[1], lo[0]:hi[0]]
        img = cv2.resize(img, (400, 400))
        tiles.append(img)
    canvas = np.hstack(tiles)
    txt = '%s %s' % (res.kind, res.ncand)
    if res.pose is not None:
        txt += ' rms %.1f sc %.2f' % (res.pose.rms_rad * 1000, res.pose.scale)
    cv2.putText(canvas, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])


def run(rec, a, net, tracker_kw):
    take = os.path.basename(rec.rstrip('/'))
    src = ViewsSource(rec) if is_views_dir(rec) else RecordingSource(rec)
    n = len(src)
    start = int(n * a.from_frac) if a.from_set is None else a.from_set
    stop = n if a.to_set is None else min(n, a.to_set)
    labels = {}
    lp = os.path.join(a.labels_dir, take + '.jsonl') if a.labels_dir else None
    if lp and os.path.exists(lp):
        with open(lp) as f:
            for line in f:
                d = json.loads(line)
                labels[d['i']] = d
    tr = PhoneTracker(src.cameras(), net=net, lit=a.lit, **tracker_kw)
    od = os.path.join(a.out, take) if a.out else None
    if od:
        os.makedirs(od, exist_ok=True)
    idx = list(range(start, stop, a.every))
    pick = set(idx[int(j)] for j in np.linspace(0, len(idx) - 1, a.sheets)) if a.sheets else set()
    rows, steps = [], []
    for i in idx:
        fs = src.read(i)
        t0 = time.perf_counter()
        r = tr.step(fs)
        steps.append((time.perf_counter() - t0) * 1000)
        row = {'i': i, 't': fs.t_ns, 'kind': r.kind, 'W': r.world, 'pose': r.pose}
        lab = labels.get(i)
        if lab is not None and r.pose is not None:
            errs = []
            for k in SIDE:
                if lab['corners'].get(k) is None:
                    continue
                uv, depth = tr.cams[k].project(r.pose.corners(tr.size))
                if (depth > 0).all():
                    errs.append(_quad_err(uv, lab['corners'][k]))
            row['err'] = float(np.mean(errs)) if errs else None
        rows.append(row)
        # a take without labels (a no-phone negative) gets a sheet for every K-th posed set too
        if od and (i in pick or (a.sheets_unlabelled and lab is None and r.pose is not None
                                 and i % a.sheets_unlabelled == 0)):
            _sheet(fs, r, tr, lab, os.path.join(od, 'set-%05d.jpg' % i))
    tr.close()
    tot = len(rows)
    posed = [r for r in rows if r['pose'] is not None]
    st = [r for r in rows if r['kind'] == 'stereo']
    m = {'take': take, 'sets': tot, 'from': start, 'to': stop,
         'posed': len(posed), 'stereo': len(st),
         'posed_frac': len(posed) / max(tot, 1), 'stereo_frac': len(st) / max(tot, 1),
         'step_ms_median': float(np.median(steps)) if steps else None}
    if st:
        rm = np.array([r['pose'].rms_rad for r in st]) * 1000
        sc = np.array([r['pose'].scale for r in st])
        m.update(rms_mrad_median=float(np.median(rm)), rms_mrad_p90=float(np.percentile(rm, 90)),
                 scale_median=float(np.median(sc)))
    # noise and flips over consecutive posed sets (a gap of one set allowed)
    acc, flips, jumps = [], 0, 0
    seq = [r for r in rows if r['W'] is not None]
    for p, q in zip(seq, seq[1:]):
        if q['i'] - p['i'] <= 2 * a.every:
            if angle_deg(p['W'][:3, :3], q['W'][:3, :3]) > 120:
                flips += 1
            if np.linalg.norm(q['W'][:3, 3] - p['W'][:3, 3]) > 0.05:
                jumps += 1
    for p, q, s in zip(seq, seq[1:], seq[2:]):
        if s['i'] - p['i'] <= 2 * a.every:
            acc.append(float(np.linalg.norm(p['W'][:3, 3] - 2 * q['W'][:3, 3] + s['W'][:3, 3])) * 1000)
    m.update(flips=flips, jumps=jumps,
             noise_mm_median=float(np.median(acc)) if acc else None,
             noise_mm_p90=float(np.percentile(acc, 90)) if acc else None)
    if labels:
        lab_in = [r for r in rows if r['i'] in labels and any(v == 'in' for v in labels[r['i']]['vis'].values())]
        errs = [r['err'] for r in lab_in if r.get('err') is not None]
        m.update(labelled=len(lab_in), labelled_posed=len(errs),
                 err_px_median=float(np.median(errs)) if errs else None,
                 err_px_p90=float(np.percentile(errs, 90)) if errs else None,
                 wrong=int(sum(e > 20 for e in errs)))
        unl = [r for r in rows if r['i'] not in labels and r['pose'] is not None]
        m['posed_unlabelled'] = len(unl)
    return m


def fmt(m):
    f = lambda v, s='.2f': '-' if v is None else format(v, s)  # noqa: E731
    s = ('%s [%d..%d): posed %d/%d (%.0f%%) stereo %.0f%%  rms %s/%s mrad  scale %s  noise %s/%s mm  '
         'flips %d jumps %d  step %s ms' % (
             m['take'], m['from'], m['to'], m['posed'], m['sets'], 100 * m['posed_frac'], 100 * m['stereo_frac'],
             f(m.get('rms_mrad_median')), f(m.get('rms_mrad_p90')), f(m.get('scale_median'), '.3f'),
             f(m['noise_mm_median']), f(m['noise_mm_p90']), m['flips'], m['jumps'], f(m['step_ms_median'], '.1f')))
    if 'labelled' in m:
        s += '  | labelled %d posed %d err %s/%s px wrong %d, posed unlabelled %d' % (
            m['labelled'], m['labelled_posed'], f(m['err_px_median']), f(m['err_px_p90']), m['wrong'],
            m['posed_unlabelled'])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+')
    ap.add_argument('--seg', required=True)
    ap.add_argument('--corners')
    ap.add_argument('--lit', action='store_true', help='the lit-quad detector as well (default: network alone)')
    ap.add_argument('--from-frac', type=float, default=0.0)
    ap.add_argument('--from-set', type=int)
    ap.add_argument('--to-set', type=int)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--labels-dir')
    ap.add_argument('--sheets', type=int, default=0)
    ap.add_argument('--out')
    ap.add_argument('--sheets-unlabelled', type=int, default=0, metavar='K',
                    help='also a sheet for every K-th set posed without a label')
    ap.add_argument('--json')
    ap.add_argument('--hybrid', action='append', default=[], metavar='K=V',
                    help='HybridScreenNet option, e.g. corners_when_unlit=true')
    ap.add_argument('--set', dest='sets', action='append', default=[], metavar='tracker.K=V')
    a = ap.parse_args()
    tracker_kw = {}
    for s in a.sets:
        k, v = s.split('=', 1)
        tracker_kw[k.split('.', 1)[1]] = json.loads(v)
    hyb = {k: json.loads(v) for k, v in (s.split('=', 1) for s in a.hybrid)}
    net = make_net(a.seg, a.corners, **hyb)
    out = []
    for rec in a.recs:
        m = run(rec, a, net, tracker_kw)
        print(fmt(m), flush=True)
        out.append(m)
    tot = sum(m['sets'] for m in out)
    print('ALL: posed %d/%d (%.1f%%) stereo %.1f%% flips %d jumps %d' % (
        sum(m['posed'] for m in out), tot, 100 * sum(m['posed'] for m in out) / max(tot, 1),
        100 * sum(m['stereo'] for m in out) / max(tot, 1), sum(m['flips'] for m in out), sum(m['jumps'] for m in out)))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump({'args': vars(a), 'takes': out}, f, indent=1)


if __name__ == '__main__':
    main()

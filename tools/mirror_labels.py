"""Automatic finger / glare labels from a take recorded with the AirPlay mirror
(frame/record.sh with FIP_MIRROR=1; fip/mirror_match.py has the method).

For every set with a pose (a labels file, tools/nn_labels.py format, or the tracker), each
side camera's view of the screen rectangle is sampled on the screen grid; the mirror frame
the phone showed then is placed on the same grid; a per-take photometric map turns mirror
grey into expected camera grey; cells that disagree are an occluder (finger, thumb) or
glare. Estimated from the take itself, not assumed: the mirror's latency (AirPlay plus the
receiver, against the cameras' clock), the picture's placement on the tracked rectangle,
the blur, the photometric map. Each can be fixed instead (--latency-ms, --placement).

Output (--out), in the layout tools/finger_data.py writes and tools/finger_train.py's Bank
reads (sibling branch t3/finger-occlusion-overlay-mask):

- views.npz: ``img`` (N x 96 x 224 uint8, the camera's view on the grid), ``prob`` (the
  screen-seen probability x 255: 255 screen or glare, 0 occluder, 128 unknown), and also
  ``cls`` (fip.mirror_match classes), ``pred`` (expected camera grey), ``mirror`` (the
  mirror on the grid);
- meta.json: ``meta`` (per view: take, i, cam, agree, agree_flip, ncc, ncc_flip,
  informative, mirror_dt_ms, occluder_mm2, glare_mm2), ``backgrounds`` (informative views
  without an occluder), ``grid``, ``args``, ``estimate`` (latency, its curve, placement,
  photometric map);
- fingers.npz / fingers.json: empty (no finger bank from here);
- sets.jsonl: per set the content agreement with the pose and with it turned 180 degrees;
- sheets (--sheets N): camera | mirror | expected | classes, per view.

With --truth (a synthetic take, tools/mirror_synth.py) it also scores the occluder masks
against the truth (IoU per view, precision, recall) and the estimates against the true
latency and placement.

usage: python tools/mirror_labels.py REC [--labels L.jsonl | --seg S.onnx] --out DIR
           [--from-set A] [--to-set B] [--every N] [--sample 150] [--latency-ms MS]
           [--lat-range LO,HI] [--placement DX_MM,DY_MM,K,SIGMA] [--param K=V ...]
           [--sheets N] [--truth] [--json F]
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
from fip.mirror_match import (GLARE, GRID, OCCLUDER, PROB, SCREEN, LabelParams, MirrorGrids, Placement,  # noqa: E402
                              SetViews, View, camera_grid, estimate_latency, estimate_placement, fit_take,
                              flipped, label_view)
from fip.pose import DEFAULT_SIZE, Pose  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402

SIDE = ('slam_left', 'slam_right')
COLOURS = np.array([[90, 90, 90], [60, 160, 60], [40, 40, 230], [0, 220, 255]], np.uint8)   # BGR per class


def load_labels(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[int(r['i'])] = r
    return out


def poses_from_labels(src, labels, idx):
    """{i: (Pose head frame, size, world 4x4)} for the labelled sets in idx."""
    out = {}
    for i in idx:
        r = labels.get(i)
        if r is None:
            continue
        fs = src.read(i)
        f = fs.frames.get('slam_left') or fs.frames.get('slam_right')
        if f is None or f.head_pose is None:
            continue
        W = np.asarray(r['world'], float)
        P = np.linalg.inv(f.head_pose) @ W
        out[i] = (fs, Pose(P[:3, :3], P[:3, 3], float(r.get('scale', 1.0))), DEFAULT_SIZE, W)
    return out


def poses_from_tracker(src, idx, seg=None):
    from fip.tracker import PhoneTracker
    net = None
    if seg:
        from fip.screen_net import ScreenNet
        net = ScreenNet(seg)
    tr = PhoneTracker(src.cameras(), net=net)
    out = {}
    want = set(idx)
    for i in range(min(idx), max(idx) + 1):          # the tracker needs every set in order
        fs = src.read(i)
        r = tr.step(fs)
        if i in want and r.pose is not None:
            out[i] = (fs, r.pose, tr.size, r.world)
    tr.close()
    return out


def parse_param(k, v):
    if k in ('gain', 'from_edge'):
        return v.lower() in ('1', 'true')
    if k == 'sigmas':
        return tuple(float(x) for x in v.split(','))
    return float(v)


def up_plus_y(world):
    return None if world is None else bool(np.asarray(world)[:3, 1] @ np.array([0.0, 1.0, 0.0]) >= 0)


def tile(c, m, pred, cls, on):
    def g(a):
        return cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    mm = np.where(on, m, 0)
    parts = [g(c), g(mm), g(pred), COLOURS[cls]]
    return np.hstack([cv2.copyMakeBorder(p, 0, 2, 0, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for p in parts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--labels', help='poses from a labels file (tools/nn_labels.py format); default: the tracker')
    ap.add_argument('--seg', help="the tracker's segmentation network (without --labels)")
    ap.add_argument('--out', required=True)
    ap.add_argument('--from-set', type=int, default=0)
    ap.add_argument('--to-set', type=int)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--sample', type=int, default=150, help='sets the estimates are made on')
    ap.add_argument('--latency-ms', type=float, help='fix the mirror latency instead of estimating it')
    ap.add_argument('--lat-range', default='-100,500', help='latency search range, ms')
    ap.add_argument('--placement', help='fix DX_MM,DY_MM,K,SIGMA instead of estimating it')
    ap.add_argument('--param', action='append', default=[], metavar='K=V', help='LabelParams field')
    ap.add_argument('--sheets', type=int, default=0)
    ap.add_argument('--truth', action='store_true', help='score against REC/truth.npz (synthetic takes)')
    ap.add_argument('--json')
    a = ap.parse_args()
    t_start = time.time()
    params = LabelParams(**{k: parse_param(k, v) for k, v in (s.split('=', 1) for s in a.param)})
    src = RecordingSource(a.rec)
    if src.mirror is None or not len(src.mirror):
        sys.exit('%s: no mirror.bin (record with FIP_MIRROR=1)' % a.rec)
    take = os.path.basename(a.rec.rstrip('/'))
    stop = len(src) if a.to_set is None else min(len(src), a.to_set)
    idx = list(range(a.from_set, stop, a.every))
    got = poses_from_labels(src, load_labels(a.labels), idx) if a.labels else poses_from_tracker(src, idx, a.seg)
    cams = src.cameras()
    lens = {k: cams[k].lens_mask(85) for k in SIDE if k in cams}
    sets = []
    for i in sorted(got):
        fs, pose, size, world = got[i]
        views = []
        for k in SIDE:
            f = fs.frames.get(k)
            if f is None:
                continue
            cg = camera_grid(f.image, cams[k], pose, size, lens=lens.get(k))
            if cg is not None:
                views.append(View(k, cg[0], cg[1]))
        if views:
            sets.append(SetViews(i, fs.t_ns, (size[0] * pose.scale, size[1] * pose.scale), views, up_plus_y(world)))
    if not sets:
        sys.exit('no posed sets')
    rect_m = tuple(np.median([s.rect_m for s in sets], axis=0))
    sample = [sets[int(j)] for j in np.unique(np.linspace(0, len(sets) - 1, min(a.sample, len(sets))).astype(int))]
    grids = MirrorGrids(lambda t: src.mirror.at(t))
    est = {}
    lo, hi = (float(v) for v in a.lat_range.split(','))
    if a.placement:
        dx, dy, k, sg = (float(v) for v in a.placement.split(','))
        place = Placement(dx / 1000, dy / 1000, k, sg)
    else:
        place = Placement()
    if a.latency_ms is not None:
        lat = a.latency_ms
    else:
        lat, curve = estimate_latency(sample, grids, place, lo, hi, 5.0)
        est['latency_coarse_ms'] = lat
        est['latency_curve'] = [(c[0], None if not np.isfinite(c[1]) else round(c[1], 4), c[2]) for c in curve]
    if not np.isfinite(lat):
        sys.exit('no view with mirror content to estimate the latency from (a still, blank screen?)')
    if not a.placement:
        place, sc = estimate_placement(sample, grids, int(lat * 1e6), place, rect_m)
        est['placement_score'] = sc
    if a.latency_ms is None:
        lat, fine = estimate_latency(sample, grids, place, lat - 40, lat + 40, 2.0)
        est['latency_fine_curve'] = [(c[0], None if not np.isfinite(c[1]) else round(c[1], 4), c[2]) for c in fine]
        if not a.placement:
            place, sc = estimate_placement(sample, grids, int(lat * 1e6), place, rect_m, passes=1)
            est['placement_score'] = sc
    lat_ns = int(lat * 1e6)
    phot = fit_take(sample, grids, lat_ns, place, params=params)
    place0 = Placement(place.dx_m, place.dy_m, place.k, 0.0)
    est.update(latency_ms=lat, placement=dict(dx_mm=place.dx(rect_m) * 1000, dy_mm=place.dy_m * 1000, k=place.k,
                                              sigma=place.sigma),
               default_dx_mm=Placement().dx(rect_m) * 1000, rect_mm=[r * 1000 for r in rect_m],
               photometric=phot.to_json())
    truth = None
    if a.truth:
        tz = np.load(os.path.join(a.rec, 'truth.npz'))
        with open(os.path.join(a.rec, 'truth.json')) as f:
            tj = json.load(f)
        truth = dict(occ=tz['occ'], glare=tz['glare'], has=tz['has'], cams=tj['cams'], meta=tj)
    imgs, probs, clss, preds, mirs, meta, set_rows, sheets = [], [], [], [], [], [], [], []
    ev = dict(views=0, with_occ=0, missed=0, false_views=0, empty_views=0, tp=0, fp=0, fn=0, ious=[],
              glare_cells=0, glare_as_occ=0)
    W, H = GRID
    for s in sets:
        g = grids.get(s, s.t_ns + lat_ns, place0)
        if g is None:
            continue
        tm, m, on = g
        row = dict(i=s.i, t_ns=s.t_ns, mirror_dt_ms=(tm - s.t_ns - lat_ns) / 1e6, views={})
        for v in s.views:
            lab = label_view(v.c, v.valid, m, on, phot, s.rect_m, params, place.sigma)
            cf, vf = flipped(v.c, v.valid)
            labf = label_view(cf, vf, m, on, phot, s.rect_m, params, place.sigma)
            cell = s.rect_m[0] * 1000 / W * s.rect_m[1] * 1000 / H
            occ_mm2 = float((lab.cls == OCCLUDER).sum() * cell)
            imgs.append(np.clip(v.c, 0, 255).astype(np.uint8))
            probs.append(lab.prob)
            clss.append(lab.cls)
            preds.append(np.clip(lab.pred, 0, 255).astype(np.uint8))
            mirs.append(np.clip(np.where(on, m, 0), 0, 255).astype(np.uint8))
            meta.append(dict(take=take, i=s.i, cam=v.cam, agree=round(lab.agree, 4), agree_flip=round(labf.agree, 4),
                             ncc=round(lab.ncc, 4), ncc_flip=round(labf.ncc, 4), informative=lab.informative,
                             gain=[round(lab.gain[0], 3), round(lab.gain[1], 2)],
                             shift_mm=[round(lab.shift_mm[0], 2), round(lab.shift_mm[1], 2)], sigma=lab.sigma,
                             mirror_dt_ms=round(row['mirror_dt_ms'], 2), occluder_mm2=round(occ_mm2, 1),
                             glare_mm2=round(float((lab.cls == GLARE).sum() * cell), 1)))
            row['views'][v.cam] = dict(agree=lab.agree, agree_flip=labf.agree, ncc=lab.ncc, ncc_flip=labf.ncc,
                                       informative=lab.informative)
            if truth is not None and v.cam in truth['cams']:
                ci = truth['cams'].index(v.cam)
                if truth['has'][s.i, ci]:
                    sel = v.valid & on
                    gt = truth['occ'][s.i, ci] & sel
                    pr = (lab.cls == OCCLUDER) & sel
                    ev['views'] += 1
                    ev['tp'] += int((pr & gt).sum())
                    ev['fp'] += int((pr & ~gt).sum())
                    ev['fn'] += int((~pr & gt).sum())
                    gl = truth['glare'][s.i, ci] & sel & ~gt
                    ev['glare_cells'] += int(gl.sum())
                    ev['glare_as_occ'] += int((gl & pr).sum())
                    if gt.sum() * cell >= params.min_area_mm2:
                        ev['with_occ'] += 1
                        ev['missed'] += int(not (pr & gt).any())
                        ev['ious'].append(float((pr & gt).sum() / max((pr | gt).sum(), 1)))
                    elif not gt.any():
                        ev['empty_views'] += 1
                        ev['false_views'] += int(pr.sum() * cell >= params.min_area_mm2)
            if a.sheets and len(sheets) < a.sheets * 4:
                sheets.append((s.i, v.cam, tile(v.c, m, lab.pred, lab.cls, on)))
        vs = list(row['views'].values())
        row['agree'] = float(np.mean([x['agree'] for x in vs]))
        row['agree_flip'] = float(np.mean([x['agree_flip'] for x in vs]))
        row['ncc'] = float(np.mean([x['ncc'] for x in vs]))
        row['ncc_flip'] = float(np.mean([x['ncc_flip'] for x in vs]))
        row['informative'] = any(x['informative'] for x in vs)
        set_rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'views.npz'), img=np.stack(imgs), prob=np.stack(probs),
                        cls=np.stack(clss), pred=np.stack(preds), mirror=np.stack(mirs))
    backgrounds = [k for k, m_ in enumerate(meta) if m_['informative'] and m_['occluder_mm2'] == 0
                   and m_['agree'] >= 0.9]
    with open(os.path.join(a.out, 'meta.json'), 'w') as f:
        json.dump(dict(meta=meta, backgrounds=backgrounds, grid=GRID, args=vars(a), estimate=est,
                       params=vars(params), classes=dict(unknown=0, screen=SCREEN, occluder=OCCLUDER, glare=GLARE),
                       prob_of_class=PROB.tolist()), f)
    np.savez_compressed(os.path.join(a.out, 'fingers.npz'))
    with open(os.path.join(a.out, 'fingers.json'), 'w') as f:
        json.dump([], f)
    with open(os.path.join(a.out, 'sets.jsonl'), 'w') as f:
        for r in set_rows:
            f.write(json.dumps(r) + '\n')
    inf = [r for r in set_rows if r['informative']]

    def sep(key):
        d = np.array([r[key] - r[key + '_flip'] for r in inf])
        return dict(sets=len(d), right_better=float((d > 0).mean()) if len(d) else None,
                    margin_median=float(np.median(d)) if len(d) else None,
                    margin_p10=float(np.percentile(d, 10)) if len(d) else None)

    summary = dict(take=take, sets=len(idx), posed=len(sets), views=len(meta),
                   latency_ms=round(lat, 1), placement=est['placement'], default_dx_mm=round(est['default_dx_mm'], 2),
                   occluder_views=int(sum(1 for m_ in meta if m_['occluder_mm2'] > 0)),
                   backgrounds=len(backgrounds),
                   flip_agree=sep('agree'), flip_ncc=sep('ncc'),
                   seconds=round(time.time() - t_start, 1))
    if truth is not None:
        ious = ev.pop('ious')
        tj = truth['meta']
        summary['truth'] = dict(
            ev, iou_median=float(np.median(ious)) if ious else None,
            iou_p10=float(np.percentile(ious, 10)) if ious else None,
            iou_mean=float(np.mean(ious)) if ious else None,
            precision=ev['tp'] / max(ev['tp'] + ev['fp'], 1), recall=ev['tp'] / max(ev['tp'] + ev['fn'], 1),
            latency_true_ms=tj['latency_ms'], latency_error_ms=round(lat - tj['latency_ms'], 1),
            dx_true_minus_default_mm=tj['disp_dx_minus_default_mm'],
            dx_found_minus_default_mm=round(est['placement']['dx_mm'] - est['default_dx_mm'], 2))
    print(json.dumps(summary))
    if a.sheets and sheets:
        for s0 in range(0, len(sheets), 8):
            part = sheets[s0:s0 + 8]
            sheet = np.vstack([t for _, _, t in part])
            path = os.path.join(a.out, '%s-%02d.png' % (take, s0 // 8))
            cv2.imwrite(path, cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            print(path)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(summary, estimate=est), f)


if __name__ == '__main__':
    main()

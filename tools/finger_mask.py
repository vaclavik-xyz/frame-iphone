"""Finger cut-out masks over a recording (fip/fingers.py, docs/fingers.md).

Runs the tracker over a recording (or a views directory, fip/sources/views.py) with the
live setup's networks; for every posed set, each side camera's view of the screen
rectangle gets a screen score (the segmentation network's probability on the camera's
window around the screen) pulled onto the screen grid; the cameras are fused and turned
into an alpha mask (FingerMask). Prints how often the mask has holes, how large, and what
it costs; writes sheets of chosen sets and optionally a video.

Sheet rows, left to right (each the screen grid, long side horizontal, +x to the right):
left camera rectified | right camera rectified | screen score left | right | alpha (white:
overlay drawn) | composite: a stand-in picture drawn with the alpha over the left camera's
rectified view (what the wearer would see: the picture, and the camera where it is cut).
There is no ground truth for where fingers are: the sheets are for looking at.

Sets for the sheets: --pick, or N spread over the sets with the largest holes and N/4 at
random among sets without a hole (false holes would show there as well as missed fingers).

usage: python tools/finger_mask.py REC --seg S.onnx [--corners C.onnx --hybrid K=V ...] [--lit]
           [--mask-seg S.onnx] [--from-set A] [--to-set B] [--fuse mean|min|max]
           [--mask K=V ...] [--sheets N] [--pick i,j,...] [--video] [--out DIR] [--json F]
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
from fip.fingers import GRID, FingerCutout, MaskParams, _strip, holes_to_alpha, plane_maps, pull, shadow_on_plane  # noqa: E402
from fip.screen_net import ScreenNet  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.sources.views import ViewsSource, is_views_dir  # noqa: E402
from fip.tracker import SIDE, PhoneTracker  # noqa: E402


EYE_X = 0.0318      # the Frame's eyes in its head frame (getEyeToHeadTransform, 2026-12-16)


def lit_truth(rect: np.ndarray, rect_m=(0.146, 0.070), band: int = 8, island=(18, 16), sat: float = 245.0,
              dark: float = 200.0, min_cells: int = 95):
    """Where a finger covers a saturated (lit white) screen: the pixels darker than dark
    inside it, in blobs of at least min_cells (about 40 mm^2) that reach the band along the
    outline (a finger comes in from the edge; dark content in the middle is not one), or
    None when the view is not saturated (median under sat inside the band). Only for takes
    showing a plain white page (inhand-desk, the flash page's white phases): icons and text
    near the edge of a real app would count as fingers. Dark strips along an edge (the
    tracked rectangle a few mm off the screen shows the bezel, fip.fingers._strip) are not
    judged either. Returns (truth, excluded): the band along
    the outline and the Dynamic Island's zone at both short ends (island = (cells from the
    end, half height in cells)) are not judged."""
    h, w = rect.shape
    if np.median(rect[band:h - band, band:w - band]) < sat:
        return None
    excl = np.ones((h, w), bool)
    excl[band:h - band, band:w - band] = False
    excl[h // 2 - island[1]:h // 2 + island[1], :band + island[0]] = True
    excl[h // 2 - island[1]:h // 2 + island[1], w - band - island[0]:] = True
    t = cv2.morphologyEx((rect < dark).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    t &= ~excl
    n, lab, stats, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), connectivity=8)
    near = np.zeros((h, w), bool)
    near[band:band + 2] = near[h - band - 2:h - band] = True
    near[:, band:band + 2] = near[:, w - band - 2:w - band] = True
    reaches = np.bincount(lab[near], minlength=n) > 0
    keep = np.zeros(n, bool)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_cells) & reaches[1:]
    mm_x, mm_y = rect_m[0] * 1000 / w, rect_m[1] * 1000 / h
    for c in np.nonzero(keep)[0]:
        if _strip(stats[c], band, band, w, h, mm_x, mm_y, MaskParams()):
            keep[c] = False
            excl |= lab == c
    return keep[lab], excl


def make_net(seg, corners, **kw):
    if corners:
        from fip.corner_net import HybridScreenNet
        return HybridScreenNet(seg, corners, **kw)
    return ScreenNet(seg)


def stand_in(grid=GRID) -> np.ndarray:
    """A colourful BGR picture on the grid standing in for the mirror."""
    W, H = grid
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (160, 90, 40)
    img[:, ::16] = (255, 255, 255)
    img[::16, :] = (255, 255, 255)
    img[:, -12:] = (40, 200, 240)                      # +x end: the top
    return img


def rectified(img, cam, pose, size, grid=GRID):
    maps = plane_maps(cam, pose, size, grid)
    if maps is None:
        return np.zeros((grid[1], grid[0]), np.uint8)
    v, valid = pull(img.astype(np.float32), *maps)
    return np.where(valid, v, 0).clip(0, 255).astype(np.uint8)


def tile(row: dict) -> np.ndarray:
    W, H = GRID
    grey = [cv2.cvtColor(row['rect'][k], cv2.COLOR_GRAY2BGR) for k in SIDE]
    sc = [cv2.applyColorMap((np.clip(row['score'][k], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
          for k in SIDE]
    a = row['alpha']
    al = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    comp = (stand_in() * a[..., None] + grey[0] * (1 - a[..., None])).astype(np.uint8)
    parts = grey + sc + [al, comp]
    out = np.hstack([cv2.copyMakeBorder(p, 0, 2, 0, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for p in parts])
    cv2.putText(out, '%d %s hole %.1f%%' % (row['i'], row['kind'][0], 100 * row['hole']), (3, 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--seg', required=True, help="the tracker's segmentation network")
    ap.add_argument('--corners')
    ap.add_argument('--hybrid', action='append', default=[], metavar='K=V')
    ap.add_argument('--lit', action='store_true', help='the lit-quad detector as well (default: network alone, as live --no-lit)')
    ap.add_argument('--mask-seg', help="network for the mask (default: --seg)")
    ap.add_argument('--mask-kind', choices=('window', 'grid'), default='grid',
                    help="--mask-seg is a segmentation network on the camera's window, or the finger net on the grid")
    ap.add_argument('--from-set', type=int, default=0)
    ap.add_argument('--to-set', type=int)
    ap.add_argument('--fuse', default='min', choices=('mean', 'min', 'max'))
    ap.add_argument('--mask', action='append', default=[], metavar='K=V', help='MaskParams field, e.g. thresh=0.4')
    ap.add_argument('--max-side', type=int, default=384, help="the camera window's long side for the score, px")
    ap.add_argument('--sheets', type=int, default=24)
    ap.add_argument('--pick', help='comma-separated set indices for the sheets')
    ap.add_argument('--video', action='store_true', help='composite tiles of every posed set as an mp4 (15 fps)')
    ap.add_argument('--out')
    ap.add_argument('--json')
    ap.add_argument('--lit-truth', action='store_true',
                    help="score each camera's holes against lit_truth on saturated views")
    a = ap.parse_args()
    params = MaskParams(**{k: float(v) for k, v in (s.split('=', 1) for s in a.mask)})
    hyb = {k: json.loads(v) for k, v in (s.split('=', 1) for s in a.hybrid)}
    src = ViewsSource(a.rec) if is_views_dir(a.rec) else RecordingSource(a.rec)
    take = os.path.basename(a.rec.rstrip('/'))
    tr = PhoneTracker(src.cameras(), net=make_net(a.seg, a.corners, **hyb), lit=a.lit)
    cut = FingerCutout(a.mask_seg or a.seg, tr.cams, params, a.fuse, a.max_side, lens=tr.masks, keep_scores=True,
                       kind=a.mask_kind)
    eyes = {'L': np.array([-EYE_X, 0.0, 0.0]), 'R': np.array([EYE_X, 0.0, 0.0])}
    stop = len(src) if a.to_set is None else min(len(src), a.to_set)
    rows, step_ms, mask_ms, par = [], [], [], []
    lt = dict(views=0, with_finger=0, missed=0, false=0, tp=0, fp=0, fn=0, ious=[])
    lt_params = MaskParams(**dict(vars(params), grow=0.0, feather=0.0))
    for i in range(a.from_set, stop):
        fs = src.read(i)
        if not fs.frames:
            continue
        t0 = time.perf_counter()
        r = tr.step(fs)
        step_ms.append((time.perf_counter() - t0) * 1000)
        if r.pose is None:
            cut.mask.reset()
            continue
        c = cut.compute(fs, r.pose, tr.size)
        if c is None:
            continue
        mask_ms.append(c.ms)
        # parallax: a point h above the screen's centre, its shadow seen by each eye against
        # the mean of the two cameras' shadows (what the fused mask approximates)
        for h in (0.01, 0.02, 0.03):
            sh = {k: shadow_on_plane(r.pose, h, tr.cams[k].origin) for k in SIDE}
            se = {k: shadow_on_plane(r.pose, h, v) for k, v in eyes.items()}
            if all(v is not None for v in list(sh.values()) + list(se.values())):
                mid = (sh[SIDE[0]] + sh[SIDE[1]]) / 2
                par.append((h, max(np.linalg.norm(se['L'] - mid), np.linalg.norm(se['R'] - mid)) * 1000,
                            np.linalg.norm(se['L'] - se['R']) * 1000, float(np.linalg.norm(r.pose.t))))
        rect, sc_by = {}, {}
        for k in SIDE:
            f = fs.frames.get(k)
            rect[k] = rectified(f.image, tr.cams[k], r.pose, tr.size) if f is not None else np.zeros(GRID[::-1], np.uint8)
            got = c.scores.get(k)
            sc_by[k] = (np.where(got[1], got[0], 0.0) if got is not None else np.zeros(GRID[::-1])).astype(np.float16)
            truth = lit_truth(rect[k], c.rect_m) if a.lit_truth and got is not None and got[1].all() else None
            if truth is not None:
                gt, excl = truth
                pred = (holes_to_alpha(got[0] < params.thresh, c.rect_m, lt_params) < 0.5) & ~excl
                lt['views'] += 1
                lt['tp'] += int((pred & gt).sum())
                lt['fp'] += int((pred & ~gt).sum())
                lt['fn'] += int((~pred & gt).sum())
                lt.setdefault('per_view', []).append((i, k, int(gt.sum()), int(pred.sum()), int((pred & gt).sum())))
                if gt.any():
                    lt['with_finger'] += 1
                    lt['missed'] += int(not (pred & gt).any())
                    lt['ious'].append(float((pred & gt).sum() / max((pred | gt).sum(), 1)))
                elif pred.any():
                    lt['false'] += 1
        rows.append(dict(i=i, kind=r.kind, alpha=c.alpha.astype(np.float16), hole=float(1.0 - c.alpha.mean()),
                         rect=rect, score=sc_by))
    tr.close()
    n = stop - a.from_set
    holes = np.array([r['hole'] for r in rows]) if rows else np.zeros(0)
    pct = lambda v, q: float(np.percentile(v, q)) if len(v) else None  # noqa: E731
    m = dict(take=take, sets=n, posed=len(rows), fuse=a.fuse, params=vars(params),
             with_hole=int((holes > 0.005).sum()), hole_pct_median_when_hole=pct(holes[holes > 0.005] * 100, 50),
             hole_pct_p90=pct(holes * 100, 90),
             step_ms_median=pct(step_ms, 50), step_ms_p90=pct(step_ms, 90),
             mask_ms_median=pct(mask_ms, 50), mask_ms_p90=pct(mask_ms, 90),
             distance_m_median=pct([p[3] for p in par], 50))
    for h in (0.01, 0.02, 0.03):
        e = [p[1] for p in par if p[0] == h]
        lr = [p[2] for p in par if p[0] == h]
        m['parallax_%dmm' % round(h * 1000)] = dict(eye_vs_cams_median=pct(e, 50), eye_vs_cams_p90=pct(e, 90),
                                                     left_vs_right_eye_median=pct(lr, 50))
    if a.lit_truth:
        ious = lt.pop('ious')
        lt.update(iou_median=pct(ious, 50), iou_p10=pct(ious, 10),
                  precision=lt['tp'] / max(lt['tp'] + lt['fp'], 1), recall=lt['tp'] / max(lt['tp'] + lt['fn'], 1))
        m['lit_truth'] = lt
    per_view = m.get('lit_truth', {}).pop('per_view', [])
    print(json.dumps(m))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        if a.pick:
            want = {int(v) for v in a.pick.split(',')}
            sel = [r for r in rows if r['i'] in want]
        else:
            rng = np.random.default_rng(0)
            with_h = sorted([r for r in rows if r['hole'] > 0.005], key=lambda r: -r['hole'])
            without = [r for r in rows if r['hole'] <= 0.005]
            sel = [with_h[int(j)] for j in np.unique(np.linspace(0, len(with_h) - 1, min(a.sheets, len(with_h))).astype(int))] if with_h else []
            if without:
                sel += [without[int(j)] for j in rng.choice(len(without), min(len(without), max(1, a.sheets // 4)), replace=False)]
            sel.sort(key=lambda r: r['i'])
        for s in range(0, len(sel), 8):
            sheet = np.vstack([tile(r) for r in sel[s:s + 8]])
            path = os.path.join(a.out, '%s-%02d.png' % (take, s // 8))
            cv2.imwrite(path, cv2.resize(sheet, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))
            print(path)
        if a.video and rows:
            t0 = tile(rows[0])
            path = os.path.join(a.out, take + '.mp4')
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 15, (t0.shape[1], t0.shape[0]))
            for r in rows:
                vw.write(tile(r))
            vw.release()
            print(path)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(m, holes=[(r['i'], round(r['hole'], 4)) for r in rows], lit_truth_views=per_view), f)


if __name__ == '__main__':
    main()

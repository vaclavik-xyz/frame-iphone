"""Phase 1, step 1: what bright, screen-like patches the tracking cameras see in a recording.

For every sampled frame of every camera (bright and dark exposures) it finds the bright
connected patches and measures each: area, minimum-area rectangle, fill and solidity,
how many corners its hull simplifies to, mean level inside against a ring around it,
and how much of it is saturated. Writes:

  OUT/<take>/blobs.csv     one row per patch
  OUT/<take>/frames.csv    one row per camera frame (levels)
  OUT/<take>/sheet-NNN.png a few sets with the patches outlined, for looking at

usage: python tools/screen_survey.py REC_DIR... --out OUT [--every N] [--sheets K]
Runs on the headset (Frametop's container venv has numpy and OpenCV) or anywhere else.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.sources.recording import RecordingSource  # noqa: E402

MIN_AREA = 30
LEVEL = 0.5          # a patch is brighter than mean + LEVEL * (max - mean) ...
MIN_LEVEL = 60       # ... and at least this


def patches(img: np.ndarray, mask: np.ndarray):
    vals = img[mask > 0]
    mean, top = float(vals.mean()), float(vals.max())
    level = max(MIN_LEVEL, mean + LEVEL * (top - mean))
    bw = ((img >= level) & (mask > 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = []
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < MIN_AREA:
            continue
        x, y, w, h = stats[k, :4]
        x0, y0 = max(0, x - 6), max(0, y - 6)
        x1, y1 = min(img.shape[1], x + w + 6), min(img.shape[0], y + h + 6)
        comp = (lab[y0:y1, x0:x1] == k).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea) + [x0, y0]
        hull = cv2.convexHull(c)
        hull_area = max(cv2.contourArea(hull), 1.0)
        (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(c)
        peri = cv2.arcLength(hull, True)
        poly = cv2.approxPolyDP(hull, 0.03 * peri, True)
        roi = img[y0:y1, x0:x1]
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        inside = roi[comp > 0]
        out.append(dict(
            area=area, cx=float(rcx), cy=float(rcy), rect_w=float(max(rw, rh)), rect_h=float(min(rw, rh)),
            angle=float(ang), aspect=float(max(rw, rh) / max(min(rw, rh), 1e-6)),
            fill=float(area / max(rw * rh, 1.0)), solidity=float(area / hull_area), corners=len(poly),
            mean_in=float(inside.mean()), mean_ring=float(roi[ring].mean()) if ring.any() else 0.0,
            sat=float((inside >= 250).mean()), level=level, contour=c, poly=poly))
    return out, dict(mean=mean, max=top, p50=float(np.percentile(vals, 50)),
                     p99=float(np.percentile(vals, 99)), level=level)


def draw(img, ps):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for p in ps:
        quad = p['corners'] == 4 and p['solidity'] > 0.85
        cv2.drawContours(rgb, [p['contour']], -1, (0, 200, 255), 1)
        cv2.polylines(rgb, [p['poly']], True, (0, 255, 0) if quad else (0, 0, 255), 1)
    return rgb


def sheet(fs, masks, out_path):
    tiles = []
    for name in sorted(fs.frames):
        f = fs.frames[name]
        ps, _ = patches(f.image, masks[f.cam_id])
        t = draw(f.image, ps)
        s = 512 / max(t.shape)
        t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((512, 512, 3), np.uint8)
        canvas[:t.shape[0], :t.shape[1]] = t
        cv2.putText(canvas, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        tiles.append(canvas)
    while len(tiles) % 4:
        tiles.append(np.zeros((512, 512, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(out_path, np.vstack(rows))


def survey(rec: str, out: str, every: int, sheets: int):
    src = RecordingSource(rec, use_poses=False)
    take = os.path.basename(rec.rstrip('/'))
    od = os.path.join(out, take)
    os.makedirs(od, exist_ok=True)
    masks = {k: c.lens_mask(80) for k, c in src.cameras().items()}
    n = len(src)
    pick = set(int(i) for i in np.linspace(0, n - 1, sheets)) if n and sheets else set()
    bf = open(os.path.join(od, 'blobs.csv'), 'w', newline='')
    ff = open(os.path.join(od, 'frames.csv'), 'w', newline='')
    bcols = ['set', 'cam', 't_ms', 'area', 'cx', 'cy', 'rect_w', 'rect_h', 'angle', 'aspect', 'fill',
             'solidity', 'corners', 'mean_in', 'mean_ring', 'sat', 'level']
    bw, fw = csv.writer(bf), csv.writer(ff)
    bw.writerow(bcols)
    fw.writerow(['set', 'cam', 't_ms', 'mean', 'p50', 'p99', 'max', 'level', 'npatches'])
    t0 = None
    for i, fs in enumerate(src.sets(step=1)):
        if i % every and i not in pick:
            continue
        t0 = fs.t_ns if t0 is None else t0
        for name, f in fs.frames.items():
            ps, lv = patches(f.image, masks[f.cam_id])
            tms = (f.t_ns - t0) / 1e6
            fw.writerow([i, name, '%.1f' % tms] + ['%.1f' % lv[k] for k in ('mean', 'p50', 'p99', 'max', 'level')]
                        + [len(ps)])
            for p in ps:
                bw.writerow([i, name, '%.1f' % tms] + [('%.3f' % p[k]) if isinstance(p[k], float) else p[k]
                                                       for k in bcols[3:]])
        if i in pick:
            sheet(fs, masks, os.path.join(od, 'sheet-%04d.png' % i))
    bf.close()
    ff.close()
    print('%s: %d sets -> %s' % (take, n, od))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--sheets', type=int, default=6)
    a = ap.parse_args()
    for r in a.recs:
        survey(r, a.out, a.every, a.sheets)


if __name__ == '__main__':
    main()

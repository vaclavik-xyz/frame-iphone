"""Pseudo-labels for takes where the lit-quad tracker can't label (docs/network.md, "Dark-mode
phone in front of a laptop"): a dark-mode phone shows no bright outline, so
tools/nn_labels.py finds no anchors. Here the networks propose and geometry decides:

1. Every set on its own: in each side camera a pool of quads from the segmentation models
   (their mask outlines, at half and full size) and from CornerNet around each mask patch
   (a few crop margins). Every left x right pair that meets in space gets a stereo pose
   fit; it counts only with a small ray misfit (--max-rms, 3 mrad) and the screen's size
   (scale 0.85-1.0 of the model). A quad that takes in part of the laptop behind the phone
   cannot pass both: the two cameras see the phone and the laptop at different parallax.
2. Temporal agreement: a set's pose is kept ("anchor") only when poses of at least
   --support other sets within 0.25 s lie within 2 cm and 12 degrees of it.
3. Propagation, forwards and backwards from the anchors: the pose of the nearest anchor
   (or the interpolation between two) projected into each camera gives a box; CornerNet
   and the segmentation in that window give quads; a stereo pose that passes the same
   gates and lies within 2.5 cm / 12 degrees of the prediction is added ("prop"). Repeated
   until nothing is added.
4. Interpolation between anchors at most --max-gap s apart (tools/nn_labels.interpolate).

Writes labels.jsonl lines as tools/nn_labels.py does (src "anchor" for 2 and 3,
"interp" for 4), plus "kind": "net" | "prop" on the anchors.

usage: python tools/dark_labels.py REC|VIEWS --seg A.onnx [B.onnx ...] --corners C.onnx --out L.jsonl
                                   [--every 1] [--max-rms 0.003] [--support 2]
                                   [--scan 240 340 480 [--torch-corners C.pt]]

REC may be a views directory (tools/views_export.py). --scan adds CornerNet over a grid of
windows to step 1's pool: needed when the segmentation sees nothing (the dark-mode phone
over a dark-text laptop screen, 2026-12-15); --torch-corners runs it batched on a GPU.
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
from fip.corner_net import CROP_SIZE, CornerNet, decode_4peaks_numpy, extract_square_crop  # noqa: E402
from fip.detect import clockwise, fit_quad  # noqa: E402
from fip.geom import angle_deg, interp_pose  # noqa: E402
from fip.pose import DEFAULT_SIZE, Pose, stereo_pose  # noqa: E402
from fip.screen_net import ScreenNet  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.sources.views import ViewsSource, is_views_dir  # noqa: E402
from fip.tracker import SIDE, _closest_point  # noqa: E402
from tools.nn_labels import interpolate, project  # noqa: E402

SCALE = (0.85, 1.0)


def _normal_angle(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(A[:3, 2] @ B[:3, 2]), -1, 1))))


def _dedupe(quads: list[np.ndarray], tol: float = 1.5) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for q in quads:
        q = clockwise(np.asarray(q, float))
        if all(min(np.abs(np.roll(q, s, axis=0) - o).sum(axis=1).mean() for s in range(4)) > tol for o in out):
            out.append(q)
    return out


class Proposer:
    def __init__(self, seg_paths, corner_path, min_conf=0.5, scan_sides=(), torch_corners=None,
                 scan_conf=0.5):
        self.segs = [ScreenNet(p) for p in seg_paths]
        self.cn = CornerNet(corner_path, min_conf=min_conf)
        self.scan_sides, self.scan_conf = tuple(scan_sides), scan_conf
        self.torch = None
        if torch_corners:
            import torch
            from tools.corner_train import CornerNetModel
            dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            m = CornerNetModel(pretrained=False, backbone='mbv3_large', out_channels=1)
            m.load_state_dict(torch.load(torch_corners, map_location=dev, weights_only=True))
            self.torch = (torch, m.to(dev).eval(), dev)

    def _predict_batch(self, crops):
        """[(corners_norm or None, presence)] for a list of 256x256 uint8 crops."""
        if self.torch is None:
            return [self.cn.predict_crop(c) for c in crops]
        torch, m, dev = self.torch
        out = []
        for k in range(0, len(crops), 256):
            x = torch.from_numpy(np.stack(crops[k:k + 256]).astype(np.float32)[:, None] / 255.0 - 0.5).to(dev)
            with torch.no_grad():
                hm, pr = m(x)
            hm = hm.float().cpu().numpy()
            pr = torch.sigmoid(pr.float()).cpu().numpy().ravel()
            for h, p in zip(hm, pr):
                out.append((decode_4peaks_numpy(h[0]), float(p)))
        return out

    def scan(self, img, mask):
        """CornerNet over a grid of square windows (sides scan_sides, stride 0.3 side) in the
        lens circle: proposals where the segmentation sees nothing (a dark-mode phone over
        a dark-text laptop screen). Each hit is looked at again centred on its quad."""
        if not self.scan_sides:
            return []
        H, W = img.shape
        boxes, crops = [], []
        for side in self.scan_sides:
            st = max(16, int(0.3 * side))
            for cy in range(side // 2, H - side // 4, st):
                for cx in range(side // 2, W - side // 4, st):
                    if mask is not None and mask[min(H - 1, cy), min(W - 1, cx)] == 0:
                        continue
                    sx0, sy0 = cx - side // 2, cy - side // 2
                    boxes.append((sx0, sy0, side))
                    crops.append(extract_square_crop(img, sx0, sy0, side, CROP_SIZE))
        hits = []
        for (sx0, sy0, side), (q, p) in zip(boxes, self._predict_batch(crops)):
            if q is not None and p >= self.scan_conf:
                hits.append((p, clockwise(q * side + [sx0, sy0])))
        hits.sort(key=lambda h: -h[0])
        hits = _dedupe([q for _, q in hits], tol=6.0)[:8]
        # recentre: margin 1.3 and 1.65 around each hit's quad
        boxes2, crops2 = [], []
        for q in hits:
            (x0, y0), (x1, y1) = q.min(axis=0), q.max(axis=0)
            for mg in (1.3, 1.65):
                side = int(round(max(x1 - x0, y1 - y0, 16) * mg))
                sx0, sy0 = int(round((x0 + x1 - side) / 2)), int(round((y0 + y1 - side) / 2))
                boxes2.append((sx0, sy0, side))
                crops2.append(extract_square_crop(img, sx0, sy0, side, CROP_SIZE))
        out = list(hits)
        for (sx0, sy0, side), (q, p) in zip(boxes2, self._predict_batch(crops2)):
            if q is not None and p >= self.scan_conf:
                out.append(clockwise(q * side + [sx0, sy0]))
        return out

    def _corner_quads(self, img, box, margins=(1.3, 1.65, 2.0)):
        x0, y0, x1, y1 = box
        out = []
        if x1 - x0 < 10 or y1 - y0 < 10:
            return out
        H, W = img.shape
        for m in margins:
            q, p = self._box(img, x0, y0, x1, y1, m)
            if q is None:
                continue
            out.append(q)
            (a0, b0), (a1, b1) = q.min(axis=0), q.max(axis=0)
            q2, _ = self._box(img, a0, b0, a1, b1, 1.65)   # recentred
            if q2 is not None:
                out.append(q2)
        return out

    def _box(self, img, x0, y0, x1, y1, margin):
        side = max(64, int(round(max(x1 - x0, y1 - y0) * margin)))
        sx0, sy0 = int(round((x0 + x1 - side) / 2)), int(round((y0 + y1 - side) / 2))
        q, p = self._predict_batch([extract_square_crop(img, sx0, sy0, side, CROP_SIZE)])[0]
        if q is None or p < self.cn.min_conf:
            return None, p
        return clockwise(q * side + [sx0, sy0]), p

    def quads(self, img, mask, roi=None):
        """Quads in one camera image (whole image, or only in roi = (x0, y0, x1, y1))."""
        H, W = img.shape
        out = []
        boxes = []
        if roi is not None:
            x0, y0, x1, y1 = (int(round(v)) for v in roi)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 - x0 < 16 or y1 - y0 < 16:
                return []
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        sub = img[y0:y1, x0:x1]
        s = 0.5 if max(sub.shape) > 400 else 1.0
        for net in self.segs:
            p = net.prob(sub, s)
            bw = (p >= net.threshold).astype(np.uint8)
            if mask is not None:
                ms = cv2.resize(mask[y0:y1, x0:x1], (bw.shape[1], bw.shape[0]), interpolation=cv2.INTER_NEAREST)
                bw &= (ms > 0).astype(np.uint8)
            cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                if cv2.contourArea(c) < 250 * s * s:
                    continue
                bx, by, bw_, bh_ = cv2.boundingRect(c)
                boxes.append(((bx) / s + x0, (by) / s + y0, (bx + bw_) / s + x0, (by + bh_) / s + y0))
                fq = fit_quad(c)
                if fq is not None:
                    out.append(fq[0] / s + [x0, y0])
            # full-size quads in a window around each patch (ScreenNet's two passes)
            for cand in net.candidates(img, mask, roi=roi, coarse=0.25 if roi is None else 0.25, refine=True):
                out.append(cand.corners)
        if roi is not None:
            boxes.append((x0 + 0.1 * (x1 - x0), y0 + 0.1 * (y1 - y0), x1 - 0.1 * (x1 - x0), y1 - 0.1 * (y1 - y0)))
        else:
            out += self.scan(img, mask)
        for b in boxes:
            out += self._corner_quads(img, b)
        return _dedupe(out)


def stereo_candidates(cams, quads, max_rms, max_miss=0.02, size=DEFAULT_SIZE):
    L, R = cams[SIDE[0]], cams[SIDE[1]]
    out = []
    for a in quads.get(SIDE[0], []):
        ra = L.rays(a.mean(axis=0)[None])[0]
        for b in quads.get(SIDE[1], []):
            rb = R.rays(b.mean(axis=0)[None])[0]
            X, miss = _closest_point(L.origin, ra, R.origin, rb)
            if X is None or miss > max_miss or not 0.12 < np.linalg.norm(X) < 1.2:
                continue
            p = stereo_pose(L, a, R, b, size)
            if p is None or not SCALE[0] < p.scale < SCALE[1] or p.rms_rad > max_rms:
                continue
            out.append((p, a, b))
    return out


def to4(p: Pose) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = p.R, p.t
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--seg', nargs='+', required=True)
    ap.add_argument('--corners', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--max-rms', type=float, default=0.003)
    ap.add_argument('--support', type=int, default=2)
    ap.add_argument('--max-gap', type=float, default=0.35)
    ap.add_argument('--cache', help='npz of pass 1 to reuse / write')
    ap.add_argument('--scan', type=int, nargs='*', default=[], metavar='SIDE',
                    help='CornerNet sliding-window proposals with these window sides (px), e.g. 240 340 480')
    ap.add_argument('--scan-conf', type=float, default=0.5)
    ap.add_argument('--torch-corners', help='the CornerNet .pt (mbv3_large, peaks) for batched GPU inference')
    a = ap.parse_args()

    src = ViewsSource(a.rec) if is_views_dir(a.rec) else RecordingSource(a.rec)
    cams = src.cameras()
    masks = {k: cams[k].lens_mask(85) for k in SIDE}
    prop = Proposer(a.seg, a.corners, scan_sides=a.scan, torch_corners=a.torch_corners, scan_conf=a.scan_conf)
    n = len(src)
    times, heads = [], []
    for i in range(n):
        fs = src.read(i)
        f = fs.frames.get(SIDE[0]) or fs.frames.get(SIDE[1])
        times.append(fs.t_ns)
        heads.append(None if f is None else f.head_pose)

    # ---- 1. every set on its own
    t0 = time.time()
    per: dict[int, list] = {}
    if a.cache and os.path.exists(a.cache):
        per = {int(k): v for k, v in np.load(a.cache, allow_pickle=True)['per'].item().items()}
        print('pass 1 from cache: %d sets' % len(per))
    else:
        for i in range(0, n, a.every):
            if heads[i] is None:
                continue
            fs = src.read(i)
            quads = {k: prop.quads(fs.frames[k].image, masks[k]) for k in SIDE if k in fs.frames}
            sc = stereo_candidates(cams, quads, a.max_rms)
            per[i] = [(heads[i] @ to4(p), p.rms_rad, p.scale) for p, _, _ in sc]
            if i % 100 == 0:
                print('  set %d/%d  quads %s  poses %d  %.0f s' % (i, n, {k: len(v) for k, v in quads.items()},
                                                                   len(sc), time.time() - t0), flush=True)
        if a.cache:
            np.savez(a.cache, per=np.array(per, dtype=object))
    print('pass 1: %d of %d sets with a stereo pose  (%.0f s)' % (sum(bool(v) for v in per.values()), len(per),
                                                               time.time() - t0), flush=True)

    # ---- 2. temporal agreement
    idx = sorted(per)
    anchors: dict[int, tuple] = {}
    for k_i, i in enumerate(idx):
        best = None
        nb = [j for j in idx[max(0, k_i - 40):k_i + 41] if j != i and abs(times[j] - times[i]) <= 0.25e9]
        for W, rms, sc in per[i]:
            sup = 0
            for j in nb:
                if any(np.linalg.norm(V[:3, 3] - W[:3, 3]) < 0.02 and _normal_angle(V, W) < 12 for V, _, _ in per[j]):
                    sup += 1
            if sup >= a.support and (best is None or (sup, -rms) > (best[3], -best[1])):
                best = (W, rms, sc, sup)
        if best is not None:
            anchors[i] = (best[0], best[1], best[2], 'net')
    print('pass 2: %d anchors' % len(anchors), flush=True)

    # ---- 3. propagation from the anchors
    def predict(i):
        before = [j for j in anchors if j < i and times[i] - times[j] < 0.4e9]
        after = [j for j in anchors if j > i and times[j] - times[i] < 0.4e9]
        if before and after:
            j0, j1 = max(before), min(after)
            A, B = anchors[j0][0], anchors[j1][0]
            if angle_deg(A[:3, :3], B[:3, :3]) > 90:
                B = B.copy()
                B[:3, :3] = B[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            return interp_pose(A, B, (times[i] - times[j0]) / (times[j1] - times[j0]))
        if before:
            return anchors[max(before)][0]
        if after:
            return anchors[min(after)][0]
        return None

    fresh = set(anchors)
    for rnd in range(4):
        added = 0
        # only sets near anchors added in the round before (all anchors in round 0)
        fresh_t = sorted(times[j] for j in fresh)
        near = lambda i: bool(fresh_t) and min(abs(times[i] - t) for t in fresh_t) < 0.4e9  # noqa: E731
        order = [i for i in range(0, n, a.every) if i not in anchors and heads[i] is not None and near(i)]
        fresh = set()
        for i in order:
            P = predict(i)
            if P is None:
                continue
            fs = src.read(i)
            head = heads[i]
            Ph = np.linalg.inv(head) @ P
            pose = Pose(Ph[:3, :3], Ph[:3, 3], 0.92)
            quads = {}
            for k in SIDE:
                uv, depth = cams[k].project(pose.corners())
                if (depth <= 0.05).any() or k not in fs.frames:
                    continue
                lo, hi = uv.min(axis=0), uv.max(axis=0)
                pad = 0.25 * float(max(hi - lo)) + 12
                roi = (lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad)
                q = prop.quads(fs.frames[k].image, masks[k], roi=roi)
                q += prop._corner_quads(fs.frames[k].image, (lo[0], lo[1], hi[0], hi[1]))
                quads[k] = _dedupe(q)
            sc = stereo_candidates(cams, quads, a.max_rms)
            ok = []
            for p, _, _ in sc:
                W = head @ to4(p)
                if np.linalg.norm(W[:3, 3] - P[:3, 3]) < 0.025 and _normal_angle(W, P) < 12:
                    ok.append((W, p.rms_rad, p.scale))
            if ok:
                W, rms, s = min(ok, key=lambda o: np.linalg.norm(o[0][:3, 3] - P[:3, 3]) + 0.002 * o[1] / 1e-3)
                anchors[i] = (W, rms, s, 'prop')
                fresh.add(i)
                added += 1
        print('pass 3 round %d: +%d  (%d anchors)' % (rnd, added, len(anchors)), flush=True)
        if not added:
            break

    if not anchors:
        print('no anchors')
        return
    # ---- 4. interpolation and output
    anc = [(i, times[i], anchors[i][0], anchors[i][2]) for i in sorted(anchors)]
    scale = float(np.median([s for *_, s in anc]))
    size = (DEFAULT_SIZE[0] * scale, DEFAULT_SIZE[1] * scale)
    lab = interpolate(anc, times, a.max_gap)
    nk = {'anchor': 0, 'interp': 0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        for i in sorted(lab):
            if heads[i] is None:
                continue
            W, kind = lab[i]
            nk[kind] += 1
            corners, vis = project(cams, heads[i], W, size)
            rec = {'i': i, 't_ns': times[i], 'src': kind, 'scale': scale, 'world': W.tolist(),
                   'corners': corners, 'vis': vis}
            if i in anchors:
                rec['kind'] = anchors[i][3]
                rec['rms_mrad'] = round(anchors[i][1] * 1000, 3)
            f.write(json.dumps(rec) + '\n')
    print('%s: %d sets, %d anchors (%d net, %d prop), %d interpolated, scale %.3f -> %s' % (
        os.path.basename(a.rec.rstrip('/')), n, nk['anchor'], sum(v[3] == 'net' for v in anchors.values()),
        sum(v[3] == 'prop' for v in anchors.values()), nk['interp'], scale, a.out))


if __name__ == '__main__':
    main()

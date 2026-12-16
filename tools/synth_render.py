"""Render synthetic stereo views of the phone in procedural hands (fip.synth, docs/network.md
"Synthetic renderer") into a training directory the screen networks read.

Each sample is one scene drawn in both side cameras (the real KB4 calibration of a
recording: --calib DIR with xrservice.json and device_config.json) over a real stereo pair
of background views (--bg: training exports, only views without a phone, i.e. corners
null; takes matching --exclude never used). Views whose label rectangle is cut by the
image's edge are not written (as tools/nn_export.py).

--bank LABELS.jsonl ... (tools/dark_labels.py / nn_labels.py output with both cameras'
corners): real phone poses (stereo fits, sets below --bank-to-set) that half of the scenes
start from, jittered.

writes OUT/img/<take>_<i>_<cam>.jpg, OUT/mask/<take>_<i>_<cam>.png (fip.synth.labels
MASK_CLASSES) and appends to OUT/manifest.jsonl (fip.synth.labels.manifest_line).

usage: python tools/synth_render.py OUT --calib DIR --bg DATA... [--n 1000] [--take synth-a]
           [--seed 0] [--start 0] [--bank L.jsonl ...] [--exclude SUBSTR ...] [--device cuda]
           [--scenario one_hand] [--back-p 0.15] [--kinds pill keypad ...]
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
from fip import factory_calib  # noqa: E402
from fip.pose import DEFAULT_SIZE, stereo_pose  # noqa: E402
from fip.synth import labels as lb  # noqa: E402
from fip.synth.scene import sample_scene  # noqa: E402

SIDE = ('slam_left', 'slam_right')


def background_pairs(dirs, exclude=()):
    """[(left path, right path)] of views without a phone, both cameras of one set."""
    sets = {}
    for d in dirs:
        base = d if os.path.isdir(d) else os.path.dirname(d)
        path = os.path.join(d, 'manifest.jsonl') if os.path.isdir(d) else d
        for line in open(path):
            if not line.strip():
                continue
            it = json.loads(line)
            if it['corners'] is not None or it.get('src') == 'synth' or any(x in it['take'] for x in exclude):
                continue
            sets.setdefault((it['take'], it['i']), {})[it['cam']] = os.path.join(base, it['file'])
    return [(v[SIDE[0]], v[SIDE[1]]) for v in sets.values() if all(k in v for k in SIDE)]


def pose_bank(files, cams, to_set=None, max_rms=0.003):
    """head_from_label poses (N, 4, 4) from labels with both cameras' corners."""
    out = []
    for f in files:
        for line in open(f):
            it = json.loads(line)
            c = it.get('corners') or {}
            if to_set is not None and it['i'] >= to_set:
                continue
            if not all(k in c and c[k] is not None for k in SIDE):
                continue
            p = stereo_pose(cams[SIDE[0]], np.asarray(c[SIDE[0]]), cams[SIDE[1]], np.asarray(c[SIDE[1]]), DEFAULT_SIZE)
            if p is None or p.rms_rad > max_rms:
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = p.R, p.t
            out.append(T)
    return np.array(out)


def augment_bg(img, cam, rng):
    """A background view turned about the principal point (head roll) and maybe mirrored."""
    if rng.random() < 0.5:
        M = cv2.getRotationMatrix2D((cam.cx, cam.cy), float(rng.uniform(-35, 35)), 1.0)
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--calib', required=True)
    ap.add_argument('--bg', nargs='+', required=True)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--bank', nargs='*', default=[])
    ap.add_argument('--bank-to-set', type=int, default=None)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--take', default='synth-a')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--scenario', default=None)
    ap.add_argument('--back-p', type=float, default=0.15)
    ap.add_argument('--kinds', nargs='*', default=None, help='display content kinds to draw from (default: all)')
    a = ap.parse_args()

    from fip.synth.render import Renderer
    cams = factory_calib.load_dir(a.calib)
    cams = {k: cams[k] for k in SIDE}
    bgs = background_pairs(a.bg, a.exclude)
    if not bgs:
        sys.exit('no background pairs')
    bank = pose_bank(a.bank, cams, a.bank_to_set) if a.bank else None
    print('backgrounds %d pairs, pose bank %d' % (len(bgs), 0 if bank is None else len(bank)), flush=True)
    for sub in ('img', 'mask'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    man = open(os.path.join(a.out, 'manifest.jsonl'), 'a')
    rend = Renderer(cams, a.device)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    n_views = 0
    counts = {}
    for i in range(a.start, a.start + a.n):
        scene = sample_scene(rng, cams, bank, scenario=a.scenario, back=bool(rng.random() < a.back_p),
                             kinds=tuple(a.kinds) if a.kinds else None)
        bl, br = bgs[int(rng.integers(len(bgs)))]
        for cam_name, bpath in zip(SIDE, (bl, br)):
            cam = cams[cam_name]
            lab = lb.view_labels(cam, scene.head_from_phone)
            if lab['status'] == 'partial':
                continue
            bg = augment_bg(cv2.imread(bpath, cv2.IMREAD_GRAYSCALE), cam, rng)
            img, mask = rend.render(scene, cam_name, bg, rng)
            name = '%s_%06d_%s' % (a.take, i, cam_name)
            cv2.imwrite(os.path.join(a.out, 'img', name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, scene.look.jpeg])
            cv2.imwrite(os.path.join(a.out, 'mask', name + '.png'), mask)
            extra = {'mask': 'mask/%s.png' % name, 'scenario': scene.scenario, 'content': scene.kind,
                     'back': scene.back, 'hands': scene.meta.get('hands', []), 'bg': os.path.basename(bpath),
                     'motion_px': round(scene.look.motion_px, 2)}
            man.write(json.dumps(lb.manifest_line('img/%s.jpg' % name, a.take, i, cam_name, lab,
                                                   scene.head_from_phone, extra)) + '\n')
            n_views += 1
            counts[lab['status']] = counts.get(lab['status'], 0) + 1
        if (i - a.start + 1) % 50 == 0:
            man.flush()
            dt = time.time() - t0
            print('%d scenes, %d views, %.2f views/s %s' % (i - a.start + 1, n_views, n_views / dt, counts), flush=True)
    man.close()
    dt = time.time() - t0
    print('done: %d scenes, %d views in %.0f s (%.2f views/s) %s' % (a.n, n_views, dt, n_views / max(dt, 1e-9), counts))


if __name__ == '__main__':
    main()

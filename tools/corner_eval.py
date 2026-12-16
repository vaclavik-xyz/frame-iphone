"""Offline stress-test evaluator for CornerNet ONNX models on held-out validation splits.

Evaluates one or more CornerNet ONNX models across four regimes:
  1. clean: held-out validation crops as recorded
  2. fingers: synthetic finger occlusion over display edges/corners
  3. blur: synthetic directional motion blur (11 px kernel)
  4. dark_ui: synthetic dark UI / keyboard painted on the display
  5. dark_scene: the dark-mode scene of tools/dark_synth.py on the whole view (dark-mode
     text on the phone, a dark-text laptop screen behind it, maybe two thumbs)
  neg: background & negative crops (false positive rate at --min-conf); neg_dark: the
  same crops with dark-text laptop/monitor screens pasted in

usage:
  python tools/corner_eval.py MODEL [MODEL ...] --data DATA... \\
      --val-tail 20261213-161537-inhand-desk:300 20261213-212306-flash:1100
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.corner_net import CROP_SIZE, CornerNet, extract_square_crop  # noqa: E402
from tools.dark_synth import augment_dark  # noqa: E402
from tools.corner_train import apply_motion_blur, canonical_quad, synth_screen_ui  # noqa: E402
from tools.nn_train import load_manifest, occlude_fingers  # noqa: E402


def _corner_err_px(pred_norm: np.ndarray, gt_norm: np.ndarray, side: float) -> float:
    return float(min(
        np.linalg.norm((pred_norm - np.roll(gt_norm, s, axis=0)) * side, axis=1).mean()
        for s in range(4)
    ))


def build_val_cases(data_dirs: list[str], val_tails: dict[str, int], seed: int = 42):
    rows = load_manifest(data_dirs)
    val = [r for r in rows if r['take'] in val_tails and r['i'] >= val_tails[r['take']]]
    rng = np.random.default_rng(seed)
    drng = np.random.default_rng([seed, 1])   # the dark regimes' own stream: the old ones stay comparable
    pos_cases = []
    neg_crops = []
    neg_dark = []
    for r in val:
        img = cv2.imread(r['path'], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        if r['corners'] is None:
            side = int(rng.integers(220, 480))
            sx0 = int(rng.integers(0, max(1, w - side)))
            sy0 = int(rng.integers(0, max(1, h - side)))
            neg_crops.append(extract_square_crop(img, sx0, sy0, side, CROP_SIZE))
            dimg = augment_dark(img.copy(), None, drng, p_distract=1.0)
            neg_dark.append(extract_square_crop(dimg, sx0, sy0, side, CROP_SIZE))
            continue
        q = canonical_quad(np.asarray(r['corners'], dtype=np.float32))
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(64, int(round(max(x1 - x0, y1 - y0) * 1.55)))
        sx0 = int(round(cx - side * 0.5))
        sy0 = int(round(cy - side * 0.5))
        crop = extract_square_crop(img, sx0, sy0, side, CROP_SIZE)
        gt_norm = (q - np.array([sx0, sy0], dtype=np.float32)) / float(side)
        gt_px = gt_norm * CROP_SIZE
        # Synthetic finger occlusion, directional motion blur, and dark UI/keyboard
        crop_fing = occlude_fingers(crop.copy(), gt_px, rng)
        crop_blur = apply_motion_blur(crop.copy(), rng)
        crop_ui = synth_screen_ui(crop.copy(), gt_px, rng)
        dimg = augment_dark(img.copy(), q, drng, p_ui=1.0, p_distract=1.0, p_thumbs=0.5)
        crop_dark = extract_square_crop(dimg, sx0, sy0, side, CROP_SIZE)
        pos_cases.append((crop, crop_fing, crop_blur, crop_ui, crop_dark, gt_norm, float(side)))
        # Also sample one background crop away from the phone
        for _ in range(4):
            ns = int(rng.integers(220, 480))
            nx0 = int(rng.integers(0, max(1, w - ns)))
            ny0 = int(rng.integers(0, max(1, h - ns)))
            if nx0 + ns < x0 or nx0 > x1 or ny0 + ns < y0 or ny0 > y1:
                neg_crops.append(extract_square_crop(img, nx0, ny0, ns, CROP_SIZE))
                dimg = augment_dark(img.copy(), q, drng, p_ui=0.0, p_distract=1.0, p_thumbs=0.0)
                neg_dark.append(extract_square_crop(dimg, nx0, ny0, ns, CROP_SIZE))
                break
    return pos_cases, neg_crops, neg_dark


def eval_model(path: str, pos_cases, neg_crops, min_conf: float = 0.95, neg_dark=()):
    net = CornerNet(path, min_conf=min_conf)
    regimes = {k: {'err': [], 'hit': 0} for k in ('clean', 'fingers', 'blur', 'dark_ui', 'dark_scene')}
    t_ms = []
    for crop, crop_fing, crop_blur, crop_ui, crop_dark, gt_norm, side in pos_cases:
        for key, im in (('clean', crop), ('fingers', crop_fing), ('blur', crop_blur), ('dark_ui', crop_ui),
                        ('dark_scene', crop_dark)):
            t0 = time.perf_counter()
            coords, prob = net.predict_crop(im)
            if key == 'clean':
                t_ms.append((time.perf_counter() - t0) * 1000.0)
            if coords is not None and prob >= min_conf:
                regimes[key]['hit'] += 1
            if coords is not None:
                regimes[key]['err'].append(_corner_err_px(coords, gt_norm, side))
            else:
                regimes[key]['err'].append(side)
    fp = 0
    for im in neg_crops:
        _, prob = net.predict_crop(im)
        if prob >= min_conf:
            fp += 1
    fp_dark = sum(net.predict_crop(im)[1] >= min_conf for im in neg_dark)
    n = max(1, len(pos_cases))
    out = {'model': os.path.basename(path), 'n_pos': len(pos_cases), 'n_neg': len(neg_crops),
           'fp': fp, 'fp_dark': int(fp_dark), 'n_neg_dark': len(neg_dark), 'fp_rate': fp / max(1, len(neg_crops)), 'mac_ms_med': float(np.median(t_ms))}
    for key, d in regimes.items():
        arr = np.array(d['err'])
        out[key] = {
            'recall': d['hit'] / n,
            'med_px': float(np.median(arr)),
            'p90_px': float(np.percentile(arr, 90)),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description='Stress-test CornerNet ONNX models on held-out val.')
    ap.add_argument('models', nargs='+', help='ONNX model path(s)')
    ap.add_argument('--data', nargs='+', required=True, help='dataset directories')
    ap.add_argument('--val-tail', nargs='+', required=True, help='TAKE:SET entries')
    ap.add_argument('--min-conf', type=float, default=0.95)
    args = ap.parse_args()

    val_tails = {s.split(':')[0]: int(s.split(':')[1]) for s in args.val_tail}
    pos_cases, neg_crops, neg_dark = build_val_cases(args.data, val_tails)
    print(f'val split: {len(pos_cases)} positive, {len(neg_crops)} negative  (min_conf={args.min_conf})')
    print(f'{"model":<26} {"clean med/p90 (rec)":<21} {"fingers med/p90 (rec)":<22} {"blur med/p90 (rec)":<21} {"dark_ui med/p90 (rec)":<22} {"dark_scene med/p90 (rec)":<25} {"FP":<7} {"FP dark":<8} {"ms"}')
    for m in args.models:
        r = eval_model(m, pos_cases, neg_crops, min_conf=args.min_conf, neg_dark=neg_dark)
        def fmt(k):
            d = r[k]
            return f"{d['med_px']:.2f}/{d['p90_px']:.2f} ({d['recall']*100:.0f}%)"
        print(f"{r['model']:<26} {fmt('clean'):<21} {fmt('fingers'):<22} {fmt('blur'):<21} {fmt('dark_ui'):<22} {fmt('dark_scene'):<25} {r['fp']}/{r['n_neg']:<5} {r['fp_dark']}/{r['n_neg_dark']:<5} {r['mac_ms_med']:.2f}")


if __name__ == '__main__':
    main()

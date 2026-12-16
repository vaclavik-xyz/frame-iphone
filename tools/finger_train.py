"""Train the finger net (fip/fingers.py GridNet, docs/fingers.md) on tools/finger_data.py output.

The input is one side camera's view of the tracked screen warped to the screen grid
(GRID, long side horizontal); the output, per cell, whether a finger (anything between
the camera and the glass) covers it. Each training sample is one of:

- paste: a clean background view with 1-3 real fingers from the bank pasted at their own
  edge, slid along it, mirrored with the view, their brightness scaled;
- synthetic: a background with a shaded capsule finger from a random edge;
- real: any view with its pseudo-label (the cleaned holes of cells under 0.4 screen
  probability are finger, cells over 0.75 screen, the rest and the outline's band outside
  a hole left out), only when both cameras of the set agree whether there is a hole (a
  hole one camera alone sees is not trusted);
- negative: a background with hard negatives drawn on the screen and labelled screen:
  white pills (iOS buttons), glare blobs and streaks, dark-grey buttons, text lines; half
  of them with a pasted finger as well.

All of them shifted and scaled by a few cells (the tracked rectangle's error), with
brightness, gamma, blur and noise. Takes held out of tools/finger_data.py stay out; --val
takes are held out of training here and give the IoU printed per epoch.

--synth DIR ... (tools/synth_grid.py output: rendered views on the grid with exact finger
cells) adds a fifth kind of sample, drawn with probability --synth-p: a synthetic view with
its exact label, every cell weighted (docs/network.md, "Synthetic renderer"). --init starts
from a trained net of the same width (fine-tuning).

usage: python tools/finger_train.py DATA_DIR --out models/fingers-g1.onnx [--epochs 60]
           [--val TAKE_SUBSTR ...] [--width 16] [--init fingers-g2-w8.pt]
           [--synth DIR ... --synth-p 0.35]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.fingers import GRID, MaskParams, holes_to_alpha  # noqa: E402

W, H = GRID
RECT_M = (0.146, 0.070)          # as tools/finger_data.py
EDGE = 8                         # cells (about 5 mm) along the outline where pseudo-labels are not trusted


# ---- model

def cbr(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class FingerNet(nn.Module):
    """A small U-Net on the 96 x 224 grid: four levels down to 1/16 with a dilated block,
    logits at half size, upsampled to the grid in the graph."""

    def __init__(self, w=16):
        super().__init__()
        a, b, c, d = w, 2 * w, 4 * w, 6 * w
        self.stem = nn.Sequential(cbr(1, a, 2), cbr(a, a))                # 1/2
        self.e2 = nn.Sequential(cbr(a, b, 2), cbr(b, b))                  # 1/4
        self.e3 = nn.Sequential(cbr(b, c, 2), cbr(c, c))                  # 1/8
        self.e4 = nn.Sequential(cbr(c, d, 2), cbr(d, d), cbr(d, d, d=2), cbr(d, d, d=4))   # 1/16
        self.u3 = cbr(d + c, c)
        self.u2 = cbr(c + b, b)
        self.u1 = cbr(b + a, a)
        self.head = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        s = self.stem(x)
        e2 = self.e2(s)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        y = self.u3(torch.cat([F.interpolate(e4, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], 1))
        y = self.u2(torch.cat([F.interpolate(y, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], 1))
        y = self.u1(torch.cat([F.interpolate(y, size=s.shape[2:], mode='bilinear', align_corners=False), s], 1))
        return F.interpolate(self.head(y), size=x.shape[2:], mode='bilinear', align_corners=False)


# ---- data

class Bank:
    def __init__(self, d: str, val: list[str]):
        v = np.load(os.path.join(d, 'views.npz'))
        self.img, self.prob = v['img'], v['prob']
        with open(os.path.join(d, 'meta.json')) as f:
            mj = json.load(f)
        self.meta = mj['meta']
        is_val = np.array([any(s in m['take'] for s in val) for m in self.meta])
        fz = np.load(os.path.join(d, 'fingers.npz'))
        with open(os.path.join(d, 'fingers.json')) as f:
            fj = json.load(f)
        self.fingers = []
        for j, fi in enumerate(fj):
            x, y, w, h = fi['box']
            # thin strips along a short end are the bezel or the outline's error, not fingers
            if (w < 8 and h > 0.6 * H) or (h < 6 and w > 0.5 * W) or fi['area_mm2'] < 40:
                continue
            self.fingers.append(dict(fi, pix=fz['pix_%d' % j], alpha=fz['alpha_%d' % j], val=bool(is_val[fi['k']])))
        # pseudo-labelled real views: both cameras of the set agree whether there is a hole
        inner = self.prob[:, 6:H - 6, 6:W - 6].reshape(len(self.prob), -1).min(axis=1) / 255.0
        has = inner < 0.6
        by = {}
        for k, m in enumerate(self.meta):
            by.setdefault((m['take'], m['i']), []).append(k)
        agree = np.zeros(len(self.meta), bool)
        for ks in by.values():
            if len(ks) == 2 and has[ks[0]] == has[ks[1]]:
                agree[ks] = True
        bgs = np.array(mj['backgrounds'], int)
        self.split = {}
        for name, want in (('train', False), ('val', True)):
            self.split[name] = dict(
                bg=[int(k) for k in bgs if is_val[k] == want and self._clean(k)],
                real=[int(k) for k in np.nonzero(agree & (is_val == want))[0]],
                fingers=[f for f in self.fingers if f['val'] == want])

    def _clean(self, k) -> bool:
        """A background: also no finger-like patch on a dark screen (the pseudo-label misses
        dark fingers: smooth mid-grey cells over a dark view)."""
        g = self.img[k].astype(np.float32)
        if np.median(g) >= 90:
            return True
        m = cv2.blur(g, (7, 7))
        sd = np.sqrt(np.maximum(cv2.blur(g * g, (7, 7)) - m * m, 0))
        fl = (m > 70) & (m < 200) & (sd < 14)
        return fl[8:-8, 8:-8].mean() < 0.02


def _flip(a, fh, fv):
    if fh:
        a = a[:, ::-1]
    if fv:
        a = a[::-1]
    return np.ascontiguousarray(a)


def paste_fingers(img, lab, bank_fingers, rng, n):
    out = img.astype(np.float32)
    for _ in range(n):
        fi = bank_fingers[rng.integers(len(bank_fingers))]
        x, y, w, h = fi['box']
        pix = np.zeros((H, W), np.float32)
        al = np.zeros((H, W), np.float32)
        pix[y:y + h, x:x + w] = fi['pix']
        al[y:y + h, x:x + w] = fi['alpha'] / 255.0
        fh, fv = rng.random() < 0.5, rng.random() < 0.5
        pix, al = _flip(pix, fh, fv), _flip(al, fh, fv)
        # slide along the edge it comes in from
        ys, xs = np.nonzero(al > 0.5)
        if len(xs) == 0:
            continue
        touches_lr = xs.min() <= 2 or xs.max() >= W - 3
        touches_tb = ys.min() <= 2 or ys.max() >= H - 3
        dx = dy = 0
        if touches_tb and not touches_lr:
            dx = int(rng.integers(-xs.min(), W - xs.max()))
        elif touches_lr and not touches_tb:
            dy = int(rng.integers(-ys.min(), H - ys.max()))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        pix = cv2.warpAffine(pix, M, (W, H), flags=cv2.INTER_NEAREST)
        al = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_NEAREST)
        gain = rng.uniform(0.7, 1.3)
        out = out * (1 - al) + np.clip(pix * gain, 0, 255) * al
        lab = np.maximum(lab, (al > 0.5).astype(np.float32))
    return out, lab


def synth_finger(img, lab, rng):
    out = img.astype(np.float32)
    e = int(rng.integers(4))
    t = rng.uniform(0.1, 0.9)
    p0 = {0: (t * W, -10), 1: (W + 10, t * H), 2: (t * W, H + 10), 3: (-10, t * H)}[e]
    inward = np.array({0: (0, 1), 1: (-1, 0), 2: (0, -1), 3: (1, 0)}[e], np.float32)
    inward = inward + rng.uniform(-0.6, 0.6, 2)
    inward /= np.linalg.norm(inward)
    length = rng.uniform(15, 70)
    p1 = np.array(p0) + inward * (length + 10)
    r = int(rng.uniform(9, 16))                     # 6-10 mm half-width at 0.65 mm a cell
    m = np.zeros((H, W), np.float32)
    cv2.line(m, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1.0, 2 * r, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.8, 2.0))
    d = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 3) / r
    tone = rng.uniform(50, 230)
    edge = rng.uniform(0.35, 0.85)
    fing = tone * (edge + (1 - edge) * np.sqrt(np.clip(d, 0, 1))) + rng.normal(0, rng.uniform(2, 8), (H, W))
    out = out * (1 - m) + np.clip(fing, 0, 255) * m
    return out, np.maximum(lab, (m > 0.5).astype(np.float32))


def hard_negatives(img, rng):
    out = img.astype(np.float32)
    for _ in range(int(rng.integers(1, 5))):
        kind = rng.integers(4)
        cx, cy = rng.uniform(10, W - 10), rng.uniform(8, H - 8)
        if kind == 0:                               # white pill / button
            w, h = rng.uniform(8, 50), rng.uniform(6, 25)
            m = np.zeros((H, W), np.float32)
            r = int(min(w, h) / 2)
            cv2.rectangle(m, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), 1.0, -1)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.5, 1.5))
            out = out * (1 - m) + rng.uniform(170, 255) * m
        elif kind == 1:                             # glare: a soft blob with streaks
            g = np.zeros((H, W), np.float32)
            cv2.circle(g, (int(cx), int(cy)), int(rng.uniform(4, 20)), 1.0, -1)
            g = cv2.GaussianBlur(g, (0, 0), rng.uniform(3, 10))
            for _ in range(int(rng.integers(0, 4))):
                ang = rng.uniform(0, np.pi)
                L = rng.uniform(20, 80)
                cv2.line(g, (int(cx - L * np.cos(ang)), int(cy - L * np.sin(ang))),
                         (int(cx + L * np.cos(ang)), int(cy + L * np.sin(ang))), 0.6, 1, cv2.LINE_AA)
            out = out + g / max(g.max(), 1e-6) * rng.uniform(60, 220)
        elif kind == 2:                             # a dark-grey button on a dark screen
            w, h = rng.uniform(10, 60), rng.uniform(8, 30)
            cv2.rectangle(out, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)),
                          float(rng.uniform(35, 110)), -1)
        else:                                       # text lines
            for k in range(int(rng.integers(2, 8))):
                y = int(cy + 5 * k) % H
                x0 = int(rng.uniform(0, W * 0.6))
                cv2.line(out, (x0, y), (int(x0 + rng.uniform(15, 90)), y), float(rng.uniform(150, 255)), 1)
    return np.clip(out, 0, 255)


def jitter(img, lab, wgt, rng):
    """The tracked rectangle a few cells off: shift, scale, a little rotation."""
    s = rng.uniform(0.96, 1.04)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-1.5, 1.5), s)
    M[:, 2] += rng.uniform(-3, 3, 2)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lab = cv2.warpAffine(lab, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    wgt = cv2.warpAffine(wgt, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    return img, lab, wgt


def photometric(x, rng):
    x = x / 255.0
    x = np.clip(x * rng.uniform(0.75, 1.25) + rng.uniform(-0.08, 0.08), 0, 1) ** rng.uniform(0.75, 1.35)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), rng.uniform(0.3, 1.0))
    return (x + rng.normal(0, rng.uniform(0, 0.04), x.shape)).astype(np.float32)


class SynthBank:
    """tools/synth_grid.py outputs: grid views and their exact finger cells."""

    def __init__(self, dirs: list[str]):
        imgs, fings = [], []
        for d in dirs:
            z = np.load(os.path.join(d, 'synth.npz'))
            imgs.append(z['img'])
            fings.append(z['finger'])
        self.img = np.concatenate(imgs)
        self.finger = np.concatenate(fings)

    def __len__(self):
        return len(self.img)


def synth_sample(sb: SynthBank, rng):
    k = int(rng.integers(len(sb)))
    fh, fv = rng.random() < 0.5, rng.random() < 0.5
    return (_flip(sb.img[k], fh, fv).astype(np.float32), _flip(sb.finger[k], fh, fv).astype(np.float32),
            np.ones((H, W), np.float32))


def make_sample(bank: Bank, split: str, rng, p=(0.4, 0.15, 0.25, 0.2), synth: SynthBank | None = None,
                synth_p: float = 0.0):
    sp = bank.split[split]
    if synth is not None and rng.random() < synth_p:
        img, lab, wgt = synth_sample(synth, rng)
        img, lab, wgt = jitter(img, lab, wgt, rng)
        return photometric(img, rng)[None] - 0.5, lab[None], wgt[None]
    r = rng.random()
    wgt = np.ones((H, W), np.float32)
    lab = np.zeros((H, W), np.float32)
    if r < p[0] + p[1] + p[3] or not sp['real']:
        k = sp['bg'][rng.integers(len(sp['bg']))]
        fh, fv = rng.random() < 0.5, rng.random() < 0.5
        img = _flip(bank.img[k], fh, fv).astype(np.float32)
        if r < p[0]:
            img, lab = paste_fingers(img, lab, sp['fingers'], rng, int(rng.integers(1, 4)))
        elif r < p[0] + p[1]:
            img, lab = synth_finger(img, lab, rng)
        else:
            img = hard_negatives(img, rng)
            if rng.random() < 0.5:
                img, lab = paste_fingers(img, lab, sp['fingers'], rng, 1)
    else:
        k = sp['real'][rng.integers(len(sp['real']))]
        fh, fv = rng.random() < 0.5, rng.random() < 0.5
        img = _flip(bank.img[k], fh, fv).astype(np.float32)
        pr = _flip(bank.prob[k], fh, fv).astype(np.float32) / 255.0
        # the finger: the pseudo-label's cleaned holes (fip.fingers.holes_to_alpha); screen:
        # cells over 0.75; the rest, and the outline's band outside a hole, left out (the
        # outline is a few px off, so the band reads as not screen)
        lab = (holes_to_alpha(pr < 0.4, RECT_M, MaskParams(band=5.0, min_area=40.0, grow=0.0, feather=0.0)) < 0.5)
        wgt = lab | (pr > 0.75)
        band = np.ones((H, W), bool)
        band[EDGE:H - EDGE, EDGE:W - EDGE] = False
        wgt &= ~band | lab
        lab, wgt = lab.astype(np.float32), wgt.astype(np.float32)
    img, lab, wgt = jitter(img, lab, wgt, rng)
    return photometric(img, rng)[None] - 0.5, lab[None], wgt[None]


class Data(torch.utils.data.Dataset):
    def __init__(self, bank, split, n, seed=None, synth=None, synth_p=0.0):
        self.bank, self.split, self.n, self.seed = bank, split, n, seed
        self.synth, self.synth_p = synth, synth_p

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = np.random.default_rng(None if self.seed is None else self.seed + k)
        x, t, w = make_sample(self.bank, self.split, rng, synth=self.synth, synth_p=self.synth_p)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(t), torch.from_numpy(w)


def loss_fn(logits, t, w):
    bce = F.binary_cross_entropy_with_logits(logits, t, weight=w, pos_weight=torch.tensor(2.0, device=t.device),
                                             reduction='sum') / w.sum().clamp(min=1.0)
    p = torch.sigmoid(logits) * w
    tw = t * w
    dice = 1 - (2 * (p * tw).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + tw.sum((1, 2, 3)) + 1)
    return bce + 0.5 * dice.mean()


def evaluate(net, dl, dev):
    net.eval()
    tp = fp = fn = 0.0
    with torch.no_grad():
        for x, t, w in dl:
            p = (torch.sigmoid(net(x.to(dev))) > 0.5).float().cpu() * w
            tb = t * w
            tp += (p * tb).sum().item()
            fp += (p * (w - tb)).sum().item()
            fn += ((w - p) * tb).sum().item()
    net.train()
    return tp / max(tp + fp + fn, 1.0), fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--width', type=int, default=16)
    ap.add_argument('--val', nargs='*', default=['0118-base-flash-landscape', '05-use-thumb'])
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--init', help='start from this state dict (.pt) of the same width')
    ap.add_argument('--synth', nargs='*', default=[], help='tools/synth_grid.py output dirs')
    ap.add_argument('--synth-p', type=float, default=0.35, help='probability of a synthetic sample')
    a = ap.parse_args()
    bank = Bank(a.data, a.val)
    synth = SynthBank(a.synth) if a.synth else None
    if synth is not None:
        print('synthetic views %d (p %.2f)' % (len(synth), a.synth_p))
    for s in ('train', 'val'):
        sp = bank.split[s]
        print('%s: backgrounds %d, real %d, fingers %d' % (s, len(sp['bg']), len(sp['real']), len(sp['fingers'])))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FingerNet(a.width).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True))
        print('init from', a.init, flush=True)
    print('parameters %d' % sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps)
    dl = torch.utils.data.DataLoader(Data(bank, 'train', a.steps * a.batch, synth=synth, synth_p=a.synth_p), a.batch,
                                     num_workers=a.workers,
                                     persistent_workers=True)
    dv = torch.utils.data.DataLoader(Data(bank, 'val', 1024, seed=0), 64, num_workers=4)
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        for x, t, w in dl:
            loss = loss_fn(net(x.to(dev)), t.to(dev), w.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        iou, fp = evaluate(net, dv, dev)
        print('epoch %d  loss %.4f  %.0f s  val IoU %.3f  false cells %d' % (ep, tot / a.steps, time.time() - t0, iou, fp),
              flush=True)
    net.eval().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(net.state_dict(), os.path.splitext(a.out)[0] + '.pt')
    torch.onnx.export(net, torch.zeros(1, 1, H, W), a.out, input_names=['grid'], output_names=['logits'],
                      opset_version=17, dynamo=False)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

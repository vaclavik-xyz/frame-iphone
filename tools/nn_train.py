"""Train the screen-segmentation network (docs/network.md) on a development machine.

Data: OUT dirs from tools/nn_export.py (manifest.jsonl + img/). The network marks, per
pixel, whether it lies on the phone's display (whatever it shows); fip.screen_net turns the
mask into candidates for the tracker. Takes are split by name (--val TAKE...), never by set,
so that neighbouring sets of one take don't end up on both sides.

Augmentation: a random scale (0.22-1, so both the quarter-size whole image and a full-size
window look familiar), a 256 px crop (mostly around the screen), flips and quarter turns,
brightness, gamma, blur and noise; and, on a third of the positives, the screen's inside
darkened and painted over with random blobs, so that it is the outline, not the brightness,
that is learnt.

usage: python tools/nn_train.py DATA... --out models/screen.onnx [--epochs 40] [--val TAKE...]
                                [--init screen.pt] [--dark-synth 0.4] [--weight TAKEPREFIX:W ...]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.dark_synth import augment_dark  # noqa: E402

CROP = 256


# ---- model

def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ScreenNet(nn.Module):
    """A small U-Net: logits at half the input's size (input sides multiples of 32). Five
    levels down to 1/32 and a dilated block there, so that a screen filling a 256 px window
    is still seen whole (version 1 stopped at 1/16 and left holes in large uniform
    screens); the extra levels are cheap at that resolution."""

    def __init__(self, w=(8, 16, 32, 48, 64)):
        super().__init__()
        a, b, c, d, e = w
        self.stem = nn.Sequential(cbr(1, a, 2), cbr(a, a))          # 1/2
        self.e2 = nn.Sequential(cbr(a, b, 2), cbr(b, b))            # 1/4
        self.e3 = nn.Sequential(cbr(b, c, 2), cbr(c, c))            # 1/8
        self.e4 = nn.Sequential(cbr(c, d, 2), cbr(d, d))            # 1/16
        self.e5 = nn.Sequential(cbr(d, e, 2), cbr(e, e),            # 1/32
                                nn.Conv2d(e, e, 3, 1, 2, dilation=2, bias=False), nn.BatchNorm2d(e), nn.ReLU(inplace=True),
                                nn.Conv2d(e, e, 3, 1, 4, dilation=4, bias=False), nn.BatchNorm2d(e), nn.ReLU(inplace=True))
        self.u4 = cbr(e + d, d)
        self.u3 = cbr(d + c, c)
        self.u2 = cbr(c + b, b)
        self.u1 = cbr(b + a, a)
        self.head = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        x1 = self.stem(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        x5 = self.e5(x4)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode='nearest')  # noqa: E731
        y = self.u4(torch.cat([up(x5), x4], 1))
        y = self.u3(torch.cat([up(y), x3], 1))
        y = self.u2(torch.cat([up(y), x2], 1))
        y = self.u1(torch.cat([up(y), x1], 1))
        return self.head(y)


class MobileUNet(nn.Module):
    """Pretrained MobileNetV3-Small encoder with a lightweight U-Net decoder (959 k params).

    Drop-in compatible with ScreenNet: 1-channel grayscale input [-0.5, 0.5], half-resolution
    logits output. Runs in ~7 ms per 256x288 frame on the Frame's CPU via OpenCV DNN.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        feats = mobilenet_v3_small(weights=weights).features
        c0 = feats[0][0]
        new_c0 = nn.Conv2d(1, c0.out_channels, c0.kernel_size, c0.stride, c0.padding, bias=False)
        with torch.no_grad():
            new_c0.weight.copy_(c0.weight.sum(dim=1, keepdim=True))
        feats[0][0] = new_c0
        self.s1 = feats[0:1]   # 1/2, 16 ch
        self.s2 = feats[1:2]   # 1/4, 16 ch
        self.s3 = feats[2:4]   # 1/8, 24 ch
        self.s4 = feats[4:9]   # 1/16, 48 ch
        self.s5 = feats[9:12]  # 1/32, 96 ch
        self.u4 = cbr(96 + 48, 48)
        self.u3 = cbr(48 + 24, 24)
        self.u2 = cbr(24 + 16, 16)
        self.u1 = cbr(16 + 16, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        x1 = self.s1(x)
        x2 = self.s2(x1)
        x3 = self.s3(x2)
        x4 = self.s4(x3)
        x5 = self.s5(x4)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode='nearest')  # noqa: E731
        y = self.u4(torch.cat([up(x5), x4], 1))
        y = self.u3(torch.cat([up(y), x3], 1))
        y = self.u2(torch.cat([up(y), x2], 1))
        y = self.u1(torch.cat([up(y), x1], 1))
        return self.head(y)


# ---- data

def load_manifest(dirs):
    items = []
    for d in dirs:
        if os.path.isfile(d):
            base, path = os.path.dirname(d), d
        else:
            base, path = d, os.path.join(d, 'manifest.jsonl')
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                it = json.loads(line)
                it['path'] = os.path.join(base, it['file'])
                items.append(it)
    return items


def mask_of(shape, corners):
    m = np.zeros(shape, np.uint8)
    if corners is not None:
        cv2.fillPoly(m, [np.round(np.array(corners) * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
    return m


def darken(img, m, rng):
    """The screen's inside dimmed and painted with blobs: content the tracker can't see."""
    inside = m > 127
    out = img.astype(np.float32)
    out[inside] *= rng.uniform(0.02, 0.5)
    paint = np.zeros_like(out)
    ys, xs = np.nonzero(inside)
    if len(xs):
        for _ in range(rng.integers(0, 12)):
            j = rng.integers(len(xs))
            r = max(2, int(rng.uniform(0.02, 0.15) * np.sqrt(len(xs))))
            cv2.circle(paint, (int(xs[j]), int(ys[j])), r, float(rng.uniform(10, 200)), -1)
        paint = cv2.GaussianBlur(paint, (0, 0), rng.uniform(0.5, 3))
        out[inside] = np.maximum(out[inside], paint[inside])
    return out.clip(0, 255).astype(np.uint8)


def occlude_fingers(img, corners, rng):
    """Paint 1-2 finger/thumb-like shapes crossing from outside the screen onto it.

    The target mask stays the full screen quad, so the network learns to complete edges
    and corners partially covered while typing or scrolling.
    """
    q = np.asarray(corners, dtype=np.float32)
    center = q.mean(axis=0)
    short_side = float(min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])))
    if short_side < 8:
        return img
    out = img.astype(np.float32)
    for _ in range(int(rng.integers(1, 3))):
        e = int(rng.integers(4))
        t = float(rng.uniform(0.0, 1.0))
        edge_pt = q[e] * (1.0 - t) + q[(e + 1) % 4] * t
        inward = center - edge_pt
        norm = float(np.linalg.norm(inward))
        if norm < 1e-3:
            continue
        inward /= norm
        # Start outside the screen edge and reach into the display
        p0 = edge_pt - inward * float(rng.uniform(0.3, 1.0)) * short_side
        p1 = edge_pt + inward * float(rng.uniform(0.15, 0.75)) * short_side
        perp = np.array([-inward[1], inward[0]], dtype=np.float32)
        p1 = p1 + perp * float(rng.uniform(-0.35, 0.35)) * short_side
        radius = max(3, int(round(short_side * float(rng.uniform(0.08, 0.22)))))
        mask = np.zeros(img.shape, np.float32)
        cv2.line(mask, (int(round(p0[0])), int(round(p0[1]))),
                 (int(round(p1[0])), int(round(p1[1]))), 1.0, thickness=radius * 2, lineType=cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), float(rng.uniform(0.8, 2.5)))
        tone = float(rng.uniform(70.0, 235.0))
        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), img.shape).astype(np.float32)
        finger = np.clip(tone + noise, 0.0, 255.0)
        out = out * (1.0 - mask) + finger * mask
    return out.clip(0, 255).astype(np.uint8)


def sample(it, rng, train=True, finger_occl: float = 0.35, dark: float = 0.0):
    img = cv2.imread(it['path'], cv2.IMREAD_GRAYSCALE)
    m = mask_of(img.shape, it['corners'])
    synth = train and dark > 0 and rng.random() < dark
    if synth:
        # the dark-mode scene (tools/dark_synth.py): dark UI on the phone, a dark-text
        # laptop screen behind it, two thumbs; on views without a phone, hard negatives
        img = augment_dark(img, it['corners'], rng)
    elif train and it['corners'] is not None and rng.random() < 0.33:
        img = darken(img, m, rng)
    if train and it['corners'] is not None and finger_occl > 0 and rng.random() < finger_occl:
        img = occlude_fingers(img, it['corners'], rng)
    s = rng.uniform(0.22, 1.0) if train else 0.5
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    H, W = img.shape
    if H < CROP or W < CROP:
        py, px = max(0, CROP - H), max(0, CROP - W)
        img = cv2.copyMakeBorder(img, 0, py, 0, px, cv2.BORDER_CONSTANT, value=0)
        m = cv2.copyMakeBorder(m, 0, py, 0, px, cv2.BORDER_CONSTANT, value=0)
        H, W = img.shape
    if it['corners'] is not None and rng.random() < 0.7:
        c = np.array(it['corners']).mean(axis=0) * s + rng.uniform(-0.35, 0.35, 2) * CROP
        x0 = int(np.clip(c[0] - CROP / 2, 0, W - CROP))
        y0 = int(np.clip(c[1] - CROP / 2, 0, H - CROP))
    else:
        x0, y0 = int(rng.integers(0, W - CROP + 1)), int(rng.integers(0, H - CROP + 1))
    img, m = img[y0:y0 + CROP, x0:x0 + CROP], m[y0:y0 + CROP, x0:x0 + CROP]
    if train:
        if rng.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        ang = float(rng.uniform(0.0, 360.0))
        M_rot = cv2.getRotationMatrix2D((CROP * 0.5, CROP * 0.5), ang, 1.0)
        img = cv2.warpAffine(img, M_rot, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.warpAffine(m, M_rot, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        x = img.astype(np.float32) / 255.0
        x = np.clip(x * rng.uniform(0.6, 1.4) + rng.uniform(-0.1, 0.1), 0, 1) ** rng.uniform(0.7, 1.4)
        if rng.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
        x = x + rng.normal(0, rng.uniform(0, 0.04), x.shape).astype(np.float32)
    else:
        x = img.astype(np.float32) / 255.0
    t = cv2.resize(np.ascontiguousarray(m), (CROP // 2, CROP // 2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return np.ascontiguousarray(x, np.float32)[None] - 0.5, t[None]


class Data(torch.utils.data.Dataset):
    def __init__(self, items, train, n=None, finger_occl: float = 0.35, dark: float = 0.0, weights=None):
        self.items, self.train, self.n, self.finger_occl = items, train, n or len(items), finger_occl
        self.dark = dark
        self.p = None if weights is None else np.asarray(weights, np.float64) / np.sum(weights)

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = np.random.default_rng(None if self.train else k)
        if not self.train:
            it = self.items[k % len(self.items)]
        else:
            it = self.items[rng.choice(len(self.items), p=self.p) if self.p is not None else rng.integers(len(self.items))]
        x, t = sample(it, rng, self.train, finger_occl=self.finger_occl, dark=self.dark)
        return torch.from_numpy(x), torch.from_numpy(t)


def loss_fn(logits, t):
    bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=torch.tensor(3.0, device=t.device))
    p = torch.sigmoid(logits)
    inter = (p * t).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)
    return bce + 0.5 * dice.mean()


def evaluate(net, dl, dev):
    net.eval()
    tp = fp = fn = 0.0
    with torch.no_grad():
        for x, t in dl:
            p = (torch.sigmoid(net(x.to(dev))) > 0.5).float().cpu()
            tb = (t > 0.5).float()
            tp += (p * tb).sum().item()
            fp += (p * (1 - tb)).sum().item()
            fn += ((1 - p) * tb).sum().item()
    net.train()
    return tp / max(tp + fp + fn, 1), fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='+')
    ap.add_argument('--out', default='models/screen.onnx')
    ap.add_argument('--arch', choices=('unet', 'mobilenetv3'), default='unet')
    ap.add_argument('--lr', type=float, default=None, help='max OneCycleLR (default 2e-3 unet, 1e-3 mobilenetv3)')
    ap.add_argument('--finger-occl', type=float, default=0.35, help='probability of synthetic finger occlusion (v5 and later: 0.35)')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--steps', type=int, default=300, help='batches per epoch')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--val', nargs='*', default=[], help='takes held out whole')
    ap.add_argument('--val-tail', nargs='*', default=[], metavar='TAKE:SET',
                    help="a take's sets from SET on held out (its start trains)")
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--init', help='start from this state dict (.pt) of the same architecture')
    ap.add_argument('--dark-synth', type=float, default=0.0,
                    help='probability of the synthetic dark-mode scene per view (tools/dark_synth.py)')
    ap.add_argument('--weight', nargs='*', default=[], metavar='PREFIX:W',
                    help='sampling weight for views whose take starts with PREFIX (default 1)')
    a = ap.parse_args()
    items = load_manifest(a.data)
    tails = {t: int(i) for t, i in (v.rsplit(':', 1) for v in a.val_tail)}
    held = lambda it: it['take'] in a.val or it['i'] >= tails.get(it['take'], 1 << 30)  # noqa: E731
    tr = [it for it in items if not held(it)]
    va = [it for it in items if held(it)]
    print('train %d views (%d positive), val %d, arch %s' % (
        len(tr), sum(it['corners'] is not None for it in tr), len(va), a.arch))
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    net = (MobileUNet(pretrained=True) if a.arch == 'mobilenetv3' else ScreenNet()).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True))
        print('init from', a.init, flush=True)
    lr = a.lr if a.lr is not None else (1e-3 if a.arch == 'mobilenetv3' else 2e-3)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.epochs * a.steps)
    wmap = [(p, float(w)) for p, w in (v.rsplit(':', 1) for v in a.weight)]
    weights = [next((w for p, w in wmap if it['take'].startswith(p)), 1.0) for it in tr] if wmap else None
    dl = torch.utils.data.DataLoader(Data(tr, True, a.steps * a.batch, finger_occl=a.finger_occl, dark=a.dark_synth,
                                          weights=weights),
                                     a.batch, num_workers=a.workers, persistent_workers=True)
    dv = torch.utils.data.DataLoader(Data(va, False), 32, num_workers=2) if va else None
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        for x, t in dl:
            loss = loss_fn(net(x.to(dev)), t.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        msg = 'epoch %d  loss %.4f  %.0f s' % (ep, tot / a.steps, time.time() - t0)
        if dv is not None:
            iou, fp = evaluate(net, dv, dev)
            msg += '  val IoU %.3f  false px %d' % (iou, fp)
        print(msg, flush=True)
    net.eval().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(net.state_dict(), os.path.splitext(a.out)[0] + '.pt')
    torch.onnx.export(net, torch.zeros(1, 1, CROP, CROP), a.out, input_names=['image'], output_names=['logits'],
                      dynamic_axes={'image': {2: 'h', 3: 'w'}, 'logits': {2: 'h2', 3: 'w2'}}, opset_version=17,
                      dynamo=False)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

"""Train the direct 4-corner keypoint regressor (CornerNet) on a development machine.

Uses a pretrained MobileNetV3-Small encoder + lightweight FPN decoder to 1/4 resolution
(64x64 from fixed 256x256 square crops) with:
  - 4-channel spatial heatmap + DSNT (2D soft-argmax) for sub-pixel corner coordinates
  - 1-channel presence logit trained against random background & negative crops

Handles the 180-degree symmetry of unoriented labels (long edges 0->1 and 2->3) via a
permutation-invariant corner loss: min(L(pred, gt), L(pred, roll(gt, 2))), plus Gaussian
heatmap supervision on the winning orientation. Includes synthetic finger occlusion over
display edges/corners so the network learns to complete corners under thumbs.

usage:
  python tools/corner_train.py DATA... --out models/corners.onnx [--epochs 40]
                               [--val-tail TAKE:SET ...]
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
from fip.corner_net import CROP_SIZE, decode_4peaks_numpy, extract_square_crop  # noqa: E402
from fip.detect import clockwise  # noqa: E402
from tools.dark_synth import augment_dark  # noqa: E402
from tools.nn_train import darken, load_manifest, mask_of, occlude_fingers  # noqa: E402


def canonical_quad(corners: np.ndarray) -> np.ndarray:
    """Clockwise (4,2) quad with long sides on 0->1 and 2->3."""
    q = clockwise(np.asarray(corners, dtype=np.float32))
    d01 = float(np.linalg.norm(q[1] - q[0]))
    d12 = float(np.linalg.norm(q[2] - q[1]))
    if d12 > d01:
        q = np.roll(q, -1, axis=0)
    return q


def cbr(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CornerNetModel(nn.Module):
    """Pretrained backbone -> 64x64 or 128x128 4-corner heatmaps + presence logit."""

    def __init__(self, pretrained: bool = True, hi_res: bool = False, backbone: str = 'mbv3_small',
                 out_channels: int = 4):
        super().__init__()
        self.hi_res = bool(hi_res)
        self.backbone_name = backbone
        self.out_channels = int(out_channels)
        if backbone == 'mbv3_small':
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            feats = mobilenet_v3_small(weights=weights).features
            c0 = feats[0][0]
            new_c0 = nn.Conv2d(1, c0.out_channels, c0.kernel_size, c0.stride, c0.padding, bias=False)
            with torch.no_grad():
                new_c0.weight.copy_(c0.weight.sum(dim=1, keepdim=True))
            feats[0][0] = new_c0
            self.s1 = feats[0:1]   # 1/2, 16
            self.s2 = feats[1:2]   # 1/4, 16
            self.s3 = feats[2:4]   # 1/8, 24
            self.s4 = feats[4:9]   # 1/16, 48
            self.s5 = feats[9:12]  # 1/32, 96
            chs = (16, 16, 24, 48, 96)
        elif backbone == 'mbv3_large':
            from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
            weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            feats = mobilenet_v3_large(weights=weights).features
            c0 = feats[0][0]
            new_c0 = nn.Conv2d(1, c0.out_channels, c0.kernel_size, c0.stride, c0.padding, bias=False)
            with torch.no_grad():
                new_c0.weight.copy_(c0.weight.sum(dim=1, keepdim=True))
            feats[0][0] = new_c0
            self.s1 = feats[0:2]    # 1/2, 16
            self.s2 = feats[2:4]    # 1/4, 24
            self.s3 = feats[4:7]    # 1/8, 40
            self.s4 = feats[7:13]   # 1/16, 112
            self.s5 = feats[13:16]  # 1/32, 160
            chs = (16, 24, 40, 112, 160)
        elif backbone == 'resnet18':
            from torchvision.models import ResNet18_Weights, resnet18
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            m = resnet18(weights=weights)
            c0 = m.conv1
            new_c0 = nn.Conv2d(1, c0.out_channels, c0.kernel_size, c0.stride, c0.padding, bias=False)
            with torch.no_grad():
                new_c0.weight.copy_(c0.weight.sum(dim=1, keepdim=True))
            self.s1 = nn.Sequential(new_c0, m.bn1, m.relu)  # 1/2, 64
            self.s2 = nn.Sequential(m.maxpool, m.layer1)    # 1/4, 64
            self.s3 = m.layer2                              # 1/8, 128
            self.s4 = m.layer3                              # 1/16, 256
            self.s5 = m.layer4                              # 1/32, 512
            chs = (64, 64, 128, 256, 512)
        else:
            raise ValueError(f'unknown backbone: {backbone}')

        c1, c2, c3, c4, c5 = chs
        self.u4 = cbr(c5 + c4, 64)
        self.u3 = cbr(64 + c3, 48)
        self.u2 = cbr(48 + c2, 32)
        if self.hi_res:
            self.u1 = cbr(32 + c1, 24)
            self.hm_head = nn.Conv2d(24, self.out_channels, 1)
        else:
            self.u1 = None
            self.hm_head = nn.Conv2d(32, self.out_channels, 1)
        self.pres_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c5, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = self.s1(x)
        x2 = self.s2(x1)
        x3 = self.s3(x2)
        x4 = self.s4(x3)
        x5 = self.s5(x4)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode='nearest')  # noqa: E731
        y = self.u4(torch.cat([up(x5), x4], 1))
        y = self.u3(torch.cat([up(y), x3], 1))
        y = self.u2(torch.cat([up(y), x2], 1))
        if self.u1 is not None:
            y = self.u1(torch.cat([up(y), x1], 1))
        hm = self.hm_head(y)          # (B, 4, 64, 64) or (B, 4, 128, 128)
        pres = self.pres_head(x5)     # (B, 1)
        return hm, pres


def dsnt_torch(hm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 2D soft-argmax: (B, 4, H, W) -> (coords (B, 4, 2) in [0,1], probs (B, 4, H, W))."""
    b, k, h, w = hm.shape
    probs = F.softmax(hm.reshape(b, k, -1), dim=-1).reshape(b, k, h, w)
    xs = (torch.arange(w, device=hm.device, dtype=hm.dtype) + 0.5) / w
    ys = (torch.arange(h, device=hm.device, dtype=hm.dtype) + 0.5) / h
    cx = (probs.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
    cy = (probs.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)
    return torch.stack([cx, cy], dim=-1), probs


def gaussian_heatmaps(coords: torch.Tensor, h: int, w: int, sigma_px: float = 2.0) -> torch.Tensor:
    """Normalized 2D Gaussian target heatmaps (B, 4, H, W) for coords in [0, 1]."""
    ys = (torch.arange(h, device=coords.device, dtype=coords.dtype) + 0.5).view(1, 1, h, 1)
    xs = (torch.arange(w, device=coords.device, dtype=coords.dtype) + 0.5).view(1, 1, 1, w)
    gx = coords[..., 0:1].unsqueeze(-1) * w
    gy = coords[..., 1:2].unsqueeze(-1) * h
    g = torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma_px * sigma_px))
    return g / g.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)


def corner_loss(hm: torch.Tensor, pres: torch.Tensor, gt_corners: torch.Tensor,
                gt_pres: torch.Tensor) -> tuple[torch.Tensor, float]:
    """180-degree symmetric Smooth-L1 corner loss + heatmap KL + presence BCE."""
    bce = F.binary_cross_entropy_with_logits(pres.squeeze(-1), gt_pres)
    pos = gt_pres > 0.5
    if not pos.any():
        return bce, 0.0
    hm_p = hm[pos]
    gt_p = gt_corners[pos]
    gt_p_rot = torch.roll(gt_p, shifts=2, dims=1)
    pred_c, probs = dsnt_torch(hm_p)
    l0 = F.smooth_l1_loss(pred_c, gt_p, beta=0.02, reduction='none').mean(dim=(1, 2))
    l1 = F.smooth_l1_loss(pred_c, gt_p_rot, beta=0.02, reduction='none').mean(dim=(1, 2))
    choose_rot = l1 < l0
    best_gt = torch.where(choose_rot.view(-1, 1, 1), gt_p_rot, gt_p)
    coord_l = torch.minimum(l0, l1).mean()
    # Heatmap JS/KL regularization keeps peaks sharp (scale sigma with heatmap resolution)
    sigma = 2.0 * (hm_p.shape[2] / 64.0)
    tgt_hm = gaussian_heatmaps(best_gt, hm_p.shape[2], hm_p.shape[3], sigma_px=sigma)
    kl = F.kl_div(probs.clamp_min(1e-8).log(), tgt_hm, reduction='batchmean') / 4.0
    px_err = float(torch.linalg.norm((pred_c - best_gt) * CROP_SIZE, dim=-1).mean().item())
    return bce + 25.0 * coord_l + 0.15 * kl, px_err


def peak_heatmap_loss(hm: torch.Tensor, pres: torch.Tensor, gt_corners: torch.Tensor,
                      gt_pres: torch.Tensor, sigma_px: float = 1.6) -> tuple[torch.Tensor, float]:
    """Rotation-invariant 1-channel 4-peak focal heatmap loss + presence BCE (zero 180-deg branch cut)."""
    bce = F.binary_cross_entropy_with_logits(pres.squeeze(-1), gt_pres)
    b, _, h, w = hm.shape
    ys = (torch.arange(h, device=hm.device, dtype=hm.dtype) + 0.5) / h
    xs = (torch.arange(w, device=hm.device, dtype=hm.dtype) + 0.5) / w
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    sx, sy = sigma_px / w, sigma_px / h
    # Build 1-channel max-of-4-Gaussians target for positive samples, all zeros for negative samples
    cx = gt_corners[:, :, 0:1, None]   # (B, 4, 1, 1)
    cy = gt_corners[:, :, 1:2, None]
    g4 = torch.exp(-0.5 * (((gx[None, None] - cx) / sx) ** 2 + ((gy[None, None] - cy) / sy) ** 2))
    target = g4.amax(dim=1, keepdim=True) * gt_pres[:, None, None, None]  # (B, 1, H, W)
    # CenterNet-style penalty-reduced focal loss on logits
    p = torch.sigmoid(hm).clamp(1e-5, 1.0 - 1e-5)
    pos_mask = (target >= 0.99).float()
    neg_weight = (1.0 - target).pow(4.0)
    # Smoothly supervise peak centers AND the full Gaussian skirt (BCE weighted towards peaks)
    pos_loss = -torch.log(p) * (1.0 - p).pow(2.0) * target
    neg_loss = -torch.log(1.0 - p) * p.pow(2.0) * neg_weight * (1.0 - pos_mask)
    hm_loss = (pos_loss + neg_loss).sum(dim=(1, 2, 3)).mean() / 4.0
    # Add direct L2 on probabilities so the 5x5 peak shape stays crisp for sub-pixel centroids
    mse_loss = F.mse_loss(p, target) * 20.0
    return bce + hm_loss + mse_loss, float(hm_loss.item())


def apply_motion_blur(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a short directional 1D motion blur kernel (3-9 px) simulating fast hand motion."""
    k = int(rng.choice([3, 5, 7, 9]))
    angle = float(rng.uniform(0.0, 180.0))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
        return cv2.filter2D(x, -1, kernel)
    return x


def synth_screen_ui(img: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Warp a synthetic realistic iPhone UI (dark keyboard, dark app, icon grid, or glare) onto quad q."""
    # Canonical quad q has long sides 0->1 and 2->3 -> map to (W=256, H=120) landscape canvas
    W, H = 256, 120
    ui = np.zeros((H, W), dtype=np.uint8)
    mode = int(rng.integers(4))
    if mode == 0:
        # Dark-mode chat/notes with iOS keyboard on one end (long axis = X)
        bg = int(rng.integers(12, 42))
        ui[:] = bg
        kb_w = int(W * rng.uniform(0.35, 0.45))
        kb_on_right = bool(rng.integers(2))
        kx0 = W - kb_w if kb_on_right else 0
        ui[:, kx0:kx0 + kb_w] = int(rng.integers(30, 58))
        # Keycaps (4 columns along long axis x 8-10 rows along short axis)
        cols, rows = 4, int(rng.integers(8, 11))
        for c in range(cols):
            for r in range(rows):
                x0 = kx0 + 4 + c * (kb_w - 8) // cols
                x1 = kx0 + 2 + (c + 1) * (kb_w - 8) // cols
                y0 = 4 + r * (H - 8) // rows
                y1 = 2 + (r + 1) * (H - 8) // rows
                if x1 > x0 + 2 and y1 > y0 + 2:
                    ui[y0:y1, x0:x1] = int(rng.integers(75, 135))
        # Message bubbles / text bars on the other side
        tx0, tx1 = (8, W - kb_w - 8) if kb_on_right else (kb_w + 8, W - 8)
        for _ in range(int(rng.integers(3, 7))):
            bx0 = int(rng.integers(tx0, max(tx0 + 4, tx1 - 24)))
            bx1 = min(tx1, bx0 + int(rng.integers(18, 55)))
            by0 = int(rng.integers(6, H - 20))
            by1 = min(H - 6, by0 + int(rng.integers(10, 26)))
            ui[by0:by1, bx0:bx1] = int(rng.integers(55, 175))
    elif mode == 1:
        # Dark-mode app (list rows / cards + bright text lines)
        ui[:] = int(rng.integers(8, 34))
        for x in range(12, W - 18, int(rng.integers(22, 36))):
            cw = int(rng.integers(14, 24))
            ui[8:H - 8, x:min(W - 6, x + cw)] = int(rng.integers(35, 78))
            ui[14:H - 24, x + 3:min(W - 6, x + 7)] = int(rng.integers(130, 220))
    elif mode == 2:
        # Home screen icon grid on medium-dark wallpaper
        ui[:] = int(rng.integers(25, 95))
        for c in range(6):
            for r in range(4):
                x0 = 14 + c * 38
                y0 = 10 + r * 26
                if rng.random() < 0.85:
                    ui[y0:y0 + 18, x0:x0 + 22] = int(rng.integers(70, 235))
    else:
        # Mixed light/dark split with dark media/video block
        ui[:] = int(rng.integers(150, 235))
        bx0 = int(rng.integers(10, W // 2))
        bx1 = int(rng.integers(bx0 + 40, W - 8))
        ui[6:H - 6, bx0:bx1] = int(rng.integers(10, 48))

    # Optional subtle glare gradient across the glass
    if rng.random() < 0.5:
        gx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        gy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        glare = np.clip((np.cos(ang) * gx + np.sin(ang) * gy), 0.0, 1.0) * float(rng.uniform(15.0, 55.0))
        ui = np.clip(ui.astype(np.float32) + glare, 0, 255).astype(np.uint8)

    src = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    dst = np.asarray(q, dtype=np.float32)
    Hmat = cv2.getPerspectiveTransform(src, dst)
    h, w = img.shape[:2]
    warped = cv2.warpPerspective(ui, Hmat, (w, h), flags=cv2.INTER_LINEAR)
    mask = mask_of(img.shape, q)
    # Slightly erode mask by 1 px so the real bezel/edge transition stays natural
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    alpha = float(rng.uniform(0.70, 0.95))
    out = img.copy()
    sel = mask > 0
    out[sel] = np.clip((1.0 - alpha) * img[sel].astype(np.float32) + alpha * warped[sel].astype(np.float32), 0, 255).astype(np.uint8)
    return out


def warp_crop(img: np.ndarray, M_aff: np.ndarray, scale: float) -> np.ndarray:
    """Warp img into the CROP_SIZE crop. cv2.warpAffine has no INTER_AREA (it silently uses
    bilinear), so a downscaling warp is low-passed first: inference crops come from
    cv2.resize(INTER_AREA) (fip.corner_net.extract_square_crop) and must look alike.
    sigma 0.3/scale approximates the 1/scale-wide area box (std 1/scale/sqrt(12))."""
    if scale < 1.0:
        img = cv2.GaussianBlur(img, (0, 0), 0.3 / scale)
    return cv2.warpAffine(img, M_aff, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sample_corner(it: dict, rng: np.random.Generator, train: bool = True,
                  neg_prob: float = 0.30, jpeg_bytes: bytes | None = None,
                  dark: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (x (1,256,256), corners_norm (4,2), present 0.0/1.0). dark: probability of
    the synthetic dark-mode scene (tools/dark_synth.py) on the whole view first."""
    if jpeg_bytes is not None:
        img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(it['path'], cv2.IMREAD_GRAYSCALE)
    h, w = img.shape[:2]
    is_pos = it['corners'] is not None
    dark_done = False
    if train and dark > 0 and rng.random() < dark:
        img = augment_dark(img, it['corners'], rng)
        dark_done = True

    # Either a true negative item, or a random background crop far from the phone on positive images
    make_neg = (not is_pos) or (train and rng.random() < neg_prob)
    if make_neg:
        side = int(rng.uniform(120, min(h, w) * 0.65)) if train else 256
        if is_pos:
            q = np.asarray(it['corners'], dtype=np.float32)
            qx0, qy0 = q.min(axis=0)
            qx1, qy1 = q.max(axis=0)
            span_q = max(float(qx1 - qx0), float(qy1 - qy0), 32.0)
            # 25% of positive-image negatives: half-cut-off partial phone crop (only 1-2 corners inside)
            # so CornerNet rejects phones clipped by the crop edge instead of hallucinating corners.
            picked_partial = False
            if train and rng.random() < 0.25:
                side = max(64, int(round(span_q * float(rng.uniform(1.1, 1.8)))))
                edge_dir = int(rng.integers(4))
                qcx, qcy = 0.5 * (qx0 + qx1), 0.5 * (qy0 + qy1)
                shift = side * float(rng.uniform(0.38, 0.52))
                if edge_dir == 0:
                    sx0, sy0 = int(round(qcx + shift - side * 0.5)), int(round(qcy - side * 0.5))
                elif edge_dir == 1:
                    sx0, sy0 = int(round(qcx - shift - side * 0.5)), int(round(qcy - side * 0.5))
                elif edge_dir == 2:
                    sx0, sy0 = int(round(qcx - side * 0.5)), int(round(qcy + shift - side * 0.5))
                else:
                    sx0, sy0 = int(round(qcx - side * 0.5)), int(round(qcy - shift - side * 0.5))
                inside_cnt = int(((q[:, 0] >= sx0) & (q[:, 0] <= sx0 + side) & (q[:, 1] >= sy0) & (q[:, 1] <= sy0 + side)).sum())
                if 1 <= inside_cnt <= 2:
                    picked_partial = True
            if not picked_partial:
                # Hard-negative mining: sample up to 6 non-overlapping background boxes and pick
                # the highest-contrast one (naturally hits monitors, TVs, lamps, frames) half the time.
                cands_bg = []
                for _ in range(8):
                    cx = float(rng.uniform(0, w))
                    cy = float(rng.uniform(0, h))
                    tx0, ty0 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
                    if tx0 + side < qx0 or tx0 > qx1 or ty0 + side < qy0 or ty0 > qy1:
                        cands_bg.append((tx0, ty0))
                        if len(cands_bg) >= 4:
                            break
                if cands_bg:
                    if train and rng.random() < 0.5 and len(cands_bg) > 1:
                        best_bg = max(
                            cands_bg,
                            key=lambda b: float(img[max(0, b[1]):min(h, b[1] + side), max(0, b[0]):min(w, b[0] + side)].std()
                                                if img[max(0, b[1]):min(h, b[1] + side), max(0, b[0]):min(w, b[0] + side)].size else 0.0),
                        )
                        sx0, sy0 = best_bg
                    else:
                        sx0, sy0 = cands_bg[0]
                else:
                    sx0, sy0 = int(rng.integers(0, max(1, w - side))), int(rng.integers(0, max(1, h - side)))
                    # If still overlapping heavily, fall back to positive
                    if not (sx0 + side < qx0 or sx0 > qx1 or sy0 + side < qy0 or sy0 > qy1):
                        make_neg = False
        else:
            # True negative take (room, TV, dual monitors, face-down phone): prefer high-contrast crops
            if train and rng.random() < 0.6:
                cands_bg = [(int(rng.integers(0, max(1, w - side))), int(rng.integers(0, max(1, h - side)))) for _ in range(4)]
                sx0, sy0 = max(
                    cands_bg,
                    key=lambda b: float(img[b[1]:b[1] + side, b[0]:b[0] + side].std()
                                        if img[b[1]:b[1] + side, b[0]:b[0] + side].size else 0.0),
                )
            else:
                sx0 = int(rng.integers(0, max(1, w - side)))
                sy0 = int(rng.integers(0, max(1, h - side)))

    if make_neg:
        crop = extract_square_crop(img, sx0, sy0, side, CROP_SIZE)
        if train:
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
            crop = np.rot90(crop, int(rng.integers(4)))
            x = crop.astype(np.float32) / 255.0
            x = np.clip(x * rng.uniform(0.6, 1.4) + rng.uniform(-0.1, 0.1), 0, 1) ** rng.uniform(0.7, 1.4)
            x = x + rng.normal(0, rng.uniform(0, 0.04), x.shape).astype(np.float32)
        else:
            x = crop.astype(np.float32) / 255.0
        return np.ascontiguousarray(x, np.float32)[None] - 0.5, np.zeros((4, 2), np.float32), 0.0

    # Positive crop centered around the phone with full 360-deg rotation, wide margin, and bounded jitter
    q = canonical_quad(it['corners'])
    if train and not dark_done:
        u = rng.random()
        if u < 0.35:
            img = synth_screen_ui(img, q, rng)
        elif u < 0.60:
            m = mask_of(img.shape, q)
            img = darken(img, m, rng)
    if train and rng.random() < 0.45:
        img = occlude_fingers(img, q, rng)

    q_centre = q.mean(axis=0)
    # Use the phone's actual long-side length so scale is rotation-invariant and matches inference margin=1.65
    long_side = max(float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[2] - q[3])), 32.0)
    radius = float(np.linalg.norm(q - q_centre[None, :], axis=1).max())
    margin = float(rng.uniform(1.25, 2.25)) if train else 1.65
    side = max(64.0, long_side * margin)
    # Bound centre jitter so all 4 corners remain inside [0.04, 0.96] for any rotation angle
    max_jit = max(0.0, 0.46 * side - radius)
    cx = float(q_centre[0]) + (float(rng.uniform(-max_jit, max_jit)) if train else 0.0)
    cy = float(q_centre[1]) + (float(rng.uniform(-max_jit, max_jit)) if train else 0.0)

    if train:
        # Exact single-step affine warp: zero rounding/scale mismatch between pixels and corner labels
        angle_deg = float(rng.uniform(0.0, 360.0))
        scale = float(CROP_SIZE) / side
        M_aff = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
        M_aff[0, 2] += CROP_SIZE * 0.5 - cx
        M_aff[1, 2] += CROP_SIZE * 0.5 - cy
        crop = warp_crop(img, M_aff, scale)
        q_px = q @ M_aff[:, :2].T + M_aff[:, 2]
        qn = (q_px / float(CROP_SIZE)).astype(np.float32)
        qn = canonical_quad(qn)
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
            qn[:, 0] = 1.0 - qn[:, 0]
            qn = canonical_quad(qn)
        x = crop.astype(np.float32) / 255.0
        x = np.clip(x * rng.uniform(0.6, 1.4) + rng.uniform(-0.1, 0.1), 0, 1) ** rng.uniform(0.7, 1.4)
        if rng.random() < 0.25:
            x = apply_motion_blur(x, rng)
        elif rng.random() < 0.25:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
        x = x + rng.normal(0, rng.uniform(0, 0.04), x.shape).astype(np.float32)
    else:
        s_int = max(64, int(round(side)))
        sx0 = int(round(cx - s_int * 0.5))
        sy0 = int(round(cy - s_int * 0.5))
        crop = extract_square_crop(img, sx0, sy0, s_int, CROP_SIZE)
        qn = (q - np.array([sx0, sy0], dtype=np.float32)) / float(s_int)
        x = crop.astype(np.float32) / 255.0

    qn = np.clip(qn, 0.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(x, np.float32)[None] - 0.5, qn, 1.0


class CornerDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], train: bool, n: int | None = None, cache_ram: bool = False,
                 dark: float = 0.0, weights=None):
        self.items = items
        self.train = train
        self.n = n or len(items)
        self.dark = dark
        self.p = None if weights is None else np.asarray(weights, np.float64) / np.sum(weights)
        self.cache: list[bytes] | None = None
        if cache_ram:
            self.cache = [open(it['path'], 'rb').read() for it in items]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, k: int):
        rng = np.random.default_rng(None if self.train else k)
        if not self.train:
            idx = k % len(self.items)
        else:
            idx = int(rng.choice(len(self.items), p=self.p)) if self.p is not None else int(rng.integers(len(self.items)))
        it = self.items[idx]
        jb = self.cache[idx] if self.cache is not None else None
        x, qn, pres = sample_corner(it, rng, self.train, jpeg_bytes=jb, dark=self.dark)
        return torch.from_numpy(x), torch.from_numpy(qn), torch.tensor(pres, dtype=torch.float32)


def evaluate(net: nn.Module, dl, dev, peaks: bool = False) -> tuple[float, float]:
    net.eval()
    errs = []
    correct = 0
    total = 0
    with torch.no_grad():
        for x, qn, pres in dl:
            hm, pr = net(x.to(dev))
            pred_pos = (torch.sigmoid(pr.squeeze(-1)) > 0.5).cpu()
            gt_pos = pres > 0.5
            correct += int((pred_pos == gt_pos).sum().item())
            total += len(pres)
            if gt_pos.any():
                if peaks:
                    hm_pos = hm[gt_pos.to(dev)].cpu().numpy()
                    gt_np = qn[gt_pos].numpy()
                    for h_i, g_i in zip(hm_pos, gt_np):
                        pc = decode_4peaks_numpy(h_i[0])
                        if pc is None:
                            errs.append(float(CROP_SIZE))
                            continue
                        g_cw = clockwise(g_i)
                        e = min(float(np.linalg.norm((pc - np.roll(g_cw, s, axis=0)) * CROP_SIZE, axis=1).mean())
                                for s in range(4))
                        errs.append(e)
                else:
                    pc, _ = dsnt_torch(hm[gt_pos.to(dev)])
                    pc = pc.cpu()
                    g0 = qn[gt_pos]
                    g1 = torch.roll(g0, 2, dims=1)
                    e0 = torch.linalg.norm((pc - g0) * CROP_SIZE, dim=-1).mean(dim=-1)
                    e1 = torch.linalg.norm((pc - g1) * CROP_SIZE, dim=-1).mean(dim=-1)
                    errs.extend(torch.minimum(e0, e1).tolist())
    net.train()
    med_px = float(np.median(errs)) if errs else 0.0
    acc = correct / max(total, 1)
    return med_px, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='+')
    ap.add_argument('--out', default='models/corners.onnx')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--backbone', choices=('mbv3_small', 'mbv3_large', 'resnet18'), default='mbv3_small')
    ap.add_argument('--hi-res', action='store_true', help='output 128x128 heatmaps instead of 64x64')
    ap.add_argument('--peaks', action='store_true', help='1-channel 4-peak rotation-invariant heatmap mode')
    ap.add_argument('--cache-ram', action='store_true', help='preload JPEG bytes into RAM for fast GPU training')
    ap.add_argument('--teacher', default=None, help='optional teacher .pt checkpoint for heatmap distillation')
    ap.add_argument('--teacher-backbone', choices=('mbv3_small', 'mbv3_large', 'resnet18'), default='mbv3_large')
    ap.add_argument('--val', nargs='*', default=[])
    ap.add_argument('--val-tail', nargs='*', default=[], metavar='TAKE:SET')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--init', help='start from this state dict (.pt) of the same backbone and head')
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
    print('corner_train: train %d views (%d pos), val %d, backbone %s, hi_res %s' % (
        len(tr), sum(it['corners'] is not None for it in tr), len(va), a.backbone, a.hi_res), flush=True)

    out_ch = 1 if a.peaks else 4
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    net = CornerNetModel(pretrained=True, hi_res=a.hi_res, backbone=a.backbone, out_channels=out_ch).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True))
        print('init from', a.init, flush=True)
    teacher = None
    if a.teacher:
        teacher = CornerNetModel(pretrained=False, hi_res=a.hi_res, backbone=a.teacher_backbone, out_channels=out_ch).to(dev)
        teacher.load_state_dict(torch.load(a.teacher, map_location=dev, weights_only=True))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print('loaded teacher:', a.teacher, flush=True)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps)
    dl = torch.utils.data.DataLoader(
        CornerDataset(tr, True, a.steps * a.batch, cache_ram=a.cache_ram, dark=a.dark_synth,
                      weights=[next((float(w) for p, w in (v.rsplit(':', 1) for v in a.weight)
                                     if it['take'].startswith(p)), 1.0) for it in tr] if a.weight else None),
        a.batch, num_workers=a.workers, persistent_workers=True, pin_memory=(dev.type == 'cuda'),
    )
    dv = torch.utils.data.DataLoader(CornerDataset(va, False, cache_ram=a.cache_ram), 32, num_workers=2) if va else None

    use_bf16 = dev.type == 'cuda' and torch.cuda.is_bf16_supported()
    best_val = float('inf')
    best_state = None
    for ep in range(a.epochs):
        t0, tot_l, tot_px, n_b = time.time(), 0.0, 0.0, 0
        for x, qn, pres in dl:
            x_d, qn_d, pr_d = x.to(dev, non_blocking=True), qn.to(dev, non_blocking=True), pres.to(dev, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                hm, pr = net(x_d)
            if a.peaks:
                loss, px = peak_heatmap_loss(hm.float(), pr.float(), qn_d, pr_d)
            else:
                loss, px = corner_loss(hm.float(), pr.float(), qn_d, pr_d)
            if teacher is not None:
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    t_hm, t_pr = teacher(x_d)
                if a.peaks:
                    loss = loss + 10.0 * F.mse_loss(torch.sigmoid(hm.float()), torch.sigmoid(t_hm.float()))
                else:
                    pos = pr_d > 0.5
                    if pos.any():
                        s_lp = F.log_softmax(hm[pos].float().flatten(2), dim=-1)
                        t_p = F.softmax(t_hm[pos].float().flatten(2), dim=-1)
                        loss = loss + 0.15 * F.kl_div(s_lp, t_p, reduction='batchmean') / 4.0
                t_prob = torch.sigmoid(t_pr.float().squeeze(-1))
                loss = loss + 0.2 * F.binary_cross_entropy_with_logits(pr.float().squeeze(-1), t_prob)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot_l += float(loss.item())
            tot_px += px
            n_b += 1
        msg = 'epoch %d  loss %.4f  tr_err %.2f px  %.0f s' % (ep, tot_l / n_b, tot_px / n_b, time.time() - t0)
        if dv is not None:
            med_px, acc = evaluate(net, dv, dev, peaks=a.peaks)
            msg += '  val_med %.2f px  pres_acc %.3f' % (med_px, acc)
            if acc >= 0.98 and med_px < best_val:
                best_val = med_px
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                msg += ' *'
        print(msg, flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)
        print('restored best val_med %.2f px' % best_val, flush=True)
    net.eval().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(net.state_dict(), os.path.splitext(a.out)[0] + '.pt')
    torch.onnx.export(
        net,
        torch.zeros(1, 1, CROP_SIZE, CROP_SIZE),
        a.out,
        input_names=['image'],
        output_names=['heatmaps', 'presence'],
        opset_version=17,
        dynamo=False,
    )
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()

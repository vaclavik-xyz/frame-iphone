"""Synthetic dark-mode augmentation for the screen networks (docs/network.md, "Dark-mode
phone in front of a laptop").

The failure it targets: an iPhone in dark mode (white text on black) held in front of a
laptop and monitors that also show dark-mode text. In the side cameras the phone's black
display runs into the laptop's black screen, and the networks trained on bright or
flash-labelled phones take part of the laptop for the phone. On a labelled view these
helpers

- paint the phone's display with dark-mode content (``phone_dark_ui``): a near-black
  background, lines of white text, list cells, a keyboard, a video block;
- paste a dark-text "laptop / monitor" screen behind the phone (``distractor_screen``):
  larger than the phone, landscape, a thin black bezel, placed next to the phone or
  overlapping it (the phone stays in front: its pixels are kept);
- add thumbs from both long sides (``two_thumbs``), as when typing with two hands.

The label (the phone's display outline) never changes; on a view without a phone the
pasted screens are hard negatives.
"""
from __future__ import annotations

import cv2
import numpy as np

_CHARS = np.array(list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789      .,:;-'))
_FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX)


def _quad_mask(shape, q) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(q, np.float64) * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
    return m


def text_canvas(h: int, w: int, rng: np.random.Generator, line_px: float | None = None,
                keyboard: bool | None = None) -> np.ndarray:
    """A dark-mode screen (h, w) uint8: near-black background, white text lines, some
    lighter cells, maybe a keyboard at the bottom and a picture/video block."""
    bg = int(rng.integers(0, 30))
    c = np.full((h, w), bg, np.uint8)
    line_px = float(line_px if line_px is not None else rng.uniform(0.025, 0.05) * h)
    line_px = max(4.0, line_px)
    kb_h = 0
    if keyboard if keyboard is not None else rng.random() < 0.35:
        kb_h = int(h * rng.uniform(0.3, 0.42))
        kb_bg = int(rng.integers(20, 50))
        c[h - kb_h:] = kb_bg
        rows = 4
        for r in range(rows):
            n = 10 if r < 3 else 5
            y0 = h - kb_h + 4 + r * (kb_h - 8) // rows
            y1 = h - kb_h + 4 + (r + 1) * (kb_h - 8) // rows - 3
            for k in range(n):
                x0 = 2 + k * (w - 4) // n
                x1 = 2 + (k + 1) * (w - 4) // n - 2
                if x1 > x0 + 1 and y1 > y0 + 1:
                    c[y0:y1, x0:x1] = int(rng.integers(55, 95))
                    if rng.random() < 0.7 and x1 - x0 > 3:
                        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                        cv2.circle(c, (cx, cy), max(1, (y1 - y0) // 5), int(rng.integers(170, 255)), -1)
    top = int(rng.uniform(0.0, 0.08) * h)
    y = top + line_px
    font = _FONTS[int(rng.integers(len(_FONTS)))]
    fscale = cv2.getFontScaleFromHeight(font, max(3, int(line_px * 0.62)))
    thick = 1 if line_px < 14 else int(rng.integers(1, 3))
    while y < h - kb_h - 2:
        r = rng.random()
        if r < 0.12:                                     # a list cell / chat bubble
            ch = int(line_px * rng.uniform(1.4, 3.0))
            x0 = int(rng.uniform(0.02, 0.4) * w)
            x1 = int(min(w - 2, x0 + rng.uniform(0.3, 0.6) * w))
            cv2.rectangle(c, (x0, int(y - line_px)), (x1, int(y - line_px + ch)), int(rng.integers(28, 70)), -1)
            y += ch + line_px * 0.4
            continue
        if r < 0.18 and y + 4 * line_px < h - kb_h:       # a picture / video frame
            ph = int(line_px * rng.uniform(3, 8))
            blk = rng.normal(rng.uniform(40, 160), rng.uniform(20, 60), (max(2, ph // 6), max(2, w // 6)))
            blk = cv2.GaussianBlur(blk, (0, 0), 1.0)
            blk = cv2.resize(blk.clip(0, 255).astype(np.uint8), (w - 8, ph), interpolation=cv2.INTER_CUBIC)
            y0 = int(y - line_px)
            y1 = min(h - kb_h, y0 + ph)
            c[y0:y1, 4:w - 4] = blk[:y1 - y0]
            y += ph + line_px * 0.3
            continue
        n = int(rng.integers(3, 40))
        s = ''.join(rng.choice(_CHARS, n))
        x = int(rng.uniform(0.02, 0.12) * w)
        cv2.putText(c, s, (x, int(y)), font, fscale, int(rng.integers(150, 256)), thick, cv2.LINE_AA)
        y += line_px * rng.uniform(1.0, 1.8)
    return c


def _blend_inside(img: np.ndarray, warped: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    a = (mask.astype(np.float32) / 255.0) * alpha
    return (img.astype(np.float32) * (1 - a) + warped.astype(np.float32) * a).clip(0, 255).astype(np.uint8)


def phone_dark_ui(img: np.ndarray, quad, rng: np.random.Generator) -> np.ndarray:
    """The phone's display (quad, clockwise, any start) painted with dark-mode content,
    upright along its long side (either end on top)."""
    q = np.asarray(quad, np.float32)
    d01 = float(np.linalg.norm(q[1] - q[0]))
    d12 = float(np.linalg.norm(q[2] - q[1]))
    if d01 < 6 or d12 < 6:
        return img
    if d01 > d12:                                       # make 0->1 a short side (portrait canvas)
        q = np.roll(q, -1, axis=0)
    if rng.random() < 0.5:
        q = np.roll(q, 2, axis=0)
    H, W = 240, 112
    canvas = text_canvas(H, W, rng)
    src = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, q)
    warped = cv2.warpPerspective(canvas, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_AREA)
    mask = cv2.erode(_quad_mask(img.shape, q), np.ones((3, 3), np.uint8))
    return _blend_inside(img, warped, mask, float(rng.uniform(0.85, 1.0)))


def _screen_quad(centre, w, h, ang_deg, rng):
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32)
    pts += rng.uniform(-0.06, 0.06, pts.shape).astype(np.float32) * np.array([w, h], np.float32)  # perspective
    a = np.radians(ang_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    return pts @ R.T + np.asarray(centre, np.float32)


def distractor_screen(img: np.ndarray, phone_quad, rng: np.random.Generator,
                      keep_mask: np.ndarray | None = None) -> np.ndarray:
    """Paste a dark-text laptop/monitor screen behind the phone. phone_quad None (a view
    without a phone): anywhere, about the size a laptop has in these cameras. keep_mask:
    pixels not to paint over (the phone, in front); default the phone's quad dilated 2 px."""
    h, w = img.shape[:2]
    if phone_quad is not None:
        q = np.asarray(phone_quad, np.float32)
        centre = q.mean(axis=0)
        long_side = float(max(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)))
        sw = long_side * float(rng.uniform(1.6, 5.0))
        # next to the phone or overlapping it: the screen's centre 0.2-1.0 of its half-width away
        direc = rng.normal(size=2)
        direc /= max(np.linalg.norm(direc), 1e-6)
        off = direc * float(rng.uniform(0.2, 1.0)) * (0.5 * sw + 0.5 * long_side)
        sc = centre + off
        if keep_mask is None:
            keep_mask = cv2.dilate(_quad_mask(img.shape, q), np.ones((5, 5), np.uint8))
    else:
        sw = float(rng.uniform(0.25, 0.9)) * w
        sc = np.array([rng.uniform(0, w), rng.uniform(0, h)], np.float32)
    sh = sw * float(rng.uniform(0.55, 0.68))
    quad = _screen_quad(sc, sw, sh, float(rng.uniform(-25, 25)), rng)
    # canvas resolution ~ the pasted size (text at a few px per line, as the laptop's text looks)
    cw = int(np.clip(sw, 32, 900))
    ch = int(np.clip(sh, 20, 600))
    line_px = max(4.0, float(rng.uniform(0.012, 0.03)) * ch)
    canvas = text_canvas(ch, cw, rng, line_px=line_px, keyboard=False)
    bez = max(1, int(round(min(cw, ch) * rng.uniform(0.01, 0.04))))
    canvas = cv2.copyMakeBorder(canvas, bez, bez, bez, bez, cv2.BORDER_CONSTANT, value=int(rng.integers(0, 35)))
    H, W = canvas.shape
    src = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(canvas, M, (w, h), flags=cv2.INTER_AREA)
    mask = _quad_mask(img.shape, quad)
    if keep_mask is not None:
        mask = np.where(keep_mask > 0, 0, mask).astype(np.uint8)
    return _blend_inside(img, warped, mask, float(rng.uniform(0.75, 1.0)))


def two_thumbs(img: np.ndarray, quad, rng: np.random.Generator, occ_out: np.ndarray | None = None) -> np.ndarray:
    """Two thumbs reaching onto the display from its two long sides (typing with both
    hands), and the hands' heels below them. occ_out (float32, the image's size): the
    thumbs' coverage is max-ed into it (tools/nn_train.py --modal)."""
    q = np.asarray(quad, np.float32)
    d01 = float(np.linalg.norm(q[1] - q[0]))
    d12 = float(np.linalg.norm(q[2] - q[1]))
    if d12 > d01:
        q = np.roll(q, -1, axis=0)                      # 0->1 and 2->3 are the long sides
    short = float(min(d01, d12))
    if short < 8:
        return img
    centre = q.mean(axis=0)
    out = img.astype(np.float32)
    tone = float(rng.uniform(60, 230))
    along = float(rng.uniform(0.15, 0.85))              # where along the long side (the keyboard end)
    for e in (0, 2):
        a, b = q[e], q[(e + 1) % 4]
        t = along if e == 0 else 1.0 - along
        t = float(np.clip(t + rng.uniform(-0.12, 0.12), 0.05, 0.95))
        edge_pt = a * (1 - t) + b * t
        inward = centre - edge_pt
        inward /= max(float(np.linalg.norm(inward)), 1e-6)
        p0 = edge_pt - inward * float(rng.uniform(0.6, 1.4)) * short
        p1 = edge_pt + inward * float(rng.uniform(0.15, 0.55)) * short
        r = max(2, int(round(short * float(rng.uniform(0.09, 0.18)))))
        m = np.zeros(img.shape[:2], np.float32)
        cv2.line(m, tuple(int(v) for v in np.round(p0)), tuple(int(v) for v in np.round(p1)), 1.0, r * 2, cv2.LINE_AA)
        heel = p0 - inward * float(rng.uniform(0.0, 0.3)) * short
        cv2.circle(m, tuple(int(v) for v in np.round(heel)), int(r * rng.uniform(1.8, 3.0)), 1.0, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), float(rng.uniform(0.8, 2.0)))
        skin = np.clip(tone + rng.normal(0, 5, img.shape[:2]), 0, 255).astype(np.float32)
        out = out * (1 - m) + skin * m
        if occ_out is not None:
            np.maximum(occ_out, m, out=occ_out)
    return out.clip(0, 255).astype(np.uint8)


def augment_dark(img: np.ndarray, corners, rng: np.random.Generator, p_ui: float = 0.4,
                 p_distract: float = 0.4, p_thumbs: float = 0.25, occ_out: np.ndarray | None = None) -> np.ndarray:
    """The dark-mode scene on one view: corners None for a view without a phone (only
    distractor screens, hard negatives). occ_out: see two_thumbs."""
    if corners is None:
        if rng.random() < p_distract:
            for _ in range(int(rng.integers(1, 3))):
                img = distractor_screen(img, None, rng)
        return img
    q = np.asarray(corners, np.float32)
    keep = cv2.dilate(_quad_mask(img.shape, q), np.ones((5, 5), np.uint8))
    if rng.random() < p_distract:
        img = distractor_screen(img, q, rng, keep_mask=keep)
    if rng.random() < p_ui:
        img = phone_dark_ui(img, q, rng)
    if rng.random() < p_thumbs:
        img = two_thumbs(img, q, rng, occ_out=occ_out)
    return img

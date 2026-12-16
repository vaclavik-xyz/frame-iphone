"""What the synthetic phone's display shows: a grey canvas in display coordinates.

Canvas (H, W) float32 in [0, 1] (1 = the brightest the display shows), portrait: row 0
at the +x (island) end, column 0 at the +y side (the viewer's left, fip.synth.phone),
H / W = the display's aspect. Kinds:

- ``white``: a plain white page (the flash page's white phase; saturates the cameras);
- ``light``: a light app (white background, dark text, cells, maybe a keyboard);
- ``dark``: dark mode (black background, white text: docs/network.md's failure case);
- ``home``: icons on a wallpaper;
- ``video``: a blurred picture filling the screen;
- ``black``: an OLED showing black (lit, but looks off);
- ``off``: the display switched off (the renderer draws black glass);
- ``keypad``: bright round buttons with dark gaps between them (a phone keypad, a
  calculator), and ``pill``: a dark page with one or two big white pills. Both made the
  finger net read dark content as finger (docs/fingers.md, "What max_hole drops").

A landscape app is the portrait canvas's content drawn turned by 90 degrees.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import phone as ph

H, W = 448, 206          # canvas size (aspect of DISPLAY_SIZE)
KINDS = ('white', 'light', 'dark', 'home', 'video', 'black', 'off', 'keypad', 'pill')
KIND_P = (0.12, 0.15, 0.24, 0.10, 0.11, 0.06, 0.08, 0.08, 0.06)
_CH = np.array(list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789     .,:-'))


def _text(c: np.ndarray, rng, fg: float, y0: int, y1: int, line: float):
    h, w = c.shape
    y = y0 + line
    while y < y1 - 2:
        r = rng.random()
        if r < 0.15:                                    # a cell / bubble
            ch = int(line * rng.uniform(1.3, 2.8))
            x0 = int(rng.uniform(0.03, 0.4) * w)
            x1 = int(min(w - 3, x0 + rng.uniform(0.3, 0.6) * w))
            cv2.rectangle(c, (x0, int(y - line)), (x1, int(y - line + ch)),
                          float(np.clip(fg * 0.35 + (1 - fg) * 0.75 + rng.normal(0, 0.06), 0, 1)), -1)
            y += ch + line * 0.4
            continue
        n = int(rng.integers(3, 30))
        s = ''.join(rng.choice(_CH, n))
        font = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX)[int(rng.integers(3))]
        sc = cv2.getFontScaleFromHeight(font, max(3, int(line * 0.6)))
        c8 = (c * 255).astype(np.uint8)                 # putText draws on 8-bit images only
        cv2.putText(c8, s, (int(rng.uniform(0.03, 0.12) * w), int(y)), font, sc, int(fg * 255), 1, cv2.LINE_AA)
        c[:] = c8.astype(np.float32) / 255.0
        y += line * rng.uniform(1.1, 1.8)


def _keyboard(c: np.ndarray, rng, light: bool):
    h, w = c.shape
    kb = int(h * rng.uniform(0.3, 0.4))
    c[h - kb:] = rng.uniform(0.75, 0.85) if light else rng.uniform(0.08, 0.18)
    for r in range(4):
        n = 10 if r < 3 else 5
        y0 = h - kb + 4 + r * (kb - 8) // 4
        y1 = h - kb + 4 + (r + 1) * (kb - 8) // 4 - 3
        for k in range(n):
            x0 = 2 + k * (w - 4) // n
            x1 = 2 + (k + 1) * (w - 4) // n - 2
            c[y0:y1, x0:x1] = rng.uniform(0.95, 1.0) if light else rng.uniform(0.25, 0.4)
    return kb


def canvas(kind: str, rng: np.random.Generator) -> np.ndarray:
    c = np.zeros((H, W), np.float32)
    if kind == 'white':
        c[:] = rng.uniform(0.85, 1.0)
        if rng.random() < 0.5:                          # a browser's toolbar / a status bar
            c[H - int(rng.uniform(0.06, 0.1) * H):] = rng.uniform(0.3, 0.8)
            c[:int(rng.uniform(0.03, 0.06) * H)] *= rng.uniform(0.5, 1.0)
    elif kind in ('light', 'dark'):
        light = kind == 'light'
        c[:] = rng.uniform(0.9, 1.0) if light else rng.uniform(0.0, 0.06)
        kb = _keyboard(c, rng, light) if rng.random() < 0.35 else 0
        top = int(rng.uniform(0.04, 0.1) * H)
        if rng.random() < 0.2:                           # a picture block
            ph_ = int(rng.uniform(0.15, 0.35) * H)
            blk = cv2.GaussianBlur(rng.uniform(0, 1, (ph_ // 8 + 2, W // 8 + 2)).astype(np.float32), (0, 0), 1.0)
            c[top:top + ph_] = cv2.resize(blk, (W, ph_), interpolation=cv2.INTER_CUBIC)
            top += ph_
        _text(c, rng, 0.05 if light else rng.uniform(0.7, 1.0), top, H - kb, rng.uniform(0.025, 0.05) * H)
    elif kind == 'home':
        wall = cv2.GaussianBlur(rng.uniform(0, 1, (12, 6)).astype(np.float32), (0, 0), 1.2)
        c[:] = cv2.resize(wall * rng.uniform(0.3, 0.9), (W, H), interpolation=cv2.INTER_CUBIC)
        for r in range(6):
            for k in range(4):
                if rng.random() < 0.85:
                    x0, y0 = 14 + k * 48, 40 + r * 62
                    cv2.rectangle(c, (x0, y0), (x0 + 34, y0 + 34), float(rng.uniform(0.2, 1.0)), -1, cv2.LINE_AA)
        dock = int(0.12 * H)
        c[H - dock:] = c[H - dock:] * 0.6 + 0.2
    elif kind == 'video':
        g = cv2.GaussianBlur(rng.uniform(0, 1, (H // 16, W // 16)).astype(np.float32), (0, 0), 1.0)
        c[:] = np.clip(cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC) * rng.uniform(0.6, 1.4), 0, 1)
        if rng.random() < 0.5:                           # letterboxed
            b = int(rng.uniform(0.2, 0.35) * H)
            c[:b] = 0
            c[H - b:] = 0
    elif kind == 'keypad':
        c[:] = rng.uniform(0.0, 0.35) if rng.random() < 0.7 else rng.uniform(0.85, 1.0)
        dark_bg = c[0, 0] < 0.5
        cols, rows = 3 + int(rng.random() < 0.3), int(rng.integers(4, 6))
        top = int(rng.uniform(0.3, 0.45) * H)
        cw = (W - 16) / cols
        rh = (H - top - 30) / rows
        rad = int(min(cw, rh) * rng.uniform(0.36, 0.46))
        tone = rng.uniform(0.75, 1.0) if dark_bg else rng.uniform(0.05, 0.3)
        for r_ in range(rows):
            for k in range(cols):
                cx, cy = int(8 + (k + 0.5) * cw), int(top + (r_ + 0.5) * rh)
                cv2.circle(c, (cx, cy), rad, float(np.clip(tone + rng.normal(0, 0.05), 0, 1)), -1, cv2.LINE_AA)
        if rng.random() < 0.6:
            _text(c, rng, 1.0 if dark_bg else 0.05, int(0.08 * H), top - 10, rng.uniform(0.04, 0.07) * H)
    elif kind == 'pill':
        # the "dark" page around a white pill shows mid-grey in the side cameras next to the
        # saturated pill (real twohands-light sets 26-47); a first version drew it black
        c[:] = rng.uniform(0.0, 0.1) if rng.random() < 0.4 else rng.uniform(0.15, 0.45)
        for _ in range(int(rng.integers(1, 3))):
            w_ = int(rng.uniform(0.45, 0.9) * W)
            h_ = int(rng.uniform(0.06, 0.14) * H)
            x0 = int(rng.uniform(0.02, 0.98) * (W - w_))
            y0 = int(rng.uniform(0.15, 0.9) * (H - h_))
            m = np.zeros((H, W), np.float32)
            cv2.rectangle(m, (x0 + h_ // 2, y0), (x0 + w_ - h_ // 2, y0 + h_), 1.0, -1)
            cv2.circle(m, (x0 + h_ // 2, y0 + h_ // 2), h_ // 2, 1.0, -1, cv2.LINE_AA)
            cv2.circle(m, (x0 + w_ - h_ // 2, y0 + h_ // 2), h_ // 2, 1.0, -1, cv2.LINE_AA)
            c[:] = c * (1 - m) + rng.uniform(0.8, 1.0) * m
        if rng.random() < 0.5:
            _text(c, rng, rng.uniform(0.7, 1.0), int(0.05 * H), int(0.4 * H), rng.uniform(0.03, 0.05) * H)
    elif kind in ('black', 'off'):
        pass
    else:
        raise ValueError(kind)
    if kind in ('light', 'dark', 'home') and rng.random() < 0.25:
        c = cv2.resize(np.rot90(cv2.resize(c, (H, W))).copy(), (W, H))   # a landscape app
    # status bar / home indicator are part of the content; the island is drawn by the renderer
    return np.clip(c, 0, 1).astype(np.float32)


def sample_kind(rng: np.random.Generator) -> str:
    return str(rng.choice(KINDS, p=KIND_P))


def uv_of(xy: np.ndarray) -> np.ndarray:
    """Display-plane points (..., 2) in the phone frame -> canvas (col, row), float."""
    L, S = ph.DISPLAY_SIZE
    col = (S / 2 - xy[..., 1]) / S * W - 0.5
    row = (L / 2 - xy[..., 0]) / L * H - 0.5
    return np.stack([col, row], -1)

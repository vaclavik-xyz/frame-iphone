import types

import cv2
import numpy as np

from fip.tracker import PhoneTracker, screen_levels

QUAD = np.array([[100, 100], [180, 100], [180, 270], [100, 270]], np.float32)


def _img(inside):
    img = np.full((400, 400), 90, np.uint8)
    m = np.zeros_like(img)
    cv2.fillPoly(m, [QUAD.astype(np.int32)], 1)
    img[m > 0] = inside[m > 0]
    return img


def _tracker():
    tr = PhoneTracker.__new__(PhoneTracker)
    tr.acquire_content = (70.0, 40.0)
    return tr


def _fs(img):
    frame = types.SimpleNamespace(image=img)
    return types.SimpleNamespace(frames={'slam_left': frame, 'slam_right': frame})


def test_dark_slab_is_rejected_and_dark_mode_text_or_lit_screen_accepted():
    dark = np.full((400, 400), 12, np.uint8)
    text = dark.copy()
    for y in range(110, 265, 9):                      # white text lines on black
        text[y:y + 3, 108:170] = 230
    lit = np.full((400, 400), 240, np.uint8)
    cand = types.SimpleNamespace(corners=QUAD)
    chosen = {'slam_left': cand, 'slam_right': cand}
    tr = _tracker()
    assert not tr._content(_fs(_img(dark)), chosen)
    assert tr._content(_fs(_img(text)), chosen)
    assert tr._content(_fs(_img(lit)), chosen)
    med, p90 = screen_levels(_img(text), QUAD)
    assert med < 70 and p90 - med >= 40
    tr.acquire_content = None
    assert tr._content(_fs(_img(dark)), chosen)

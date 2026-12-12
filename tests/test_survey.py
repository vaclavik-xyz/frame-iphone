import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from screen_survey import patches  # noqa: E402


def test_finds_a_lit_tilted_rectangle():
    img = np.full((240, 320), 30, np.uint8)
    box = cv2.boxPoints(((160, 120), (120, 56), 20)).astype(np.int32)
    cv2.fillConvexPoly(img, box, 220)
    cv2.circle(img, (40, 40), 3, 255, -1)          # a small light: too small to count
    mask = np.full_like(img, 255)
    ps, lv = patches(img, mask)
    assert len(ps) == 1
    p = ps[0]
    assert p['corners'] == 4 and p['solidity'] > 0.95
    assert abs(p['aspect'] - 120 / 56) < 0.1
    assert abs(p['mean_in'] - 220) < 2 and p['mean_ring'] < 120

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from fip.flow import FLOW_LEVEL, FlowBridge
from fip.screen_net import NET_LEVEL


def _make_textured_phone_scene(h: int = 480, w: int = 640, shift=(0.0, 0.0), angle_deg: float = 0.0,
                               finger_rect=None, scroll_y: int = 0):
    """Render a synthetic phone with outer body bezel + scrolling home-screen icons."""
    base = np.full((h, w), 35, dtype=np.uint8)
    corners = np.array([[220, 120], [340, 120], [340, 360], [220, 360]], dtype=np.float32)
    # Outer phone titanium body/bezel + side buttons (high-contrast bezel texture)
    body = np.array([[210, 110], [350, 110], [350, 370], [210, 370]], dtype=np.int32)
    cv2.fillPoly(base, [body], 95)
    cv2.rectangle(base, (206, 155), (210, 185), 160, -1)  # volume up
    cv2.rectangle(base, (206, 195), (210, 225), 160, -1)  # volume down
    cv2.rectangle(base, (350, 175), (354, 215), 160, -1)  # power button
    # Draw display outline + grid of icons inside (scrolled by scroll_y)
    cv2.fillPoly(base, [corners.astype(np.int32)], 180)
    for r in range(-2, 7):
        for c in range(3):
            x0 = 232 + c * 36
            y0 = 140 + r * 40 + scroll_y
            y1 = y0 + 24
            if y1 > 124 and y0 < 356:
                cv2.rectangle(base, (x0, max(124, y0)), (x0 + 24, min(356, y1)), int(60 + ((r * 3 + c) % 4) * 35), -1)
    # Apply rigid warp around image center
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    M[0, 2] += shift[0]
    M[1, 2] += shift[1]
    img = cv2.warpAffine(base, M, (w, h), borderValue=35)
    pts = np.hstack([corners, np.ones((4, 1), dtype=np.float32)])
    warped_corners = (pts @ M.T).astype(np.float64)
    if finger_rect is not None:
        x0, y0, x1, y1 = finger_rect
        cv2.rectangle(img, (x0, y0), (x1, y1), 210, -1)
    return img, warped_corners


def test_flow_bridge_tracks_shift_and_rotation_subpixel():
    img0, c0 = _make_textured_phone_scene()
    img1, c1 = _make_textured_phone_scene(shift=(12.0, -8.0), angle_deg=4.5)
    mask = np.full(img0.shape, 255, dtype=np.uint8)

    fb = FlowBridge()
    fb.update(1_000_000_000, {'slam_left': img0}, {'slam_left': c0})
    t0 = time.perf_counter()
    cands = fb.predict(1_050_000_000, {'slam_left': img1}, {'slam_left': mask})
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert 'slam_left' in cands and len(cands['slam_left']) == 1
    pred = cands['slam_left'][0].corners
    # Match corners ignoring cyclic rotation
    best_err = min(
        np.linalg.norm(np.roll(pred, s, axis=0) - c1, axis=1).max()
        for s in range(4)
    )
    assert best_err < 1.0, f'corner error too large: {best_err:.2f} px'
    assert dt_ms < 50.0


def test_flow_bridge_rejects_moving_finger_occlusion_via_ransac():
    img0, c0 = _make_textured_phone_scene()
    # Phone shifts right by 8 px while a bright finger covers the bottom-right corner
    img1, c1 = _make_textured_phone_scene(shift=(8.0, 4.0), angle_deg=-2.0, finger_rect=(290, 270, 390, 390))
    mask = np.full(img0.shape, 255, dtype=np.uint8)

    fb = FlowBridge()
    fb.update(1_000_000_000, {'slam_left': img0}, {'slam_left': c0})
    cands = fb.predict(1_040_000_000, {'slam_left': img1}, {'slam_left': mask})
    assert 'slam_left' in cands and len(cands['slam_left']) == 1
    pred = cands['slam_left'][0].corners
    best_err = min(
        np.linalg.norm(np.roll(pred, s, axis=0) - c1, axis=1).max()
        for s in range(4)
    )
    assert best_err < 1.5, f'corner error under finger too large: {best_err:.2f} px'


def test_flow_bridge_respects_max_streak_and_gap():
    img0, c0 = _make_textured_phone_scene()
    img1, _ = _make_textured_phone_scene(shift=(2.0, 0.0))
    mask = np.full(img0.shape, 255, dtype=np.uint8)

    fb = FlowBridge(max_streak=2, max_gap_ns=100_000_000)
    fb.update(1_000_000_000, {'slam_left': img0}, {'slam_left': c0})
    # Too large gap -> empty
    assert fb.predict(1_200_000_000, {'slam_left': img1}, {'slam_left': mask}) == {}
    # Exceeding streak -> empty
    fb.update(1_050_000_000, {'slam_left': img1}, {'slam_left': c0}, is_flow=True)
    fb.update(1_090_000_000, {'slam_left': img1}, {'slam_left': c0}, is_flow=True)
    assert fb.streak == 2
    assert fb.predict(1_120_000_000, {'slam_left': img1}, {'slam_left': mask}) == {}


def test_flow_bridge_ignores_scrolling_screen_content_and_uses_flow_level():
    img0, c0 = _make_textured_phone_scene(scroll_y=0)
    mask = np.full(img0.shape, 255, dtype=np.uint8)
    fb = FlowBridge(max_streak=8)
    fb.update(1_000_000_000, {'slam_left': img0}, {'slam_left': c0})
    cur_c = c0
    for step in range(1, 9):
        img_k, _ = _make_textured_phone_scene(scroll_y=step * 6)   # 6 px/frame scrolling UI while phone is still
        cands = fb.predict(1_000_000_000 + step * 33_000_000, {'slam_left': img_k}, {'slam_left': mask})
        assert 'slam_left' in cands and len(cands['slam_left']) == 1
        cand = cands['slam_left'][0]
        assert cand.level == FLOW_LEVEL and cand.level != NET_LEVEL
        cur_c = cand.corners
        fb.update(1_000_000_000 + step * 33_000_000, {'slam_left': img_k}, {'slam_left': cur_c}, is_flow=True)
    # After 8 frames of 6 px/frame scrolling (48 px total UI motion), phone center must not drift
    drift = float(np.linalg.norm(cur_c.mean(axis=0) - c0.mean(axis=0)))
    assert drift < 2.0, f'FlowBridge drifted with scrolling content: {drift:.2f} px'

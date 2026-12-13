"""Tests for the headset panel renderer and placement math (fip/collect/panel.py)."""
from __future__ import annotations

import math
import sys

import numpy as np

from fip.collect import panel


def _sample_state(**overrides) -> dict:
    base = {
        "session": "20261213-1200-base",
        "scenario": "base",
        "step_index": 0,
        "steps_total": 6,
        "step": {
            "id": "flash-hand",
            "instruction": "Drž telefon v ruce a pomalu s ním pohybuj před sebou v různých úhlech.",
            "phone": "flash",
            "seconds": 60,
            "record": True,
            "labels": "flash",
            "role": "train",
        },
        "phase": "ready",
        "countdown": None,
        "seconds_left": None,
        "review": None,
        "server_time": 1734170000.123,
    }
    base.update(overrides)
    return base


def _non_bg_mask(img: np.ndarray) -> np.ndarray:
    """Pixels that differ noticeably from the corner background pixel."""
    bg = img[0, 0, :3].astype(np.int16)
    diff = np.abs(img[:, :, :3].astype(np.int16) - bg).max(axis=2)
    return diff > 15


def test_render_has_czech_text_area():
    img = panel.render_panel(_sample_state())
    assert img.shape == (512, 1024, 4)
    assert img.dtype == np.uint8

    # Background is dark and translucent
    bg = img[0, 0]
    assert int(bg[0]) < 40 and int(bg[1]) < 40 and int(bg[2]) < 50
    assert 120 <= int(bg[3]) < 255

    # Text pixels present in header, instruction band, and bottom band
    mask = _non_bg_mask(img)
    assert mask[:100, :].sum() > 200
    assert mask[100:380, :].sum() > 500
    assert mask[380:, :].sum() > 200


def test_render_recording_shows_red():
    state = _sample_state(phase="recording", seconds_left=42.0)
    img = panel.render_panel(state)
    assert img.shape == (512, 1024, 4)
    bottom = img[370:, :, :]
    red_pixels = (bottom[:, :, 0] > 180) & (bottom[:, :, 1] < 100) & (bottom[:, :, 2] < 100)
    assert int(red_pixels.sum()) > 150


def test_render_long_instruction_wraps():
    long_text = (
        "Drž telefon před sebou přibližně ve vzdálenosti paže, pomalu ho nakláněj do stran, "
        "nahoru i dolů, přesuň palec přes displej jako při psaní zprávy a vyzkoušej i režim na šířku; "
        "pokračuj plynulým pohybem po celou dobu záznamu bez prudkých trhnutí a sleduj odpočet na panelu "
        "v brýlích přímo před očima až do konce."
    )
    assert len(long_text) >= 300
    state = _sample_state()
    state["step"] = dict(state["step"], instruction=long_text)
    img = panel.render_panel(state)
    assert img.shape == (512, 1024, 4)

    mask = _non_bg_mask(img)
    right_margin_x = int(img.shape[1] * 0.98)
    assert int(mask[:, right_margin_x:].sum()) == 0
    # Ensure the wrapped text actually rendered across multiple lines
    assert int(mask[100:380, :right_margin_x].sum()) > 1500


def test_render_review_ok_and_fail():
    ok_state = _sample_state(
        phase="review",
        review={"ok": True, "sets": 1184, "message": "ok", "take": "/tmp/t1"},
    )
    img_ok = panel.render_panel(ok_state)
    bottom_ok = img_ok[370:, :, :]
    green_px = (bottom_ok[:, :, 1] > 150) & (bottom_ok[:, :, 0] < 130)
    assert int(green_px.sum()) > 150

    fail_state = _sample_state(
        phase="review",
        review={"ok": False, "sets": None, "message": "Chyba záznamu: no end after 3 s", "take": None},
    )
    img_fail = panel.render_panel(fail_state)
    bottom_fail = img_fail[370:, :, :]
    red_px = (bottom_fail[:, :, 0] > 180) & (bottom_fail[:, :, 1] < 110)
    assert int(red_px.sum()) > 150


def test_render_countdown_and_done():
    cd_img = panel.render_panel(_sample_state(phase="countdown", countdown=2.4))
    assert cd_img.shape == (512, 1024, 4)
    assert _non_bg_mask(cd_img)[370:, :].sum() > 150

    done_img = panel.render_panel(_sample_state(phase="done", step=None))
    assert done_img.shape == (512, 1024, 4)
    assert _non_bg_mask(done_img)[100:400, :].sum() > 300


def test_panel_transform_and_yaw_smoothing():
    # Head at (0, 1.6, 0) looking straight along -Z (yaw = 0)
    head = np.eye(4)
    head[:3, 3] = [0.0, 1.6, 0.0]
    M = panel.panel_transform(head, yaw=0.0, dist_m=0.6, drop_m=0.15)
    assert np.allclose(M[:3, 3], [0.0, 1.45, -0.6], atol=1e-6)
    # Proper right-handed rotation, facing back toward the viewer (+Z)
    assert np.isclose(np.linalg.det(M[:3, :3]), 1.0, atol=1e-6)
    assert M[2, 2] > 0.9
    assert np.isclose(M[1, 0], 0.0, atol=1e-6)  # zero roll: +X axis is horizontal

    # Yaw smoothing wraps shortest way across +/- pi
    y = panel.smooth_yaw(math.radians(175), math.radians(-175), dt=0.5, tau=1.0)
    # Moving +10 deg across +180 -> should wrap to ~179 deg (or -181 wrapped)
    diff = (y - math.radians(175) + math.pi) % (2 * math.pi) - math.pi
    assert diff > 0 and diff < math.radians(10)


def test_openvr_not_imported_at_module_level():
    assert "openvr" not in sys.modules

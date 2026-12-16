"""fip.live's picture path with --finger-cutout (Live._show), without SteamVR."""
import argparse

import numpy as np

from fip.bezel import PhoneBezel
from fip.fingers import GRID, Cut
from fip.live import Live, now_ns

W, H = GRID
RECT = (0.146, 0.070)


class _Tex:
    def __init__(self):
        self.shown = []

    def show(self, img):
        self.shown.append(img)


class _Cutout:
    def __init__(self, cut):
        self.cut = cut
        self.version = 1

    def latest(self):
        return self.cut


def _live(cut, bezel=True):
    app = object.__new__(Live)
    app.a = argparse.Namespace(finger_stale=0.3, nudge=0.0)
    app.tex = _Tex()
    app.bezel = PhoneBezel() if bezel else None
    app.width_m = None
    app.offset_x = 0.0
    app.cutout = _Cutout(cut)
    return app


def _hole_at_top():
    a = np.ones((H, W), np.float32)
    a[40:56, W - 30:W - 10] = 0.0                                    # near the +x end: the picture's top
    return a


def test_show_cuts_the_picture_inside_the_bezel():
    pic = np.full((1040, 480, 4), 200, np.uint8)
    cut = Cut(now_ns(), _hole_at_top(), RECT, 1.0, world=np.eye(4))
    app = _live(cut)
    assert app._show(pic, False, np.eye(4))
    out = app.tex.shown[-1]
    py, px = app.bezel.inner_origin(1040, 480)
    inner = out[py:py + 1040, px:px + 480, 3]
    assert inner[:150].min() == 0                                    # the hole, near the top
    assert inner[400:700, 100:380].min() == 255                      # the rest drawn
    ring = out[py // 2, out.shape[1] // 2, 3]                        # bezel above the picture keeps its alpha
    base, _ = app.bezel.apply(pic)
    assert ring == base[py // 2, out.shape[1] // 2, 3]


def test_show_without_a_fresh_cut_is_the_plain_picture():
    pic = np.full((1040, 480, 4), 200, np.uint8)
    old = Cut(now_ns() - int(1e9), _hole_at_top(), RECT, 1.0)
    app = _live(old)
    assert not app._show(pic, False, np.eye(4))                       # stale: not drawn
    base, _ = app.bezel.apply(pic)
    assert np.array_equal(app.tex.shown[-1], base)
    app = _live(Cut(now_ns(), np.ones((H, W), np.float32), RECT, 1.0))
    assert not app._show(pic, False, np.eye(4))                       # no hole: not drawn
    app = _live(Cut(now_ns(), _hole_at_top(), RECT, 1.0), bezel=False)
    assert app._show(pic, False, np.eye(4))
    assert app.tex.shown[-1][:150, :, 3].min() == 0 and app.width_m is None

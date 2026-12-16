"""The ray-traced picture agrees with the projected labels (needs torch; skipped without)."""
import cv2
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from fip.synth import content as ct  # noqa: E402
from fip.synth import hand as hd  # noqa: E402
from fip.synth import labels as lb  # noqa: E402
from fip.synth import phone as ph  # noqa: E402
from fip.synth.render import Renderer  # noqa: E402
from fip.synth.scene import Look, Scene  # noqa: E402
from test_synth import cams, phone_in_front  # noqa: E402


def plain_scene(T, kind='white'):
    look = Look(blur=0.0, noise=0.0, motion_px=0.0, gain=1.0, gamma=1.0, bloom=0.0, glare=0.0)
    return Scene(T, hd.Capsules.empty(), kind, ct.canvas(kind, np.random.default_rng(0)), look, 'alone', False)


def display_polygon(cam, T, n=2000):
    """The rounded display's outline projected (pixel polygon). Densely sampled along the
    whole outline: the fisheye bends its straight sides by a few pixels."""
    L, S = ph.DISPLAY_SIZE
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = np.stack([np.cos(a), np.sin(a)], 1)
    # the rounded rectangle's boundary along each direction from the centre (bisection)
    lo, hi = np.zeros(n), np.full(n, L)
    for _ in range(40):
        mid = (lo + hi) / 2
        inside = ph.on_display(d * mid[:, None])
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    pts = np.concatenate([d * lo[:, None], np.zeros((n, 1))], 1)
    uv, _ = cam.project(lb.to_head(T, pts))
    return uv


def test_rendered_display_matches_the_projected_outline():
    c = cams()
    rend = Renderer(c, 'cpu', ss=2, chunk=1 << 16)
    T = phone_in_front(z=-0.3)
    s = plain_scene(T)
    for name, cam in c.items():
        bg = np.zeros((cam.height, cam.width), np.uint8)
        img, mask = rend.render(s, name, bg, np.random.default_rng(0))
        disp = np.isin(mask, (1, 2))
        poly = np.zeros_like(mask)
        cv2.fillPoly(poly, [np.round(display_polygon(cam, T) * 16).astype(np.int32)], 1, shift=4)
        inter = (disp & (poly > 0)).sum()
        iou = inter / float((disp | (poly > 0)).sum())
        assert iou > 0.97, iou
        # the lit display saturates, the island is dark
        assert img[mask == 1].mean() > 240
        isl = lb.view_labels(cam, T)['island']
        assert mask[int(round(isl[1])), int(round(isl[0]))] == 2


def test_back_shows_glass_and_plateau():
    c = cams()
    rend = Renderer(c, 'cpu', ss=1, chunk=1 << 16)
    T = phone_in_front(z=-0.3, back=True)
    s = plain_scene(T)
    _, mask = rend.render(s, 'slam_left', np.zeros((1024, 1056), np.uint8), np.random.default_rng(0))
    counts = np.bincount(mask.ravel(), minlength=9)
    assert counts[1] == 0 and counts[5] > 200 and counts[6] > 50

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from fip.display import SCREEN_M
from fip.mirror_match import (GLARE, GRID, OCCLUDER, SCREEN, UNKNOWN, LabelParams, Photometric, Placement,
                              camera_grid, fit_photometric, label_view, linear, mirror_grid, picture_maps, view_gain)
from fip.mirror_synth import Scene, Thumb, build_take, render, ui_canvas
from fip.pose import DEFAULT_SIZE, Pose
from fip.geom import rodrigues
from test_pose import head_cams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = GRID
RECT = (0.146, 0.070)


def test_portrait_picture_top_is_plus_x_and_right_is_minus_y():
    # portrait (h > w): picture up = +x (grid column W-1), picture right = -y (grid row H-1)
    mx, my = picture_maps((320, 147), RECT, Placement(dx_m=0.0, sigma=0.0))
    assert my[H // 2, -1] < my[H // 2, 0]           # +x end is near the picture's top row
    assert mx[-1, W // 2] > mx[0, W // 2]           # -y side is the picture's right
    # the rectangle's centre is the picture's centre with dx 0
    assert abs(mx[H // 2, W // 2] - 73) < 2 and abs(my[H // 2, W // 2] - 160) < 2


def test_landscape_up_follows_up_plus_y():
    a = picture_maps((147, 320), RECT, Placement(dx_m=0.0, sigma=0.0), up_plus_y=True)
    b = picture_maps((147, 320), RECT, Placement(dx_m=0.0, sigma=0.0), up_plus_y=False)
    assert a[1][0, W // 2] < a[1][-1, W // 2]       # +y side (row 0) is the picture's top
    assert b[1][0, W // 2] > b[1][-1, W // 2]
    assert a[0][H // 2, -1] > a[0][H // 2, 0]       # up = +y: right = +x


def test_default_placement_aligns_top_edges():
    p = Placement()
    assert p.dx(RECT) == pytest.approx(RECT[0] / 2 - SCREEN_M[0] / 2)


def test_mirror_grid_is_linear_light_and_marks_the_picture():
    img = np.zeros((320, 147), np.uint8)
    img[:40] = 255                                   # the picture's top: the +x end
    m, on = mirror_grid(img, RECT, Placement(dx_m=0.0, sigma=0.0))
    assert on.all()
    assert m[:, -3:].mean() > 240 and m[:, :W // 2].max() < 1
    assert linear(np.array([[128]], np.uint8))[0, 0] == pytest.approx(255 * (128 / 255) ** 2.2, rel=1e-4)


def test_photometric_fit_is_monotone_and_ignores_outliers():
    rng = np.random.default_rng(0)
    m = rng.uniform(0, 255, 60000)
    c = np.clip(20 + 2.0 * m, 0, 255) + rng.normal(0, 3, m.size)
    out = rng.random(m.size) < 0.2                   # a fifth of the cells covered by a finger
    c[out] = rng.uniform(100, 200, out.sum())
    ph = fit_photometric(m, c)
    assert np.all(np.diff(ph.lut) >= -1e-4)
    for x in (10, 50, 90, 200):
        assert ph(np.array([x]))[0] == pytest.approx(min(20 + 2.0 * x, 255), abs=6)


def test_view_gain_recovers_exposure_and_keeps_saturation():
    ph = Photometric(np.clip(np.arange(256) * 3.0, 0, 255).astype(np.float32), np.full(256, 3.0, np.float32))
    rng = np.random.default_rng(1)
    m = rng.uniform(0, 120, (H, W)).astype(np.float32)
    c = ph(1.2 * m) + 5.0
    c = np.where(ph(1.2 * m) >= 255, 255, c)
    a, b = view_gain(c, m, np.ones((H, W), bool), ph)
    assert a == pytest.approx(1.2, abs=0.03) and b == pytest.approx(5.0, abs=2.0)
    # a saturated prediction stays saturated whatever the offset
    assert ph.predict(np.array([200.0]), 0.8, -30.0)[0] == pytest.approx(255.0)


def grid_scene(dark: bool, seed=0):
    """A camera grid made from a mirror grid through a saturating map, with a thumb from the
    -y side (rows to H-1) and a glare blob; returns (c, m0, on, truth_occ, truth_glare)."""
    rng = np.random.default_rng(seed)
    pic = ui_canvas(320, 147, rng, dark)
    m0, on = mirror_grid(pic, RECT, Placement(dx_m=0.0, sigma=0.0))
    m = mirror_grid(pic, RECT, Placement(dx_m=0.0, sigma=1.0))[0]
    c = np.clip(255.0 * (3.0 * m / 255.0 + 0.05), 0, 255)
    yy, xx = np.mgrid[0:H, 0:W]
    occ = (np.abs(xx - 80) < 12) & (yy > 40)
    occ |= (np.hypot(xx - 80, yy - 40) < 12)
    c[occ] = 150 + rng.normal(0, 3, occ.sum())
    gl = np.hypot(xx - 180, yy - 30) < 3
    c[gl] = 255
    c = np.clip(c + rng.normal(0, 2, c.shape), 0, 255).astype(np.float32)
    return c, m0, on, occ, gl


@pytest.mark.parametrize('dark', [False, True])
def test_label_view_finds_the_thumb(dark):
    c, m0, on, occ, gl = grid_scene(dark)
    valid = np.ones((H, W), bool)
    mm = mirror_grid(ui_canvas(320, 147, np.random.default_rng(0), dark), RECT, Placement(dx_m=0.0, sigma=1.0))[0]
    ph = fit_photometric(mm[~occ], c[~occ])
    lab = label_view(c, valid, m0, on, ph, RECT, LabelParams(), sigma0=1.0)
    pred = lab.cls == OCCLUDER
    iou = (pred & occ).sum() / (pred | occ).sum()
    assert iou > 0.8, iou
    assert lab.cls[gl].tolist().count(OCCLUDER) == 0          # glare is not a finger
    assert lab.prob[occ & pred].max() == 0 and lab.prob[lab.cls == SCREEN].min() == 255
    assert set(np.unique(lab.cls)) <= {UNKNOWN, SCREEN, OCCLUDER, GLARE}


def test_flipped_view_agrees_less_with_content():
    c, m0, on, occ, gl = grid_scene(True, seed=3)
    mm = mirror_grid(ui_canvas(320, 147, np.random.default_rng(3), True), RECT, Placement(dx_m=0.0, sigma=1.0))[0]
    ph = fit_photometric(mm[~occ], c[~occ])
    valid = np.ones((H, W), bool)
    right = label_view(c, valid, m0, on, ph, RECT)
    wrong = label_view(c[::-1, ::-1], valid, m0, on, ph, RECT)
    assert right.ncc > wrong.ncc + 0.3 and right.agree > wrong.agree


def synth_cams_and_pose():
    cams = {c.name: c for c in head_cams()}
    R = rodrigues([0, 0, 0.3]) @ rodrigues([0.25, -0.35, 0.1])
    pose = Pose(R, np.array([0.02, -0.08, -0.30]), 0.9)
    return cams, pose


def test_render_paints_the_screen_and_the_thumb():
    cams, pose = synth_cams_and_pose()
    cam = cams['slam_left']
    bg = np.full((cam.height, cam.width), 60, np.uint8)
    pic = np.full((320, 147), 255, np.uint8)
    L = DEFAULT_SIZE[0] * pose.scale
    sc = Scene(pose, L / 2 + 0.0015 - SCREEN_M[0] / 2, pic, 1.0,
               [Thumb((0.0, -0.08), (0.0, -0.01), 0.008, 0.003, 150.0)])
    img, occ, gl = render(bg, cam, sc, np.random.default_rng(0), noise=0.0)
    cg = camera_grid(img, cam, pose, DEFAULT_SIZE)
    assert cg is not None
    v, valid = cg
    assert valid.mean() > 0.95
    assert np.median(v[valid]) > 250                          # a white screen saturates
    assert occ.sum() > 100 and (img[occ] < 200).mean() > 0.9   # the thumb is darker


def test_end_to_end_on_a_synthetic_take(tmp_path):
    cams, pose = synth_cams_and_pose()
    bg = {k: np.random.default_rng(1).integers(20, 90, (c.height, c.width)).astype(np.uint8) for k, c in cams.items()}
    bases = [dict(images=bg, cams=cams, head=np.eye(4), pose=pose)]
    out = str(tmp_path / 'syn')
    truth = build_take(bases, out, np.random.default_rng(2), dark=True, reps=36, latency_ms=150.0)
    assert truth['sets'] == 36
    # the tool loads the calibration from files; give it the test cameras instead
    code = '''
import json, sys
sys.path.insert(0, {root!r}); sys.path.insert(0, {tests!r})
import numpy as np
import fip.sources.recording as rec
from test_pose import head_cams
cams = {{c.name: c for c in head_cams()}}
rec.factory_calib.load_dir = lambda d: cams
sys.argv = ['mirror_labels', {out!r}, '--labels', {out!r} + '/labels.jsonl', '--out', {out!r} + '/lab', '--truth',
            '--sample', '36', '--lat-range', '0,300']
import runpy
runpy.run_path({tool!r}, run_name='__main__')
'''.format(root=ROOT, tests=os.path.join(ROOT, 'tests'), out=out, tool=os.path.join(ROOT, 'tools', 'mirror_labels.py'))
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads(r.stdout.splitlines()[0])
    t = s['truth']
    assert abs(t['latency_error_ms']) <= 20, s
    assert t['iou_median'] > 0.7 and t['missed'] == 0, t
    assert s['flip_ncc']['right_better'] > 0.9, s
    with open(os.path.join(out, 'lab', 'meta.json')) as f:
        mj = json.load(f)
    v = np.load(os.path.join(out, 'lab', 'views.npz'))
    assert v['img'].shape[1:] == (H, W) and v['prob'].dtype == np.uint8 and len(mj['meta']) == len(v['img'])
    assert set(np.unique(v['prob'])) <= {0, 128, 255}

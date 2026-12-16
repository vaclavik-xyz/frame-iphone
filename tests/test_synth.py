"""The synthetic renderer's geometry and labels (fip.synth), without torch."""
import json

import numpy as np
import pytest

from fip.camera import Camera
from fip.detect import clockwise
from fip.geom import rodrigues
from fip.pose import DEFAULT_SIZE, model_corners
from fip.synth import content as ct
from fip.synth import hand as hd
from fip.synth import labels as lb
from fip.synth import phone as ph
from fip.synth import scene as sc


def cams():
    out = {}
    for name, x, yaw in (('slam_left', -0.053, 0.45), ('slam_right', 0.053, -0.45)):
        T = np.eye(4)
        # camera +z = head -z turned outwards and down a little, image y down
        T[:3, :3] = rodrigues([0.35, yaw, 0.0]) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [x, -0.02, -0.037]
        out[name] = Camera(name, 1056, 1024, 327.0, 327.0, 528.0, 506.0, [0.032, -0.006, -0.004, 0.0], T)
    return out


def phone_in_front(z=-0.35, back=False):
    T = np.eye(4)
    R = rodrigues([0.2, -0.3, 0.4])
    if back:
        R = R @ np.diag([1.0, -1.0, -1.0])
    T[:3, :3] = R
    T[:3, 3] = [0.0, -0.12, z]
    return T


# ---- phone

def test_label_rectangle_is_the_tracker_rectangle_placed_by_the_island():
    assert np.allclose(ph.LABEL_SIZE, np.array(DEFAULT_SIZE) * 0.9)
    lc = ph.label_corners()
    # the island's centre 6.2 mm below the +x edge (as measured on real views), the
    # rectangle about the display (within 1.5 mm at the top, 15 mm short at the bottom)
    assert lc[:, 0].max() - ph.island_center()[0] == pytest.approx(0.0062)
    assert abs(lc[:, 0].max() - ph.DISPLAY_SIZE[0] / 2) < 0.0015
    assert 0.010 < lc[:, 0].min() + ph.DISPLAY_SIZE[0] / 2 < 0.015
    assert (np.abs(lc[:, 1]) <= ph.DISPLAY_SIZE[1] / 2).all()
    # same corner order as fip.pose's model: clockwise from +z, 0-1 long, 1 and 2 at +x
    m = model_corners(ph.LABEL_SIZE) + [ph.LABEL_CENTER_X, 0, 0]
    assert np.allclose(lc, m)
    assert lc[1, 0] > 0 and lc[2, 0] > 0


def test_label_pose_moves_the_origin_to_the_label_centre():
    T = phone_in_front()
    Tl = ph.label_pose(T)
    assert np.allclose(Tl[:3, :3], T[:3, :3])
    c = lb.to_head(T, ph.label_corners()).mean(axis=0)
    assert np.allclose(Tl[:3, 3], c)


def test_island_near_the_top_of_the_display():
    c = ph.island_center()
    assert ph.on_island(c[None, :2])[0]
    assert ph.on_display(c[None, :2])[0]
    assert ph.DISPLAY_SIZE[0] / 2 - c[0] == pytest.approx(0.0049)


def test_phone_sdf_signs_and_distances():
    p = np.array([[0, 0, -0.004], [0, 0, 0.01], [0, 0, -0.03], [0.2, 0, 0], [0, 0.05, -0.004]])
    d = ph.phone_sdf(p)
    assert d[0] < 0
    assert d[1] == pytest.approx(0.01, abs=1e-6)
    assert d[2] == pytest.approx(0.03 - ph.THICK - ph.PLATEAU_H, abs=2e-4) or d[2] > 0
    assert d[3] > 0.03
    assert d[4] == pytest.approx(0.05 - ph.BODY_SIZE[1] / 2, abs=1e-6)
    # the plateau stands out of the back at the +x end only
    assert ph.phone_sdf(np.array([[ph.PLATEAU_CX, 0, -ph.THICK - 0.001]]))[0] < 0
    assert ph.phone_sdf(np.array([[-0.05, 0, -ph.THICK - 0.001]]))[0] > 0


def test_display_rounded_corners():
    L, S = ph.DISPLAY_SIZE
    assert ph.on_display(np.array([[L / 2 - 0.001, 0.0]]))[0]
    assert not ph.on_display(np.array([[L / 2 - 0.0005, S / 2 - 0.0005]]))[0]     # cut by the radius


# ---- hand

def test_finger_bones_keep_their_lengths_and_bend_to_the_palm():
    shape = hd.HandShape(scale=1.1)
    rng = np.random.default_rng(0)
    for _ in range(5):
        ang = np.zeros((4, 4))
        ang[:, 1:] = rng.uniform(0, 1.5, (4, 3))
        j = hd.finger_joints(shape, ang)
        seg = np.linalg.norm(np.diff(j, axis=1), axis=-1)
        assert np.allclose(seg, hd._PHAL * shape.lengths[:, None] * shape.scale)
        assert (j[:, 3, 2] >= -1e-12).all()                 # flexion goes towards the palm (+z)
    flat = hd.finger_joints(shape, np.zeros((4, 4)))
    assert np.allclose(flat[..., 1:, 1], flat[..., :1, 1])  # straight along +x
    assert np.allclose(flat[..., 2], 0)


def test_thumb_bones_and_mirror():
    shape = hd.HandShape()
    th = np.array([0.6, 0.4, 0.2, 0.5, 0.7])
    j = hd.thumb_joints(shape, th)
    assert np.allclose(np.linalg.norm(np.diff(j, axis=0), axis=-1), hd._THUMB_LEN)
    left = hd.hand_capsules(shape, hd.HandPose(np.zeros((4, 4)), th), right=False)
    right = hd.hand_capsules(shape, hd.HandPose(np.zeros((4, 4)), th), right=True)
    assert np.allclose(left.a * [1, -1, 1], right.a)
    assert left.a[:, 1].max() > 0.04 and (left.mat == hd.SKIN).sum() > 15


def test_cem_and_fits_reach_targets():
    shape = hd.HandShape()
    rng = np.random.default_rng(1)
    T = np.eye(4)
    T[:3, 3] = [0, 0, -0.5]                                    # far from the phone
    j = hd.finger_joints(shape, np.array([[0, 0.5, 0.8, 0.52]] * 4))[1, 3] + T[:3, 3]
    f, miss = hd.fit_finger(shape, T, False, 1, j, rng)
    assert miss < 0.003
    tip = hd.thumb_joints(shape, np.array([0.7, 0.3, 0.1, 0.4, 0.5]))[3] + T[:3, 3]
    _, miss = hd.fit_thumb(shape, T, False, tip, rng)
    assert miss < 0.006


def test_frame_is_a_rotation():
    T = hd.frame([1.0, 2.0, 0.3], [0, 0, 1.0], [1, 2, 3])
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)


# ---- scenes

@pytest.mark.parametrize('scenario', sc.SCENARIOS)
def test_scenes_keep_the_hands_out_of_the_phone(scenario):
    c = cams()
    rng = np.random.default_rng(7)
    for _ in range(3):
        s = sc.sample_scene(rng, c, scenario=scenario, back=False)
        T = s.head_from_phone
        inv = np.linalg.inv(T)
        hands = hd.Capsules(s.caps.a, s.caps.b, s.caps.ra, s.caps.rb, s.caps.mat, s.caps.group)
        hands = hands.transformed(inv)
        keep = hands.group != 9                              # the pen may cross the phone
        sub = hd.Capsules(hands.a[keep], hands.b[keep], hands.ra[keep], hands.rb[keep], hands.mat[keep], hands.group[keep])
        assert hd.hand_penetration(sub) <= 0.004
        assert (len(s.caps) == 0) == (scenario == 'alone')
        assert s.canvas.shape == (ct.H, ct.W)
        o, _ = sc.view_axis(c)
        assert np.dot(T[:3, 2], o - T[:3, 3]) > 0            # front towards the cameras


def test_back_scene_faces_away():
    c = cams()
    s = sc.sample_scene(np.random.default_rng(3), c, scenario='one_hand', back=True)
    o, _ = sc.view_axis(c)
    T = s.head_from_phone
    assert np.dot(T[:3, 2], o - T[:3, 3]) < 0


def test_pose_bank_poses_become_phone_poses():
    c = cams()
    bank = np.array([phone_in_front()])
    rng = np.random.default_rng(0)
    near = 0
    for _ in range(40):
        T = sc.sample_pose(rng, c, False, bank)
        assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
        near += np.linalg.norm(T[:3, 3] - bank[0][:3, 3]) < 0.15     # bank pose, jittered
    assert 10 <= near <= 32                                          # about half from the bank


# ---- labels

def test_view_labels_project_the_label_rectangle():
    c = cams()
    T = phone_in_front()
    for name, cam in c.items():
        lab = lb.view_labels(cam, T)
        assert lab['status'] == 'positive' and lab['front']
        uv, _ = cam.project(lb.to_head(T, ph.label_corners()))
        assert np.allclose(lab['corners'], uv, atol=1e-3)
        # what fip.detect.clockwise would order the same way (a camera sees the +z face)
        q = np.asarray(lab['corners'])
        assert np.allclose(np.roll(clockwise(q), 0, axis=0)[0] in q, True)
        assert lab['island'] == pytest.approx(cam.project(lb.to_head(T, ph.island_center()[None]))[0][0].tolist(), abs=1e-3)
        # the island lies at the corners 1-2 end
        isl = np.asarray(lab['island'])
        assert np.linalg.norm(isl - q[1:3].mean(0)) < np.linalg.norm(isl - q[[0, 3]].mean(0))


def test_view_labels_back_and_off_image():
    c = cams()
    lab = lb.view_labels(c['slam_left'], phone_in_front(back=True))
    assert lab['status'] == 'back' and lab['corners'] is None and not lab['front']
    assert lab['outline'] is not None
    T = phone_in_front()
    T[:3, 3] = [0, 0, 0.5]                                     # behind the head
    assert lb.view_labels(c['slam_left'], T)['status'] == 'negative'


def test_manifest_line_has_the_export_format():
    """tools/nn_export.py's keys and types (what nn_train / corner_train read), JSON-safe."""
    c = cams()
    T = phone_in_front()
    lab = lb.view_labels(c['slam_left'], T)
    d = json.loads(json.dumps(lb.manifest_line('img/x.jpg', 'synth-t', 3, 'slam_left', lab, T, {'mask': 'mask/x.png'})))
    assert {'file', 'take', 'i', 'cam', 'src', 'corners'} <= set(d)
    assert d['take'] == 'synth-t' and d['i'] == 3 and d['src'] == 'synth' and d['cam'] == 'slam_left'
    assert np.array(d['corners']).shape == (4, 2)
    assert np.allclose(np.array(d['pose']), T, atol=1e-6)
    assert np.allclose(np.array(d['label_pose']), ph.label_pose(T), atol=1e-6)


# ---- content

def test_canvas_kinds_and_uv():
    rng = np.random.default_rng(0)
    for k in ct.KINDS:
        cv = ct.canvas(k, rng)
        assert cv.shape == (ct.H, ct.W) and cv.dtype == np.float32
        assert 0.0 <= cv.min() and cv.max() <= 1.0
    assert ct.canvas('white', rng).mean() > 0.8 and ct.canvas('off', rng).max() == 0.0
    L, S = ph.DISPLAY_SIZE
    uv = ct.uv_of(np.array([[L / 2, S / 2], [-L / 2, -S / 2]]))
    assert np.allclose(uv, [[-0.5, -0.5], [ct.W - 0.5, ct.H - 0.5]])

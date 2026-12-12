import cv2
import numpy as np

from fip.camera import Camera
from fip.geom import angle_deg, rodrigues
from fip.pose import Pose, mono_poses
from fip.source import CameraFrame, FrameSet
from fip.tracker import PhoneTracker
from test_pose import head_cams, observe


def render(cam, pose, size=(0.162, 0.078)):
    img = np.full((cam.height, cam.width), 40, np.uint8)
    if pose is not None:
        # densely sampled edges, so the fisheye's bending of the sides is drawn too
        c = pose.corners(size)
        pts = np.concatenate([c[k] + np.linspace(0, 1, 40)[:, None] * (c[(k + 1) % 4] - c[k]) for k in range(4)])
        uv, _ = cam.project(pts)
        cv2.fillPoly(img, [np.round(uv * 4).astype(np.int32)], 250, shift=2)
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def frameset(cams, pose, head, t):
    frames = {}
    for cam in cams:
        frames[cam.name] = CameraFrame(cam.name, render(cam, pose), t, cam, head)
    return FrameSet(t, frames)


def test_tracker_follows_a_moving_phone_and_keeps_its_orientation():
    cams = head_cams()
    tr = PhoneTracker({c.name: c for c in cams}, full_every=1000)
    head = np.eye(4)
    head[:3, 3] = [0.1, 1.6, 0.2]                       # the head somewhere in the room
    results = []
    for i in range(6):
        R = rodrigues([0.25, -0.4 + 0.05 * i, 0.1])
        truth = Pose(R, np.array([0.03 + 0.01 * i, -0.12, -0.42]))
        results.append((truth, tr.step(frameset(cams, truth, head, i * 33_000_000))))
    for truth, r in results:
        assert r.kind == 'stereo'
        assert np.linalg.norm(r.pose.t - truth.t) < 0.006
        assert r.world is not None and np.allclose(r.world[:3, 3], head[:3, :3] @ r.pose.t + head[:3, 3])
    # the "top" end chosen at the start is kept: no 180-degree flips between sets
    ref = results[0][1].pose.R @ results[0][0].R.T
    for truth, r in results[1:]:
        assert angle_deg(r.pose.R @ truth.R.T, ref) < 3.0
    r = tr.step(frameset(cams, None, head, 7 * 33_000_000))
    assert r.kind == 'none' and r.pose is None


def test_mono_poses_returns_both_tilts_once():
    cam = head_cams()[0]
    truth = Pose(rodrigues([0.05, 0.05, 0.3]), np.array([0.0, -0.05, -0.45]))   # near front-on
    ps = mono_poses(cam, observe(cam, truth, np.random.default_rng(4), noise=0.3))
    normals = [p.R[:, 2] for p in ps]
    for i in range(len(normals)):
        for j in range(i):
            assert normals[i] @ normals[j] < np.cos(np.radians(2.0))   # no flip twins
    assert any(p.R[:, 2] @ truth.R[:, 2] > np.cos(np.radians(5)) for p in ps[:2])


def _primed(cams, head):
    tr = PhoneTracker({c.name: c for c in cams}, full_every=1000)
    R = rodrigues([0.1, -0.2, 0.0])          # nearly facing the head
    for i in range(3):
        truth = Pose(R, np.array([0.02, -0.1, -0.42 + 0.002 * i]))
        assert tr.step(frameset(cams, truth, head, i * 33_000_000)).kind == 'stereo'
    return tr, R


def one_camera_set(cams, pose, head, t):
    fs = frameset(cams, pose, head, t)
    blank = render(cams[1], None)
    fs.frames['slam_right'] = CameraFrame('slam_right', blank, t, cams[1], head)
    return fs


def test_one_camera_follows_the_prediction():
    cams = head_cams()
    head = np.eye(4)
    tr, R = _primed(cams, head)
    truth = Pose(R, np.array([0.025, -0.1, -0.414]))
    r = tr.step(one_camera_set(cams, truth, head, 3 * 33_000_000))
    assert r.kind == 'mono'
    assert np.linalg.norm(r.pose.t - truth.t) < 0.02
    assert r.pose.R[:, 2] @ truth.R[:, 2] > np.cos(np.radians(5))


def test_one_camera_pose_turned_away_from_the_prediction_is_refused():
    cams = head_cams()
    head = np.eye(4)
    tr, R = _primed(cams, head)
    turned = Pose(rodrigues([np.radians(45), 0, 0]) @ R, np.array([0.02, -0.1, -0.414]))
    r = tr.step(one_camera_set(cams, turned, head, 3 * 33_000_000))
    assert r.kind == 'none'


def test_mono_poses_gives_two_distinct_tilts_for_a_tilted_screen():
    cam = head_cams()[0]
    truth = Pose(rodrigues([0.5, -0.3, 0.2]), np.array([0.0, -0.05, -0.45]))
    ps = mono_poses(cam, observe(cam, truth, np.random.default_rng(5), noise=0.1))
    assert len(ps) == 2
    assert ps[0].R[:, 2] @ ps[1].R[:, 2] < np.cos(np.radians(2.0))
    assert any(p.R[:, 2] @ truth.R[:, 2] > np.cos(np.radians(3)) for p in ps)

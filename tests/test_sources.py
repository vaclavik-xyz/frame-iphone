import json
import os

import numpy as np
import pytest

from fip.camera import Camera
from fip.geom import interp_pose, log_rot, rodrigues
from fip.source import PoseHistory
from fip.sources.recording import SET_CAM, SET_HDR, RecordingSource


def make_cam(name='slam_left', w=64, h=48):
    T = np.eye(4)
    T[:3, :3] = rodrigues([0.1, -0.2, 0.05])
    T[:3, 3] = [0.03, 0.01, -0.02]
    return Camera(name, w, h, 40.0, 41.0, w / 2 - 0.5, h / 2 + 0.3, [0.01, -0.002, 0.0005, -0.0001], T)


def test_kb4_roundtrip():
    cam = make_cam()
    uv = np.array([[3.0, 4.0], [32.0, 24.0], [60.0, 40.0]])
    np.testing.assert_allclose(cam.project_cam(cam.unproject(uv)), uv, atol=1e-6)


def test_head_projection_matches_rays():
    cam = make_cam()
    p = np.array([[0.1, -0.05, 0.4], [0.0, 0.0, 1.0]])       # in front of the camera (its +z)
    uv, depth = cam.project(p)
    rays = cam.rays(uv)
    d = (p - cam.origin) / np.linalg.norm(p - cam.origin, axis=1, keepdims=True)
    np.testing.assert_allclose(rays, d, atol=1e-6)


def test_interp_pose_midpoint():
    A = np.eye(4)
    B = np.eye(4)
    B[:3, :3] = rodrigues([0, 0.4, 0])
    B[:3, 3] = [0.2, 0, 0]
    M = interp_pose(A, B, 0.5)
    np.testing.assert_allclose(log_rot(M[:3, :3]), [0, 0.2, 0], atol=1e-9)
    np.testing.assert_allclose(M[:3, 3], [0.1, 0, 0])


def test_pose_history_refuses_gaps_and_outside():
    h = PoseHistory()
    h.add(0, np.eye(4))
    h.add(10_000_000, np.eye(4))
    h.add(200_000_000, np.eye(4))
    assert h.at(5_000_000) is not None
    assert h.at(100_000_000) is None          # 190 ms gap
    assert h.at(-1) is None and h.at(300_000_000) is None


def write_rec(d, cams, sets, meta, poses=None):
    with open(os.path.join(d, 'sets.bin'), 'wb') as f:
        for frames in sets:
            body = b''.join(SET_CAM.pack(n.encode(), img.shape[1], img.shape[0], cap, dq)
                            for n, img, cap, dq in frames)
            px = b''.join(img.tobytes() for _, img, _, _ in frames)
            f.write(SET_HDR.pack(b'FHSET01\0', len(frames), SET_HDR.size + len(body) + len(px)) + body + px)
        f.write(b'FHSET01\0' + b'\x05')   # a truncated last record is ignored
    with open(os.path.join(d, 'meta.json'), 'w') as f:
        json.dump(meta, f)
    if poses:
        with open(os.path.join(d, 'poses.jsonl'), 'w') as f:
            for t, x in poses:
                m = [1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0]
                f.write(json.dumps({'t': t, 'hmd': {'m': m, 'r': 200, 'ok': True}}) + '\n')
            f.write('{"t": 12')               # cut short


def test_recording_source(tmp_path):
    cams = {'slam_left': make_cam('slam_left'), 'slam_right': make_cam('slam_right')}
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (48, 64), dtype=np.uint8) for _ in range(4)]
    off = 1_000_000                                   # raw - mono at both ends: constant here
    sets = [
        [('slam_left', imgs[0], 100_000_000 + off, 101_000_000),
         ('slam_left_dk', imgs[1], 108_000_000 + off, 109_000_000),
         ('slam_right', imgs[2], 100_500_000 + off, 101_200_000)],
        [('slam_left', imgs[3], 133_000_000 + off, 134_000_000),
         ('upper_left', np.zeros((10, 10), np.uint8), 133_000_000 + off, 134_000_000)],
    ]
    meta = dict(raw_minus_mono_ns=off, raw_minus_mono_end_ns=off, start_mono_ns=0, end_mono_ns=10**9)
    write_rec(tmp_path, cams, sets, meta, poses=[(90_000_000, 0.0), (110_000_000, 1.0), (140_000_000, 1.0)])
    src = RecordingSource(str(tmp_path), cams=cams)
    assert len(src) == 2
    s0, s1 = list(src.sets())
    assert set(s0.frames) == {'slam_left', 'slam_left_dk', 'slam_right'}
    assert s0.frames['slam_left_dk'].dark and s0.frames['slam_left_dk'].cam_id == 'slam_left'
    np.testing.assert_array_equal(s0.frames['slam_right'].image, imgs[2])
    assert s0.frames['slam_left'].t_ns == 100_000_000
    assert s0.t_ns == 100_500_000
    assert s0.frames['slam_left'].head_pose[0, 3] == pytest.approx(0.5)
    assert set(s1.frames) == {'slam_left'}             # unknown camera skipped
    np.testing.assert_array_equal(src.read(1).frames['slam_left'].image, imgs[3])


def test_clock_offset_interpolated(tmp_path):
    cams = {'slam_left': make_cam('slam_left')}
    img = np.zeros((48, 64), np.uint8)
    meta = dict(raw_minus_mono_ns=0, raw_minus_mono_end_ns=1_000_000, start_mono_ns=0, end_mono_ns=20_000_000_000)
    write_rec(tmp_path, cams, [[('slam_left', img, 10_000_000_000, 0)]], meta)
    src = RecordingSource(str(tmp_path), cams=cams)
    # halfway through, the offset is halfway: 0.5 ms
    assert abs(src.read(0).frames['slam_left'].t_ns - (10_000_000_000 - 500_000)) < 1000


def test_pose_history_keeps_only_recent_when_live():
    h = PoseHistory(keep_s=1.0)
    for i in range(1000):
        h.add(i * 4_000_000, np.eye(4))            # 4 s at 250 Hz
    assert h.t[-1] - h.t[0] <= 1.5e9
    assert h.at(3_990_000_000 - 2_000_000) is not None and h.at(1_000_000_000) is None

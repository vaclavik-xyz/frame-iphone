import numpy as np

from fip.camera import Camera
from fip.detect import clockwise
from fip.geom import angle_deg, rodrigues
from fip.pose import DEFAULT_SIZE, Pose, model_corners, mono_poses, stereo_pose


def head_cams():
    """Two fisheye cameras 6 cm apart looking forward (head -z), like the side pair."""
    cams = []
    for name, x in (('slam_left', -0.03), ('slam_right', 0.03)):
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])     # camera +z = head -z, image y down = head -y
        T[:3, 3] = [x, 0, 0]
        cams.append(Camera(name, 1056, 1024, 300.0, 300.0, 527.5, 511.5, [0.01, 0.0, 0.0, 0.0], T))
    return cams


def phone_truth():
    R = rodrigues([0.3, -0.5, 0.2])          # normal (+z) towards the head, tilted
    return Pose(R, np.array([0.05, -0.1, -0.42]))


def observe(cam, pose, rng, noise=0.2, start=0):
    uv, _ = cam.project(pose.corners())
    uv = uv + rng.normal(0, noise, uv.shape)
    return np.roll(clockwise(uv), start, axis=0)


def close(p, q, mm=2.0, deg=1.0):
    """Equal up to the 180-degree turn about the normal."""
    return np.linalg.norm(p.t - q.t) * 1000 < mm and min(angle_deg(p.R, q.R), angle_deg(p.flipped().R, q.R)) < deg


def test_truth_faces_the_cameras():
    t = phone_truth()
    assert t.R[:, 2] @ (np.zeros(3) - t.t) > 0


def test_stereo_pose_exact_without_noise():
    L, R = head_cams()
    truth = phone_truth()
    rng = np.random.default_rng(0)
    p = stereo_pose(L, observe(L, truth, rng, noise=0, start=1), R, observe(R, truth, rng, noise=0, start=3))
    assert p is not None and close(p, truth, mm=0.1, deg=0.05)
    assert abs(p.scale - 1.0) < 1e-3
    big = Pose(truth.R, truth.t, 1.1)
    p = stereo_pose(L, observe(L, big, rng, noise=0), R, observe(R, big, rng, noise=0))
    assert abs(p.scale - 1.1) < 1e-3


def test_stereo_pose_with_pixel_noise():
    # 0.2 px corner noise, 6 cm baseline, 0.42 m: depth and scale trade off by a few mm
    L, R = head_cams()
    truth = phone_truth()
    errs = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        p = stereo_pose(L, observe(L, truth, rng), R, observe(R, truth, rng))
        assert close(p, truth, mm=10.0, deg=1.5)
        errs.append(np.linalg.norm(p.t - truth.t) * 1000)
    assert np.median(errs) < 4.0


def test_mono_pose_has_truth_among_solutions():
    L, _ = head_cams()
    truth = phone_truth()
    rng = np.random.default_rng(1)
    ps = mono_poses(L, observe(L, truth, rng, noise=0.1, start=2))
    assert ps and any(close(p, truth, mm=8.0, deg=3.0) for p in ps)


def test_model_size_and_flip():
    c = model_corners(DEFAULT_SIZE)
    assert np.allclose(np.linalg.norm(c[1] - c[0]), DEFAULT_SIZE[0])
    p = phone_truth()
    assert np.allclose(sorted(map(tuple, p.flipped().corners())), sorted(map(tuple, p.corners())))


def test_stereo_pose_resists_finger_occluded_corner():
    L, R = head_cams()
    truth = phone_truth()
    rng = np.random.default_rng(7)
    cL = observe(L, truth, rng, noise=0.2)
    cR = observe(R, truth, rng, noise=0.2)
    # Simulate a thumb pushing one corner in the left camera by 12 px
    cL_occ = cL.copy()
    cL_occ[0] += np.array([10.0, -7.0])
    p = stereo_pose(L, cL_occ, R, cR)
    assert p is not None
    assert close(p, truth, mm=6.0, deg=1.5), (np.linalg.norm(p.t - truth.t) * 1000, p.rms_rad)
    assert p.rms_rad < 0.004


def test_stereo_pose_still_rejects_corrupted_pair():
    L, R = head_cams()
    truth = phone_truth()
    rng = np.random.default_rng(8)
    cL = observe(L, truth, rng, noise=0.2) + rng.normal(0, 12.0, (4, 2))
    cR = observe(R, truth, rng, noise=0.2) + rng.normal(0, 12.0, (4, 2))
    p = stereo_pose(L, cL, R, cR)
    assert p is None or p.rms_rad > 0.004

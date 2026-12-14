import numpy as np

from fip.filter import PoseFilter
from fip.geom import angle_deg, rodrigues


def pose(p, w=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = rodrigues(w)
    M[:3, 3] = p
    return M


def test_still_noise_is_smoothed():
    rng = np.random.default_rng(0)
    f = PoseFilter()
    raw, out = [], []
    for i in range(300):
        M = pose(np.array([0.1, 1.2, -0.4]) + rng.normal(0, 0.001, 3), rng.normal(0, 0.003, 3))
        raw.append(M[:3, 3])
        out.append(f.update(i / 30, M)[:3, 3])
    jit_raw = np.std(np.diff(np.array(raw[50:]), axis=0))
    jit_out = np.std(np.diff(np.array(out[50:]), axis=0))
    assert jit_out < 0.35 * jit_raw


def test_fast_motion_does_not_lag_much():
    f = PoseFilter()
    for i in range(60):
        t = i / 30
        M = f.update(t, pose([0.5 * t, 1.2, -0.4], [0, 0.8 * t, 0]))   # 0.5 m/s, 46 deg/s
    assert abs(M[0, 3] - 0.5 * t) < 0.012
    assert angle_deg(M[:3, :3], rodrigues([0, 0.8 * t, 0])) < 2.0
    P = f.predict(t + 0.05)
    assert abs(P[0, 3] - 0.5 * (t + 0.05)) < 0.015


def test_reset_after_a_gap():
    f = PoseFilter()
    f.update(0.0, pose([0, 0, 0]))
    M = f.update(1.0, pose([1, 0, 0]))           # 1 s later: start over, no smoothing across
    assert np.allclose(M[:3, 3], [1, 0, 0])
    assert f.predict(5.0)[0, 3] == 1.0            # no velocity after a reset, ahead capped


def test_velocity_is_unbiased_at_constant_speed():
    f = PoseFilter()
    for i in range(60):
        t = i / 30
        f.update(t, pose([0.5 * t, 0.0, 0.0]))
    # Previously biased +40% (0.70 m/s for 0.50 m/s true speed)
    assert abs(f.v[0] - 0.5) < 0.02


def test_depth_jitter_damped_stronger_than_lateral():
    rng = np.random.default_rng(1)
    f = PoseFilter(depth_scale=0.5)
    out = []
    for i in range(300):
        # Equal 3 mm noise in X and Z (screen normal is +Z)
        M = pose([rng.normal(0, 0.003), 0.0, rng.normal(0, 0.003)])
        out.append(f.update(i / 30, M)[:3, 3])
    arr = np.array(out[60:])
    assert np.std(arr[:, 2]) < 0.85 * np.std(arr[:, 0])

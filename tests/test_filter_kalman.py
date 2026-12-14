import numpy as np
import pytest

from fip.filter import FILTERS, KalmanPoseFilter, PoseFilter, make_filter
from fip.geom import angle_deg, log_rot, rodrigues

TICK = 1 / 90


def pose(p, w=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = rodrigues(w)
    M[:3, 3] = p
    return M


def noisy_still(rng, n, kind='stereo', p0=(0.1, 1.2, -0.4)):
    """A still phone, noise as measured (worse along the screen normal +z and in tilt)."""
    for i in range(n):
        p = np.array(p0) + rng.normal(0, [0.0006, 0.0006, 0.0015])
        w = np.radians(rng.normal(0, [1.5, 1.5, 0.5]))
        yield i / 30, pose(p, w), kind


def test_still_noisy_phone_converges_and_stays_still():
    rng = np.random.default_rng(0)
    f = KalmanPoseFilter()
    raw, drawn = [], []
    for t, M, kind in noisy_still(rng, 300):
        f.update(t, M, kind=kind)
        if t > 3:
            raw.append(M)
            for k in range(3):                      # three render ticks per tracker result
                drawn.append(f.predict(t + 0.05 + k * TICK))
    Praw = np.array([M[:3, 3] for M in raw])
    P = np.array([D[:3, 3] for D in drawn])
    assert np.abs(P.mean(0) - [0.1, 1.2, -0.4]).max() < 0.0003          # converged
    assert np.all(P.std(0) < 0.8 * Praw.std(0))                           # smoothed
    rot = lambda Ms: np.array([log_rot(M[:3, :3]) for M in Ms])          # noqa: E731
    assert np.all(rot(drawn).std(0) < 0.8 * rot(raw).std(0))
    # the drawn pose barely moves per render tick: a fraction of the raw 30 Hz jitter
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    raw_step = np.linalg.norm(np.diff(Praw, axis=0), axis=1)
    assert np.percentile(step, 90) < 0.25 * np.percentile(raw_step, 90)
    # and the velocity estimate, being noise, is not extrapolated
    assert f._gain(f._pos) == 0.0 and f._gain(f._rot) == 0.0


def test_constant_velocity_is_tracked_without_lag():
    f = KalmanPoseFilter(blend=0, gate_v=0)
    for i in range(90):
        t = i / 30
        M = f.update(t, pose([0.3 * t, 1.2, -0.4], [0, 0.6 * t, 0]))   # 0.3 m/s, 34 deg/s
    assert abs(M[0, 3] - 0.3 * t) < 1e-4
    assert angle_deg(M[:3, :3], rodrigues([0, 0.6 * t, 0])) < 0.01
    assert abs(f.v[0] - 0.3) < 1e-3 and abs(f.w[1] - 0.6) < 1e-3
    P = f.predict(t + 0.05)
    assert abs(P[0, 3] - 0.3 * (t + 0.05)) < 1e-4
    assert angle_deg(P[:3, :3], rodrigues([0, 0.6 * (t + 0.05), 0])) < 0.01


def test_velocity_gate_opens_for_a_fast_move():
    f = KalmanPoseFilter()
    for i in range(60):
        t = i / 30
        f.update(t, pose([1.0 * t, 1.2, -0.4], [0, 2.0 * t, 0]))       # 1 m/s, 115 deg/s
    assert f._gain(f._pos) == 1.0 and f._gain(f._rot) == 1.0


def test_noisy_constant_velocity_has_no_steady_state_lag():
    rng = np.random.default_rng(3)
    f = KalmanPoseFilter(blend=0)
    err = []
    for i in range(240):
        t = i / 30
        true = np.array([0.2 * t, 1.2, -0.4])
        M = f.update(t, pose(true + rng.normal(0, 0.0006, 3)))
        if t > 3:
            err.append(M[0, 3] - true[0])
    assert abs(np.mean(err)) < 0.0005          # unbiased: a lagging filter sits behind


def test_reset_after_a_gap():
    f = KalmanPoseFilter()
    for i in range(30):
        f.update(i / 30, pose([0.3 * i / 30, 0, 0]))
    M = f.update(2.0, pose([1, 0, 0]))         # 1 s later: start over, no smoothing across
    assert np.allclose(M[:3, 3], [1, 0, 0])
    assert np.allclose(f.v, 0)
    assert np.allclose(f.predict(5.0)[:3, 3], [1, 0, 0])


def test_reset_clears_state():
    f = KalmanPoseFilter()
    f.update(0.0, pose([0, 0, 0]))
    f.reset()
    assert f.predict(0.1) is None
    assert np.allclose(f.update(0.2, pose([0.5, 0, 0]))[:3, 3], [0.5, 0, 0])


def _step_response(p, w, kind='stereo'):
    """How far one result off a still phone moves the filtered pose: (m, deg)."""
    f = KalmanPoseFilter()
    for i in range(60):
        f.update(i / 30, pose([0, 0, 0]))
    M = f.update(2.0, pose(p, w), kind=kind)
    return np.linalg.norm(M[:3, 3]), angle_deg(M[:3, :3], np.eye(3))


def test_mono_measurements_weigh_less_than_stereo():
    for p, w, i in (([0.003, 0, 0], [0, 0, 0], 0), ([0, 0, 0], [0.02, 0, 0], 1)):
        stereo, mono = _step_response(p, w, 'stereo')[i], _step_response(p, w, 'mono')[i]
        assert 0 < mono < 0.7 * stereo


def test_depth_and_tilt_weigh_less_than_in_plane():
    # the screen normal is +z here
    assert _step_response([0, 0, 0.003], [0, 0, 0])[0] < 0.85 * _step_response([0.003, 0, 0], [0, 0, 0])[0]
    assert _step_response([0, 0, 0], [0.02, 0, 0])[1] < 0.8 * _step_response([0, 0, 0], [0, 0, 0.02])[1]


def test_flipped_pose_snaps_instead_of_spinning():
    f = KalmanPoseFilter()
    for i in range(30):
        f.update(i / 30, pose([0, 0, 0]))
    M = f.update(1.0, pose([0, 0, 0], [0, 0, np.pi]))     # a 180 degree identity flip
    assert angle_deg(M[:3, :3], rodrigues([0, 0, np.pi])) < 1e-6
    assert np.linalg.norm(f.w) == 0


def test_blend_spreads_an_update_over_the_next_ticks():
    def drawn(blend):
        f = KalmanPoseFilter(blend=blend, gate_v=0)
        for i in range(60):
            f.update(i / 30, pose([0, 0, 0]))
        t = 59 / 30 + 0.05
        before = f.predict(t)[0, 3]
        f.update(2.0, pose([0.002, 0, 0]))
        return before, [f.predict(t + k * TICK)[0, 3] for k in range(5)]
    b0, plain = drawn(0.0)
    b1, blended = drawn(0.033)
    assert b0 == b1 == 0.0
    assert blended[0] == pytest.approx(0.0, abs=1e-12)     # no jump at the tick it lands on
    assert np.all(np.diff(blended) > 0)                     # then eases over
    assert blended[3] == pytest.approx(plain[3], abs=1e-9)  # and has fully caught up after 33 ms


def test_one_euro_accepts_kind_and_blend_off_by_default():
    a, b = PoseFilter(), PoseFilter()
    rng = np.random.default_rng(5)
    for t, M, _ in noisy_still(rng, 60):
        assert np.allclose(a.update(t, M), b.update(t, M, kind='mono'))
        assert np.allclose(a.predict(t + 0.05), b.predict(t + 0.05))


def test_make_filter_by_name():
    assert set(FILTERS) == {'oneeuro', 'kalman'}
    f = make_filter('kalman', gate_v=2, accel=0.3)
    assert isinstance(f, KalmanPoseFilter) and f.gate_v == 2.0
    assert isinstance(make_filter(), PoseFilter)

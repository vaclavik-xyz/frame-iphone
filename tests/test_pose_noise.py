import numpy as np

from fip.geom import rodrigues
from fip.pose_noise import pose_noise


def _poses(rot_deg=0.0, pos_mm=0.0, n=150, hz=30.0, seed=0):
    """A phone turning and moving smoothly at 0.3 m, with tilt and position noise on top."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / hz
    Ms = []
    for x in t:
        M = np.eye(4)
        tilt = rodrigues(np.radians(rot_deg) * np.array([rng.normal(), rng.normal(), 0.0]))
        M[:3, :3] = rodrigues(np.array([0.0, 0.0, 0.3 * x])) @ tilt
        M[:3, 3] = [0.05 * x, 0.0, 0.3] + rng.normal(0, pos_mm / 1000, 3)
        Ms.append(M)
    return t, Ms


def test_smooth_motion_has_no_noise():
    t, Ms = _poses()
    n = pose_noise(t, Ms)
    assert n['scored'] > 100
    assert n['residual_mm']['median'] < 0.05
    assert n['tilt_deg']['p90'] < 0.05


def test_tilt_noise_shows_as_tilt_and_frame_to_frame_change():
    _, quiet = _poses(rot_deg=0.5)
    t, Ms = _poses(rot_deg=2.0)
    a, b = pose_noise(t, quiet), pose_noise(t, Ms)
    assert b['tilt_deg']['median'] > 3 * a['tilt_deg']['median']
    assert b['step_deg']['median'] > 3 * a['step_deg']['median']
    # about the noise's own size: 2 deg per axis on a 2-axis tilt, a pose left out of its average
    assert 1.5 < b['tilt_deg']['median'] < 4.0
    assert b['residual_mm']['median'] > 3 * a['residual_mm']['median']


def test_gaps_are_not_bridged():
    t, Ms = _poses(rot_deg=1.0)
    t = t.copy()
    t[75:] += 5.0                       # two stretches 5 s apart
    n = pose_noise(t, Ms)
    assert n['step_deg']['n'] == len(t) - 2


def test_recordings_at_15_sets_a_second_are_scored():
    t, Ms = _poses(rot_deg=1.0, hz=15.0)
    n = pose_noise(t, Ms)
    assert n['scored'] > 0.9 * len(t)

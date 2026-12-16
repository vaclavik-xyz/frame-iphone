"""The synthetic phone: smoothed trajectories without kinks, IMU readings that integrate back."""
import numpy as np

from fip.geom import rodrigues
from fip.imu_synth import ImuModel, Trajectory


def test_from_poses_splits_at_a_held_flip_and_stays_smooth():
    rng = np.random.default_rng(0)
    t = np.arange(0, 6, 1 / 30)
    Ms = []
    for x in t:
        M = np.eye(4)
        M[:3, :3] = rodrigues([0.3 * np.sin(x), 0.2 * np.cos(0.7 * x), 0.0])
        M[:3, 3] = [0.02 * np.sin(1.3 * x), 1.1, -0.3]
        M[:3, 3] += rng.normal(0, 0.0005, 3)
        Ms.append(M)
    for i in range(90, 100):                              # the identity flipped for 10 results
        Ms[i] = Ms[i].copy()
        Ms[i][:3, :3] = Ms[i][:3, :3] @ np.diag([-1.0, -1.0, 1.0])
    Ms[40] = Ms[40].copy()
    Ms[40][:3, 3] += [0.1, 0, 0]                          # a single misfit
    trajs = Trajectory.from_poses(t, Ms)
    assert len(trajs) >= 2
    for tr in trajs:
        assert np.degrees(np.linalg.norm(tr.w, axis=1)).max() < 60
        assert np.linalg.norm(tr.a, axis=1).max() < 5


def test_imu_samples_integrate_back_to_the_trajectory():
    tr = Trajectory.synthetic(4.0, seed=4)
    m = ImuModel(rate_hz=200, clock_offset_s=0.0, clock_drift_ppm=0.0)
    ts = np.arange(1.0, 2.0, 1 / 200)
    rows = np.array([m.sample(tr, x, noisy=False) for x in ts])
    from fip import imu_frame as F
    R = F.world_device(tr.at(ts[0])[:3, :3])
    v = (tr.at(ts[0] + 1e-3)[:3, 3] - tr.at(ts[0] - 1e-3)[:3, 3]) / 2e-3
    p = tr.at(ts[0])[:3, 3].copy()
    for r in rows[:-1]:                                    # each sample: its interval's mean
        a = F.world_acc(R, r[7:10])
        p += v / 200 + 0.5 * a / 200 ** 2
        v += a / 200
        R = R @ rodrigues(r[1:4] / 200)
    T = tr.at(ts[-1])
    assert np.linalg.norm(p - T[:3, 3]) < 1e-3
    assert np.degrees(np.linalg.norm(np.linalg.svd(R - F.world_device(T[:3, :3]))[1])) < 0.5
    assert np.allclose(np.linalg.norm(rows[:, 4:7], axis=1), 1.0)

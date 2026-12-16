"""The camera + IMU error-state Kalman filter (fip/fusion.py) on synthetic motion."""
import numpy as np

from fip import imu_frame as F
from fip.fusion import ImuPoseFilter, _segments
from fip.geom import angle_deg, rodrigues
from fip.imu import ImuBuffer, fit_clock
from fip.imu_synth import ImuModel, Trajectory


def _buffer(traj, model, t0, t1, rate=100.0):
    b = ImuBuffer()
    # the phone clock is Frame time - offset (drift 0 here): an exact fit
    b.set_fit(fit_clock([int(10e9)], [model.phone_time(10.0)], [model.phone_time(10.0)], [int(10e9)]))
    rows = np.array([model.sample(traj, x) for x in np.arange(t0, t1, 1 / rate)])
    b.add(rows, 0)
    return b


def _err(A, B):
    return np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000, angle_deg(A[:3, :3], B[:3, :3])


def test_segments_cover_the_interval():
    ts = np.array([0.0, 0.01, 0.02, 0.03])
    seg = list(_segments(ts, 0.005, 0.025))
    assert [k for k, _ in seg] == [0, 1, 2]
    assert np.isclose(sum(d for _, d in seg), 0.02)
    assert list(_segments(np.array([0.1]), 0.0, 0.05)) == [(0, 0.05)]


def test_fused_pose_is_fresh_while_camera_only_lags():
    """Camera poses at 30 Hz ready 60 ms late; the fused pose at render time sits on the
    motion, the camera-only one behind it."""
    traj = Trajectory.synthetic(8.0, seed=3)
    model = ImuModel(rate_hz=100, gyro_noise_dps=0.1, gyro_bias_dps=0.3, acc_noise_g=0.005, acc_bias_g=0.005,
                     clock_offset_s=0.0, clock_drift_ppm=0.0, seed=2)
    rng = np.random.default_rng(0)
    imu = _buffer(traj, model, 0.0, 8.0)
    f = ImuPoseFilter(imu)
    cam = ImuPoseFilter(None)
    caps = np.arange(0.1, 7.9, 1 / 30)
    errs_f, errs_c = [], []
    k = 0
    for tr in np.arange(0.5, 7.8, 1 / 90):
        while k < len(caps) and caps[k] + 0.06 <= tr:
            M = traj.at(caps[k]).copy()
            M[:3, 3] += rng.normal(0, 0.0005, 3)
            M[:3, :3] = rodrigues(rng.normal(0, np.radians(0.5), 3)) @ M[:3, :3]
            f.update(caps[k], M)
            cam.update(caps[k], M)
            k += 1
        # the IMU buffer holds the future too; the filter only reads up to its newest
        # sample at or before the render time, as live
        T = traj.at(tr)
        if tr > 2.0:
            errs_f.append(_err(f.predict(tr), T))
            errs_c.append(_err(cam.predict(tr), T))
    ef, ec = np.median(errs_f, axis=0), np.median(errs_c, axis=0)
    assert f.fused_now and f.stats['fused'] > 150
    assert ef[0] < 2.0 and ef[1] < 0.6, ef
    assert ec[0] > 2 * ef[0] and ec[1] > 2 * ef[1], (ec, ef)


def test_gyro_bias_is_estimated():
    traj = Trajectory.synthetic(12.0, seed=5)
    model = ImuModel(rate_hz=100, gyro_noise_dps=0.05, gyro_bias_dps=0.0, acc_noise_g=0.002, acc_bias_g=0.0,
                     clock_offset_s=0.0, clock_drift_ppm=0.0, seed=1)
    model.bg = np.radians([1.0, -0.8, 0.5])
    f = ImuPoseFilter(_buffer(traj, model, 0.0, 12.0))
    for t in np.arange(0.1, 11.9, 1 / 30):
        f.update(t, traj.at(t))
    assert np.degrees(np.abs(f.bg - model.bg)).max() < 0.15, np.degrees(f.bg)


def test_falls_back_to_camera_when_the_imu_stops_and_rejects_a_flip():
    traj = Trajectory.synthetic(6.0, seed=7)
    model = ImuModel(clock_offset_s=0.0, clock_drift_ppm=0.0)
    imu = _buffer(traj, model, 0.0, 3.0)              # samples end at 3 s
    f = ImuPoseFilter(imu, max_rejects=3)
    for t in np.arange(0.1, 2.5, 1 / 30):
        f.update(t, traj.at(t))
    assert f.predict(2.55) is not None and f.source == 'fused'
    flipped = traj.at(2.5).copy()
    flipped[:3, :3] = flipped[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
    f.update(2.5, flipped)
    assert f.stats['rejected'] == 1 and f.rejects == 1
    f.update(2.53, traj.at(2.53))
    assert f.rejects == 0
    M = f.predict(3.3)                                 # 0.3 s after the last sample
    assert f.source == 'camera' and M is not None
    for t in np.arange(2.56, 3.9, 1 / 30):
        f.update(t, traj.at(t))
    M = f.predict(3.95)                                # the switch's fade is over: the camera filter's pose
    assert f.source == 'camera' and np.allclose(M, f.camera.predict(3.95))


def test_device_frame_convention_in_the_filter():
    """The filter's rotation is world_from_device; it hands back world_from_screen."""
    R_ws = rodrigues([0.2, -0.4, 0.1])
    R_wd = F.world_device(R_ws)
    assert np.allclose(F.world_screen(R_wd), R_ws)


def _run_batched(head_blend, traj, model, stop_at=5.0):
    """Samples arrive in pairs 8 ms after the second was taken; camera poses at 30 Hz, 60 ms late."""
    imu = ImuBuffer()
    imu.set_fit(fit_clock([int(10e9)], [model.phone_time(10.0)], [model.phone_time(10.0)], [int(10e9)]))
    ts = np.arange(0.0, 6.0, 0.01)
    rows = np.array([model.sample(traj, x) for x in ts])
    f = ImuPoseFilter(imu, blend=0.0, head_blend=head_blend)
    caps = np.arange(0.1, stop_at, 1 / 30)
    k = i = 0
    out = []
    for tr in np.arange(1.0, stop_at + 0.12, 1 / 90):
        while i + 1 < len(ts) and ts[i + 1] + 0.008 <= min(tr, stop_at):
            imu.add(rows[i:i + 2], 0)
            i += 2
        while k < len(caps) and caps[k] + 0.06 <= tr:
            f.update(caps[k], traj.at(caps[k]))
            k += 1
        out.append(f.predict(tr + 0.02))
    return np.array([M[:3, 3] for M in out]), out[-1]


def test_head_fade_removes_steps_and_settles():
    traj = Trajectory.synthetic(6.0, seed=11, amp_m=0.06)
    model = lambda: ImuModel(rate_hz=100, acc_noise_g=0.02, clock_offset_s=0.0, clock_drift_ppm=0.0, seed=3)  # noqa: E731
    p0, M0 = _run_batched(0.0, traj, model())
    p1, M1 = _run_batched(0.1, traj, model())
    jerk = lambda p: np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=1)  # noqa: E731
    assert np.median(jerk(p1)) < 0.85 * np.median(jerk(p0))
    # no new samples or poses for the last 0.12 s: the fade is over, both draw the same pose
    assert np.allclose(M0, M1, atol=1e-9)

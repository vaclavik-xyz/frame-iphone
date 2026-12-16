"""The IMU calibration recovers a known time offset and the frame conventions (synthetic)."""
import numpy as np

from fip import imu_frame as F
from fip.geom import rodrigues
from fip.imu_calib import calibrate
from fip.imu_synth import ImuModel, Trajectory


def _data(shift_s, S_true=F.SCREEN_FROM_DEVICE, seed=0):
    tr = Trajectory.synthetic(20.0, seed=seed, amp_m=0.05, amp_deg=30.0)
    m = ImuModel(rate_hz=100, clock_offset_s=0.0, clock_drift_ppm=0.0, seed=seed)
    imu_t = np.arange(0.5, 19.5, 0.01)
    rows = np.array([m.sample(tr, x) for x in imu_t])[:, 1:]
    if S_true is not F.SCREEN_FROM_DEVICE:              # a phone whose IMU sits turned
        Q = S_true.T @ F.SCREEN_FROM_DEVICE             # device_true <- device_conv
        rows[:, 0:3] = rows[:, 0:3] @ Q.T
        rows[:, 3:6] = rows[:, 3:6] @ Q.T
        rows[:, 6:9] = rows[:, 6:9] @ Q.T
    rng = np.random.default_rng(seed)
    cam_t = np.arange(1.0, 19.0, 1 / 30)
    Ms = []
    for x in cam_t:
        M = tr.at(x)
        M[:3, 3] += rng.normal(0, 0.0007, 3)
        M[:3, :3] = rodrigues(rng.normal(0, np.radians(0.7), 3)) @ M[:3, :3]
        Ms.append(M)
    # the IMU's times as the Frame has them are late by shift_s: calibration should say -shift
    return cam_t, Ms, imu_t + shift_s, rows


def test_recovers_time_offset_frames_gravity_and_acc_sign():
    r = calibrate(*_data(0.012))
    assert abs(r['imu_shift_ms'] + 12.0) < 3.0, r
    assert r['frames_angle_deg'] < 2.0
    assert r['gravity_angle_deg'] < 2.0
    assert abs(r['acc_slope'] - F.ACC_SIGN) < 0.3 and abs(r['acc_corr']) > 0.8


def test_flags_a_turned_device_frame():
    S_true = F.SCREEN_FROM_DEVICE @ rodrigues([0, 0, np.pi])   # device x and y the other way
    r = calibrate(*_data(0.0, S_true=S_true, seed=1))
    assert abs(r['frames_angle_deg'] - 180.0) < 3.0
    assert np.allclose(np.array(r['screen_from_device']), S_true, atol=0.05)

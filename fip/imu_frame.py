"""The phone's IMU frame against the tracked screen and the world: the one place for it.

Frames:
- **device** (CoreMotion): x to the right of the screen, y up along the long side (towards
  the Dynamic Island), z out of the screen. Rotation rate, gravity and user acceleration
  arrive in it.
- **screen** (``fip.pose``, the tracker's world poses M = world_from_screen): +x along the
  long side towards the island, +y along the short side, +z out of the screen
  (fip/display.py). So screen x = device y, screen z = device z, screen y = z × x = device -x.
- **world**: SteamVR's standing universe, +y up.
- **CoreMotion reference** (the attitude quaternion's, xArbitraryCorrectedZVertical): z up,
  x arbitrary. Nothing here relies on its yaw.

Conventions taken from Apple's documentation and **not verified on this phone** (the
calibration in ``fip.imu_calib`` measures each of them from a take; docs/imu.md):
- the rotation rate is right-handed about the device axes;
- gravity is the direction of the earth's pull in g: (0, 0, -1) with the phone face-up;
- the accelerometer reads -1 g on z face-up at rest, i.e. minus the specific force, so the
  user acceleration (total minus gravity) is minus the physical acceleration in g:
  a_world = ACC_SIGN * G0 * R_world_device @ user_acceleration with ACC_SIGN = -1.
"""
from __future__ import annotations

import numpy as np

G0 = 9.80665
ACC_SIGN = -1.0
WORLD_UP = np.array([0.0, 1.0, 0.0])

# columns: the device axes in the screen frame (screen_from_device)
SCREEN_FROM_DEVICE = np.array([[0.0, 1.0, 0.0],
                               [-1.0, 0.0, 0.0],
                               [0.0, 0.0, 1.0]])


def world_device(R_world_screen: np.ndarray, screen_from_device: np.ndarray = SCREEN_FROM_DEVICE) -> np.ndarray:
    """world_from_device from a tracked world_from_screen rotation."""
    return R_world_screen @ screen_from_device


def world_screen(R_world_device: np.ndarray, screen_from_device: np.ndarray = SCREEN_FROM_DEVICE) -> np.ndarray:
    """world_from_screen (the tracker's convention) from world_from_device."""
    return R_world_device @ screen_from_device.T


def world_acc(R_world_device: np.ndarray, user_acc_g, acc_sign: float = ACC_SIGN) -> np.ndarray:
    """Physical acceleration in the world (m/s^2) from CoreMotion's user acceleration (g)."""
    return acc_sign * G0 * (R_world_device @ np.asarray(user_acc_g, float))


def user_acc(R_world_device: np.ndarray, a_world, acc_sign: float = ACC_SIGN) -> np.ndarray:
    """The inverse of world_acc: what CoreMotion reports (g, device frame) for a world acceleration."""
    return (R_world_device.T @ np.asarray(a_world, float)) / (acc_sign * G0)


def gravity_device(R_world_device: np.ndarray) -> np.ndarray:
    """CoreMotion's gravity (g, device frame): the world's down."""
    return R_world_device.T @ -WORLD_UP


# CoreMotion's reference frame (z up) from the world (y up), with an arbitrary yaw of 0
REF_FROM_WORLD = np.array([[1.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0],
                           [0.0, 1.0, 0.0]])


def quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w) of a rotation matrix, w >= 0."""
    m = R
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = np.copysign(x, m[2, 1] - m[1, 2])
    y = np.copysign(y, m[0, 2] - m[2, 0])
    z = np.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_matrix(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def attitude_quat(R_world_device: np.ndarray) -> np.ndarray:
    """The attitude quaternion as CoreMotion would report it: reference_from_device."""
    return quat_xyzw(REF_FROM_WORLD @ R_world_device)

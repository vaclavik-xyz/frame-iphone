"""Small rotation helpers (no SciPy on the headset)."""
from __future__ import annotations

import numpy as np


def rodrigues(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def log_rot(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    if a > np.pi - 1e-6:
        # near 180 degrees: axis from the diagonal
        d = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(d))
        axis = R[:, i] + np.eye(3)[:, i]
        return axis / np.linalg.norm(axis) * a
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * a / (2 * np.sin(a))


def interp_pose(A: np.ndarray, B: np.ndarray, a: float) -> np.ndarray:
    """Between two 4x4 rigid transforms: rotation along the geodesic, translation linear."""
    M = np.eye(4)
    M[:3, :3] = A[:3, :3] @ rodrigues(a * log_rot(A[:3, :3].T @ B[:3, :3]))
    M[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
    return M


def angle_deg(A: np.ndarray, B: np.ndarray) -> float:
    """Angle between two rotations, degrees."""
    return float(np.degrees(np.linalg.norm(log_rot(A.T @ B))))

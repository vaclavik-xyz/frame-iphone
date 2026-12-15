"""Tracker pose noise without ground truth.

The tracker's raw poses scatter around the phone's real motion. A non-causal Gaussian
average of the neighbouring raw poses (sigma 50 ms by default) stands in for the motion;
what a pose differs from it is noise (plus whatever motion is faster than sigma). Used by
tools/filter_sim.py (the smoothed poses as the drawn overlay's reference) and
tools/edge_stats.py (the detection's own noise).
"""
from __future__ import annotations

import numpy as np

from .pose import DEFAULT_SIZE, model_corners


def corners_of(M: np.ndarray, size=DEFAULT_SIZE) -> np.ndarray:
    """The model's corners (4, 3) in the frame M maps to."""
    return model_corners(size) @ M[:3, :3].T + M[:3, 3]


def gaussian_average(t: np.ndarray, C: np.ndarray, x: float, sigma: float, exclude: int | None = None,
                     linear: bool = False, reach: float = 2.0):
    """Gaussian-weighted average of C (N, ...) at time x over the samples within reach sigma,
    or None where they are too sparse: fewer than 4, or none on one side beyond sigma.
    exclude: an index left out (a pose's own residual is measured against its neighbours).
    linear: a Gaussian-weighted straight-line fit through the samples, read at x, instead of
    their mean: unbiased under steady motion when the samples are not symmetric about x
    (a pose missing on one side moves the plain average by speed x the imbalance)."""
    lo, hi = np.searchsorted(t, [x - reach * sigma, x + reach * sigma])
    idx = np.arange(lo, hi)
    if exclude is not None:
        idx = idx[idx != exclude]
    if len(idx) < 4 or t[idx[0]] > x - sigma or t[idx[-1]] < x + sigma:
        return None
    w = np.exp(-0.5 * ((t[idx] - x) / sigma) ** 2)
    if not linear:
        return np.tensordot(w, C[idx], axes=1) / w.sum()
    dt = t[idx] - x
    A = np.stack([np.ones_like(dt), dt], axis=1) * np.sqrt(w)[:, None]
    Y = C[idx].reshape(len(idx), -1) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return coef[0].reshape(C.shape[1:])


def _normal(C: np.ndarray) -> np.ndarray:
    """Unit normal of a (4, 3) corner quad (the diagonals' cross product)."""
    n = np.cross(C[2] - C[0], C[3] - C[1])
    return n / max(np.linalg.norm(n), 1e-12)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    # a pose's normal may be the smoothed one turned over (orientation flip): the tilt is the
    # smaller angle between the two lines
    return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), 0.0, 1.0))))


def _pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def pose_noise(t_s, worlds, sigma: float = 0.05, max_step_s: float = 0.1, size=DEFAULT_SIZE) -> dict:
    """Noise of raw poses (times in s, 4x4 world matrices) without labels.

    - residual_mm: mean corner distance of each pose from the Gaussian-weighted average
      (a local straight-line fit, see gaussian_average) of its neighbours (itself left
      out), median / p90;
    - tilt_deg: angle between each pose's normal and the averaged corners' normal;
    - step_deg: normal-angle change between consecutive poses at most max_step_s apart.
    """
    order = np.argsort(t_s)
    t = np.asarray(t_s, float)[order]
    Ms = [worlds[i] for i in order]
    C = np.array([corners_of(M, size) for M in Ms]) if Ms else np.zeros((0, 4, 3))
    res, tilt, step = [], [], []
    for i in range(len(t)):
        # reach 3 sigma: at 15 sets a second (the recordings) 2 sigma holds only two neighbours
        S = gaussian_average(t, C, t[i], sigma, exclude=i, linear=True, reach=3.0)
        if S is not None:
            res.append(float(np.linalg.norm(C[i] - S, axis=1).mean() * 1000))
            tilt.append(_angle_deg(_normal(C[i]), _normal(S)))
        if i and t[i] - t[i - 1] <= max_step_s:
            step.append(_angle_deg(Ms[i][:3, 2], Ms[i - 1][:3, 2]))
    return {
        'poses': len(t), 'scored': len(res),
        'residual_mm': {'median': _pct(res, 50), 'p90': _pct(res, 90)},
        'tilt_deg': {'median': _pct(tilt, 50), 'p90': _pct(tilt, 90)},
        'step_deg': {'median': _pct(step, 50), 'p90': _pct(step, 90), 'n': len(step)},
    }

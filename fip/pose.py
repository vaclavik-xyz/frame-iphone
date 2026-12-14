"""The screen's 6DoF pose from its corners in one or more cameras.

Model: the lit outline is a rectangle of ``size`` (long, short) metres. Phone frame: origin
at the rectangle's centre, +x along the long side, +y along the short side, +z = x × y, the
normal on the side the cameras see. A rectangle has a two-fold ambiguity left after that
(turning it 180° about z gives the same outline); which end is the top is decided outside
this module (fip.tracker).

The joint fit is adapted from phone-screen's ``solve.fit`` (MIT, Copyright (c) 2026
MrDarkMoon; THIRD_PARTY.md): Gauss-Newton over the angle between each observed ray and
the direction to its model corner, every camera at once, each ray from its own camera
centre, optionally with the rectangle's scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera
from .geom import rodrigues

DEFAULT_SIZE = (0.162, 0.078)   # m: the bright outline measured in session 2 (docs/measurements.md)
RAY_SIGMA = 0.0015              # rad, about half a side-camera pixel


def model_corners(size=DEFAULT_SIZE) -> np.ndarray:
    L, S = size
    # Clockwise seen from +z (the side facing the camera), side 0-1 long. A camera looking
    # at the +z face sees them in the order fip.detect.clockwise gives (tests/test_pose.py).
    return np.array([[-L / 2, S / 2, 0], [L / 2, S / 2, 0], [L / 2, -S / 2, 0], [-L / 2, -S / 2, 0]])


@dataclass
class Pose:
    R: np.ndarray          # phone axes in the head frame (columns)
    t: np.ndarray          # centre, head frame, m
    scale: float = 1.0     # fitted size / model size
    rms_rad: float = 0.0   # corner ray misfit
    ncams: int = 0

    def corners(self, size=DEFAULT_SIZE) -> np.ndarray:
        return (self.scale * model_corners(size)) @ self.R.T + self.t

    def flipped(self) -> 'Pose':
        """The same outline turned 180° about its normal (the other end on top)."""
        return Pose(self.R @ np.diag([-1.0, -1.0, 1.0]), self.t.copy(), self.scale, self.rms_rad, self.ncams)


def _tangent(u):
    a = np.where(np.abs(u[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    return np.stack([e1, e2], axis=1)


def fit(points, rays, origins, R0, t0, scale=1.0, fit_scale=False, iters=12, huber_k: float | None = None):
    """points (N,3) model corners; rays (N,3) unit, head frame; origins (N,3) camera centres.
    When huber_k is set (in units of RAY_SIGMA, e.g. 2.5 for stereo), uses IRLS Huber weights
    per corner so 1-2 finger-occluded corners do not drag the 3D pose or inflate rms_rad.
    Returns (R, t, scale, rms rad)."""
    T = _tangent(rays)
    R, t, s = R0.copy(), np.asarray(t0, float).copy(), float(scale)
    n_par = 7 if fit_scale else 6

    def residual(R, t, s):
        p = (s * points) @ R.T + t - origins
        v = p / np.linalg.norm(p, axis=1, keepdims=True)
        return np.einsum('nij,nj->ni', T, v).ravel() / RAY_SIGMA

    def corner_weights(r):
        if huber_k is None:
            return None
        mag = np.linalg.norm(r.reshape(-1, 2), axis=1)
        w = np.where(mag > huber_k, huber_k / np.maximum(mag, 1e-12), 1.0)
        return np.repeat(w, 2)

    def residual_and_jac(R, t, s):
        q = (s * points) @ R.T
        p = q + t - origins
        inv_n = 1.0 / np.linalg.norm(p, axis=1, keepdims=True)
        v = p * inv_n
        r = np.einsum('nij,nj->ni', T, v).ravel() / RAY_SIGMA
        # Analytic Jacobian: dv/dp = (I - v v^T) / ||p||, T_k . (I - v v^T) = T_k - (T_k . v) v
        # Let G_nk = (T_nk - (T_nk . v_n) v_n) / (||p_n|| * RAY_SIGMA), shape (N, 2, 3)
        tv = np.einsum('nij,nj->ni', T, v)                                  # (N, 2)
        G = (T - tv[:, :, None] * v[:, None, :]) * (inv_n[:, None, :] / RAY_SIGMA)
        J = np.empty((r.size, n_par), dtype=np.float64)
        # Translation: dp/dt = I -> d(r_nk)/dt = G_nk
        J[:, 3:6] = G.reshape(-1, 3)
        # Rotation (left-multiplied rodrigues(d) @ R): dp/dd = -[q]_x -> G_nk . (d x q) = (q x G_nk) . d
        J[:, :3] = np.cross(q[:, None, :], G).reshape(-1, 3)
        if fit_scale:
            # Scale: dp/ds = points @ R.T = q / s
            pr = points @ R.T
            J[:, 6] = np.einsum('nij,nj->ni', G, pr).ravel()
        return r, J

    for _ in range(iters):
        r0, J = residual_and_jac(R, t, s)
        w = corner_weights(r0)
        if w is not None:
            sw = np.sqrt(w)
            step = np.linalg.lstsq(J * sw[:, None], -(r0 * sw), rcond=None)[0]
        else:
            step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        R = rodrigues(step[:3]) @ R
        t = t + step[3:6]
        if fit_scale:
            s = float(np.clip(s + step[6], 0.5, 2.0))
        if np.linalg.norm(step[:6]) < 1e-8:
            break
    r, _ = residual_and_jac(R, t, s)
    if huber_k is not None and len(points) >= 6:
        mag = np.linalg.norm(r.reshape(-1, 2), axis=1)
        worst = int(np.argmax(mag))
        if mag[worst] > 3.0:
            keep = np.arange(len(points)) != worst
            return fit(points[keep], rays[keep], origins[keep], R, t, scale=s, fit_scale=fit_scale, iters=6, huber_k=None)
    rms = np.sqrt(np.mean(r ** 2)) * RAY_SIGMA
    return R, t, s, float(rms)


def _kabsch(A, B):
    """R, t with R A_i + t ≈ B_i."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _triangulate(o1, d1, o2, d2):
    w = o1 - o2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None, np.inf
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    if s <= 0 or t <= 0:
        return None, np.inf
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def stereo_pose(camA: Camera, cornersA: np.ndarray, camB: Camera, cornersB: np.ndarray,
                size=DEFAULT_SIZE, fit_scale=True):
    """Pose from the same quad seen in two cameras, or None. Corners clockwise (fip.detect)."""
    raysA, raysB = camA.rays(cornersA), camB.rays(cornersB)
    best = None
    for shift in range(4):                     # which corner in B is A's corner 0
        X, misses = [], []
        for i in range(4):
            p, miss = _triangulate(camA.origin, raysA[i], camB.origin, raysB[(i + shift) % 4])
            if p is None:
                break
            X.append(p)
            misses.append(miss)
        if len(X) < 4:
            continue
        m = float(np.mean(sorted(misses)[:3]))
        if best is None or m < best[0]:
            best = (m, shift, np.array(X))
    if best is None:
        return None
    _, shift, X = best
    model = model_corners(size)
    cand = []
    for start in range(4):                     # which detected corner is model corner 0
        Xs = np.roll(X, -start, axis=0)
        sides = np.linalg.norm(Xs - np.roll(Xs, -1, axis=0), axis=1)
        if sides[0] + sides[2] < sides[1] + sides[3]:
            continue                           # model side 0-1 is a long side
        R, t = _kabsch(model, Xs)
        if R[:, 2] @ (np.mean([camA.origin, camB.origin], axis=0) - t) <= 0:
            continue                           # normal must face the cameras
        pts = np.concatenate([model, model])
        rays = np.concatenate([np.roll(raysA, -start, axis=0), np.roll(np.roll(raysB, -shift, axis=0), -start, axis=0)])
        org = np.concatenate([np.repeat(camA.origin[None], 4, 0), np.repeat(camB.origin[None], 4, 0)])
        s0 = float(np.mean(np.linalg.norm(Xs - np.roll(Xs, -1, axis=0), axis=1)) /
                   np.mean(np.linalg.norm(model - np.roll(model, -1, axis=0), axis=1)))
        Rf, tf, sf, rms = fit(pts, rays, org, R, t, scale=s0, fit_scale=fit_scale, huber_k=2.5)
        # The other valid start is the same rectangle rotated 180 deg about its normal
        # (resolved later by PhoneTracker via Pose.flipped()), so one fit suffices.
        return Pose(Rf, tf, sf, rms, 2)
    return None


def mono_poses(cam: Camera, corners: np.ndarray, size=DEFAULT_SIZE, scale=1.0) -> list[Pose]:
    """Poses from one camera with a known size (IPPE on a virtual pinhole), best fit first.
    A planar target seen by one camera has a second, tilted solution that can fit almost as
    well; both are returned so the caller can pick by its prediction."""
    rays = cam.rays(corners)
    z = rays.mean(axis=0)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    B = np.stack([x, np.cross(z, x), z])         # rows: virtual camera axes in the head frame
    local = rays @ B.T
    if (local[:, 2] <= 0.05).any():
        return []
    img = (local[:, :2] / local[:, 2:3]).astype(np.float64)
    model = scale * model_corners(size)
    out = []
    for start in range(4):
        im = np.roll(img, -start, axis=0)
        sides = np.linalg.norm(im - np.roll(im, -1, axis=0), axis=1)
        if sides[0] + sides[2] < sides[1] + sides[3]:
            continue
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(model, im, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        for rv, tv in zip(rvecs, tvecs):
            Rl, _ = cv2.Rodrigues(rv)
            R = B.T @ Rl
            t = B.T @ tv.ravel() + cam.origin
            if R[:, 2] @ (cam.origin - t) <= 0:
                continue
            Rf, tf, _, rms = fit(model, np.roll(rays, -start, axis=0), np.repeat(cam.origin[None], 4, 0), R, t)
            out.append(Pose(Rf, tf, scale, rms, 1))
    # the two corner starts give each IPPE tilt twice (once per end on top): keep the best
    # pose per distinct normal, so a caller taking the first two gets both tilts
    out.sort(key=lambda p: p.rms_rad)
    kept: list[Pose] = []
    for p in out:
        if all(p.R[:, 2] @ q.R[:, 2] < np.cos(np.radians(2.0)) for q in kept):
            kept.append(p)
    return kept

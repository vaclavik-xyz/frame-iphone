"""A procedural articulated hand made of tapered capsules, and grasps of the phone.

Why procedural: MANO (the usual parametric hand) is for non-commercial research only and
needs a registration; this hand has no third-party data. It is a kinematic skeleton
(adult proportions, scaled 0.82-1.18) whose bones are tapered capsules joined by a smooth
union in the renderer: palm, four fingers with three phalanges each, a thumb with a
two-angle base joint, and a forearm (bare or in a sleeve). Pose diversity, not
photorealism, is the aim (docs/network.md, "Synthetic renderer").

Hand frame (the canonical hand is a LEFT hand): origin at the wrist, +x towards the
fingers, +y towards the thumb, +z out of the palm. That frame is right-handed for a left
hand; a right hand is the same points mirrored in y.

Grasps place the hand in the phone's frame (fip.synth.phone) and fit the joint angles by
a vectorised random/grid search: fingertips and the thumb tip towards targets (the
screen, the phone's sides or back), the capsules kept out of the phone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import phone as ph

SKIN, SLEEVE = 0, 1

# per finger (index, middle, ring, little): MCP (x, y) in the hand frame, phalanx
# lengths, radius at the base of the proximal phalanx (m, before scaling)
_MCP = np.array([[0.088, 0.024], [0.092, 0.005], [0.087, -0.013], [0.079, -0.029]])
_PHAL = np.array([[0.040, 0.024, 0.020], [0.045, 0.028, 0.021], [0.042, 0.027, 0.021], [0.033, 0.019, 0.018]])
_FR = np.array([0.0095, 0.0098, 0.0090, 0.0080])
_THUMB_CMC = np.array([0.022, 0.024, 0.006])
_THUMB_LEN = np.array([0.044, 0.032, 0.027])
_THUMB_R = 0.0110


def rot(axis, ang) -> np.ndarray:
    """Rotation matrices (..., 3, 3) about unit axes (..., 3) by angles (...)."""
    axis = np.asarray(axis, float)
    ang = np.asarray(ang, float)
    k = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    K = np.zeros(k.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = np.sin(ang)[..., None, None], np.cos(ang)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


@dataclass
class HandShape:
    scale: float = 1.0
    thick: float = 1.0            # finger radius factor
    lengths: np.ndarray = field(default_factory=lambda: np.ones(4))   # per-finger length factor
    forearm_r: float = 0.030
    sleeve_from: float = 0.08     # m from the wrist; > forearm length: no sleeve
    sleeve_pad: float = 0.006     # sleeve radius over the arm
    forearm_len: float = 0.26

    @staticmethod
    def sample(rng: np.random.Generator) -> 'HandShape':
        return HandShape(scale=float(rng.uniform(0.82, 1.18)), thick=float(rng.uniform(0.85, 1.2)),
                         lengths=rng.uniform(0.94, 1.06, 4), forearm_r=float(rng.uniform(0.024, 0.034)),
                         sleeve_from=float(rng.uniform(0.0, 0.3) if rng.random() < 0.6 else 1.0),
                         sleeve_pad=float(rng.uniform(0.003, 0.02)), forearm_len=float(rng.uniform(0.22, 0.30)))


@dataclass
class HandPose:
    """Joint angles (radians). fingers (4, 4): abduction, MCP, PIP, DIP flexion; thumb
    (5,): base direction in the palm plane, its lift out of the palm, roll, MCP, IP;
    wrist (2,): flexion, deviation (they bend the forearm, not the hand)."""
    fingers: np.ndarray
    thumb: np.ndarray
    wrist: np.ndarray = field(default_factory=lambda: np.zeros(2))


@dataclass
class Capsules:
    """Tapered capsules: segment a -> b, radius ra at a, rb at b, material, hand index."""
    a: np.ndarray
    b: np.ndarray
    ra: np.ndarray
    rb: np.ndarray
    mat: np.ndarray
    group: np.ndarray

    @staticmethod
    def empty() -> 'Capsules':
        z = np.zeros((0, 3))
        return Capsules(z, z, np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0, int))

    def __len__(self):
        return len(self.ra)

    def concat(self, o: 'Capsules') -> 'Capsules':
        return Capsules(np.vstack([self.a, o.a]), np.vstack([self.b, o.b]), np.concatenate([self.ra, o.ra]),
                        np.concatenate([self.rb, o.rb]), np.concatenate([self.mat, o.mat]),
                        np.concatenate([self.group, o.group]))

    def transformed(self, T: np.ndarray) -> 'Capsules':
        R, t = T[:3, :3], T[:3, 3]
        return Capsules(self.a @ R.T + t, self.b @ R.T + t, self.ra, self.rb, self.mat, self.group)


def finger_joints(shape: HandShape, fingers: np.ndarray) -> np.ndarray:
    """Joint positions (..., 4 fingers, 4 points: MCP, PIP, DIP, tip) in the hand frame
    for angles (..., 4, 4)."""
    f = np.asarray(fingers, float)
    s = shape.scale
    abd, a1, a2, a3 = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    d = np.stack([np.cos(abd), np.sin(abd), np.zeros_like(abd)], -1)
    k = np.stack([np.sin(abd), -np.cos(abd), np.zeros_like(abd)], -1)    # d x z: bends d towards +z
    L = _PHAL * shape.lengths[:, None] * s
    m = np.concatenate([_MCP * s, np.zeros((4, 1))], -1)
    m = np.broadcast_to(m, d.shape).copy()
    out = [m]
    p = m
    ang = np.zeros_like(a1)
    for j, a in enumerate((a1, a2, a3)):
        ang = ang + a
        dj = d * np.cos(ang)[..., None] + np.cross(k, d) * np.sin(ang)[..., None]
        p = p + dj * L[:, j][:, None]
        out.append(p)
    return np.stack(out, -2)


def thumb_joints(shape: HandShape, thumb: np.ndarray) -> np.ndarray:
    """(..., 4, 3): CMC, MCP, IP, tip for thumb angles (..., 5)."""
    t = np.asarray(thumb, float)
    s = shape.scale
    az, el, roll, a1, a2 = (t[..., i] for i in range(5))
    d0 = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], -1)
    # the thumb flexes across the palm (towards -y, the little finger's side, and the palm's
    # +z); roll turns that bending direction about the thumb's own axis
    ref = np.broadcast_to(np.array([0.0, -1.0, 0.5]), d0.shape)
    b0 = ref - d0 * (ref * d0).sum(-1, keepdims=True)
    b0 /= np.linalg.norm(b0, axis=-1, keepdims=True)
    k0 = np.cross(d0, b0)
    k = (rot(d0, roll) @ k0[..., None])[..., 0]
    c = np.broadcast_to(_THUMB_CMC * s, d0.shape)
    L = _THUMB_LEN * s
    p1 = c + d0 * L[0]
    d1 = (rot(k, a1) @ d0[..., None])[..., 0]
    p2 = p1 + d1 * L[1]
    d2 = (rot(k, a1 + a2) @ d0[..., None])[..., 0]
    p3 = p2 + d2 * L[2]
    return np.stack([c, p1, p2, p3], -2)


def hand_capsules(shape: HandShape, pose: HandPose, right: bool, group: int = 0) -> Capsules:
    """The hand's capsules in its own frame (mirrored in y for a right hand)."""
    s, th = shape.scale, shape.thick
    A, B, RA, RB, M = [], [], [], [], []

    def cap(a, b, ra, rb, mat=SKIN):
        A.append(np.asarray(a, float))
        B.append(np.asarray(b, float))
        RA.append(ra)
        RB.append(rb)
        M.append(mat)

    fj = finger_joints(shape, pose.fingers)
    # palm: wrist to each knuckle, and across the knuckles
    for i in range(4):
        y0 = np.clip(_MCP[i, 1] * 0.55, -0.014, 0.014) * s
        r = (0.0125 if i < 2 else 0.0110) * s * th
        cap([0.012 * s, y0, 0.0], fj[i, 0] - np.array([0.006 * s, 0, 0]), r, r * 0.9)
    cap(fj[0, 0], fj[3, 0], 0.0095 * s * th, 0.0085 * s * th)
    for i in range(4):
        r0 = _FR[i] * s * th
        rs = (r0, r0 * 0.92, r0 * 0.82, r0 * 0.72)
        for j in range(3):
            cap(fj[i, j], fj[i, j + 1], rs[j], rs[j + 1])
    tj = thumb_joints(shape, pose.thumb)
    rt = _THUMB_R * s * th
    cap([0.012 * s, 0.010 * s, 0.002], tj[0], 0.0140 * s * th, rt * 1.05)     # thenar
    cap(tj[0], tj[1], rt * 1.05, rt * 0.95)
    cap(tj[1], tj[2], rt * 0.95, rt * 0.85)
    cap(tj[2], tj[3], rt * 0.85, rt * 0.72)
    # forearm along -x, bent at the wrist
    fd = rot(np.array([0.0, 1.0, 0.0]), pose.wrist[0]) @ rot(np.array([0.0, 0.0, 1.0]), pose.wrist[1]) @ np.array([-1.0, 0, 0])
    rw = 0.85 * shape.forearm_r * s
    re = 1.25 * shape.forearm_r * s
    L = shape.forearm_len
    sf = min(shape.sleeve_from, L)
    if sf > 0.01:
        cap([0.006 * s, 0, 0], fd * sf, rw, rw + (re - rw) * sf / L)
    if sf < L - 0.01:
        pad = shape.sleeve_pad
        cap(fd * sf, fd * L, rw + (re - rw) * sf / L + pad, re + pad, SLEEVE)
    a, b = np.array(A), np.array(B)
    if right:
        a[:, 1] *= -1
        b[:, 1] *= -1
    n = len(RA)
    return Capsules(a, b, np.array(RA), np.array(RB), np.array(M, int), np.full(n, group, int))


def tips(shape: HandShape, pose: HandPose, right: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fingertip centres (4, 3) and the thumb tip (3,), hand frame."""
    f = finger_joints(shape, pose.fingers)[:, 3]
    t = thumb_joints(shape, pose.thumb)[3]
    if right:
        f = f * np.array([1, -1, 1])
        t = t * np.array([1, -1, 1])
    return f, t


def frame(x_dir, z_dir, origin) -> np.ndarray:
    """4x4 with +x along x_dir and +z as close to z_dir as allowed (right-handed)."""
    x = np.asarray(x_dir, float)
    x = x / np.linalg.norm(x)
    z = np.asarray(z_dir, float) - x * (np.dot(z_dir, x))
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, origin
    return T


# ---- fitting joint angles to targets, out of the phone

def _seg_points(p: np.ndarray, n: int = 3) -> np.ndarray:
    """Points along a chain of joints (..., J, 3): n per segment."""
    a, b = p[..., :-1, :], p[..., 1:, :]
    t = (np.arange(n) + 0.5) / n
    return (a[..., None, :] * (1 - t)[:, None] + b[..., None, :] * t[:, None]).reshape(p.shape[:-2] + (-1, 3))


def finger_radii(shape: HandShape, i: int, n: int = 3) -> np.ndarray:
    """Radii at _seg_points' points (n per phalanx) of finger i (hand_capsules' taper)."""
    r0 = _FR[i] * shape.scale * shape.thick
    rs = np.array([r0, r0 * 0.92, r0 * 0.82, r0 * 0.72])
    t = (np.arange(n) + 0.5) / n
    return np.concatenate([rs[j] * (1 - t) + rs[j + 1] * t for j in range(3)])


def thumb_radii(shape: HandShape, n: int = 3) -> np.ndarray:
    rt = _THUMB_R * shape.scale * shape.thick
    rs = np.array([rt * 1.05, rt * 0.95, rt * 0.85, rt * 0.72])
    t = (np.arange(n) + 0.5) / n
    return np.concatenate([rs[j] * (1 - t) + rs[j + 1] * t for j in range(3)])


def _penetration(points_phone: np.ndarray, radius) -> np.ndarray:
    """How deep the deepest of the spheres of radius at the points (..., P, 3) sinks into
    the phone (m)."""
    d = ph.phone_sdf(points_phone) - radius
    return np.maximum(-d, 0.0).max(-1)


def cem(cost_fn, lo, hi, rng, n=400, elite=24, iters=5):
    """Cross-entropy search for the parameters (within lo..hi) of least cost_fn (vectorised:
    (N, P) -> (N,)). Returns (best parameters, its cost)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x = rng.uniform(lo, hi, (n, lo.size))
    best, bc = None, np.inf
    for _ in range(iters):
        c = cost_fn(x)
        k = np.argsort(c)[:elite]
        if c[k[0]] < bc:
            best, bc = x[k[0]].copy(), float(c[k[0]])
        mu, sd = x[k].mean(0), x[k].std(0) + 0.01
        x = np.clip(mu + rng.normal(size=(n, lo.size)) * sd, lo, hi)
    return best, bc


def _finger_world(shape, T, right, i, x, abd):
    ang = np.zeros((len(x), 4, 4))
    ang[:, i] = np.stack([np.full(len(x), abd), x[:, 0], x[:, 1], 0.65 * x[:, 1]], -1)
    j = finger_joints(shape, ang)[:, i]
    if right:
        j = j * np.array([1, -1, 1])
    return j @ T[:3, :3].T + T[:3, 3]


def fit_finger(shape, T, right, i, target, rng, mcp=(-0.3, 1.6), pip=(0.0, 1.9), abd=0.0, keep_out=True, n=None):
    """(abd, mcp, pip, dip) of finger i for its tip to reach target (phone frame), and the
    miss (m). T: phone_from_hand."""
    r = finger_radii(shape, i)

    def cost(x):
        jp = _finger_world(shape, T, right, i, x, abd)
        c = np.linalg.norm(jp[:, 3] - target, axis=-1)
        if keep_out:
            c = c + 4.0 * _penetration(_seg_points(jp), r)
        return c

    x, _ = cem(cost, (mcp[0], pip[0]), (mcp[1], pip[1]), rng, n=160, elite=16, iters=4)
    jp = _finger_world(shape, T, right, i, x[None], abd)
    return np.array([abd, x[0], x[1], 0.65 * x[1]]), float(np.linalg.norm(jp[0, 3] - target))


THUMB_LO = (0.0, -0.3, -1.0, -0.2, -0.3)
THUMB_HI = (1.5, 1.4, 1.0, 1.2, 1.4)


def thumb_world(shape, T, right, th):
    j = thumb_joints(shape, th)
    if right:
        j = j * np.array([1, -1, 1])
    return j @ T[:3, :3].T + T[:3, 3]


def fit_thumb(shape, T, right, target, rng, keep_out=True, n=None):
    """Thumb angles (5,) for its tip to reach target (phone frame), and the miss."""
    r = thumb_radii(shape)

    def cost(x):
        jp = thumb_world(shape, T, right, x)
        c = np.linalg.norm(jp[:, 3] - target, axis=-1)
        if keep_out:
            c = c + 4.0 * _penetration(_seg_points(jp), r)
        return c

    x, _ = cem(cost, THUMB_LO, THUMB_HI, rng, n=400, elite=24, iters=6)
    return x, float(np.linalg.norm(thumb_world(shape, T, right, x[None])[0, 3] - target))


def hand_penetration(caps: Capsules, signed: bool = False) -> float:
    """Deepest sinking (m) of any capsule into the phone (its axis points' distance minus
    its radius); caps in the phone frame. signed: the negated clearance instead of 0
    when nothing sinks in."""
    t = np.linspace(0, 1, 7)
    p = caps.a[:, None] * (1 - t)[:, None] + caps.b[:, None] * t[:, None]
    r = caps.ra[:, None] * (1 - t) + caps.rb[:, None] * t
    d = ph.phone_sdf(p) - r
    if not d.size:
        return -1.0 if signed else 0.0
    return float(-d.min()) if signed else float(max(0.0, -d.min()))

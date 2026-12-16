"""Sampling a synthetic scene: the phone's pose in the head frame, the hands holding or
covering it, an occluder, the display's content, materials and the camera's response.

Scenarios (SCENARIOS): ``one_hand`` (held in one hand, the thumb on or over the screen),
``two_hand`` (portrait typing: both hands cradle the long sides, both thumbs on the lower
half), ``landscape`` (both hands at the short ends, thumbs near them), ``pinch`` (held at
an edge between the thumb on the glass and the index finger on the back), ``point`` (a
pointing finger over the screen, the phone maybe held by the other hand), ``alone`` (no
hand). Any of them may be shown from the back (``back``): the phone turned so that the
cameras see its back and the plateau; such views have no screen label.

Everything here is numpy; fip.synth.render draws it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..camera import Camera
from . import content as ct
from . import hand as hd
from . import phone as ph

SCENARIOS = ('one_hand', 'two_hand', 'landscape', 'pinch', 'point', 'alone')
SCENARIO_P = (0.27, 0.22, 0.13, 0.13, 0.15, 0.10)
ELBOWS = (np.array([0.22, -0.50, 0.02]), np.array([-0.22, -0.50, 0.02]))   # head frame (+x right, +y up), sitting


@dataclass
class Look:
    """Materials and the camera's response (all random per scene)."""
    skin: float = 0.55            # IR albedo of skin
    sleeve: float = 0.3
    back: float = 0.35            # back glass
    frame: float = 0.6            # the metal band
    light: float = 0.06           # active IR: DN-equivalent at 1 m (x albedo x cos / r^2)
    ambient: float = 40.0         # DN for albedo 1 from the room
    screen: float = 900.0         # DN of a white display pixel (above 255: saturated)
    bloom: float = 0.25           # glow of the saturated display, fraction
    bloom_sigma: float = 3.0      # px
    glare: float = 0.0            # a glare streak on the glass, DN
    gain: float = 1.0             # auto-exposure-like gain over the whole image (background too)
    gamma: float = 1.0
    noise: float = 1.5            # DN, read noise
    blur: float = 0.6             # px, lens blur
    motion_px: float = 0.0        # approximate motion blur length at the phone, px
    jpeg: int = 92

    @staticmethod
    def sample(rng: np.random.Generator, kind: str) -> 'Look':
        lit = kind in ('white', 'light', 'home', 'video', 'keypad')
        return Look(skin=float(rng.uniform(0.3, 0.75)), sleeve=float(rng.uniform(0.04, 0.8)),
                    back=float(rng.uniform(0.08, 0.6)), frame=float(rng.uniform(0.25, 0.85)),
                    light=float(rng.uniform(15, 55)), ambient=float(rng.uniform(5, 70)),
                    screen=float(rng.uniform(500, 2500) if lit else rng.uniform(260, 1400)),
                    bloom=float(rng.uniform(0.05, 0.45)), bloom_sigma=float(rng.uniform(1.5, 6.0)),
                    glare=float(rng.uniform(20, 140) if rng.random() < 0.35 else 0.0),
                    gain=float(np.exp(rng.normal(0, 0.25))), gamma=float(rng.uniform(0.85, 1.15)),
                    noise=float(rng.uniform(0.5, 4.0)), blur=float(rng.uniform(0.35, 1.1)),
                    motion_px=float(rng.exponential(2.5) if rng.random() < 0.4 else 0.0),
                    jpeg=int(rng.integers(85, 96)))


@dataclass
class Scene:
    head_from_phone: np.ndarray
    caps: hd.Capsules                     # head frame
    kind: str                             # display content kind
    canvas: np.ndarray
    look: Look
    scenario: str
    back: bool                            # the back faces the cameras
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))      # m/s, head frame
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))    # rad/s, head frame
    meta: dict = field(default_factory=dict)


# ---- the phone's pose

def view_axis(cams: dict[str, Camera]) -> tuple[np.ndarray, np.ndarray]:
    """Mean origin and mean optical axis (unit) of the cameras, head frame."""
    o = np.mean([c.origin for c in cams.values()], axis=0)
    z = np.mean([c.R[:, 2] for c in cams.values()], axis=0)
    return o, z / np.linalg.norm(z)


def _rand_unit(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _cone(rng, axis, max_deg) -> np.ndarray:
    """A random unit vector within max_deg of axis (uniform over the cap)."""
    c = rng.uniform(np.cos(np.radians(max_deg)), 1.0)
    phi = rng.uniform(0, 2 * np.pi)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    s = np.sqrt(1 - c * c)
    return c * a + s * (np.cos(phi) * u + np.sin(phi) * v)


def sample_pose(rng, cams, back: bool, bank: np.ndarray | None = None) -> np.ndarray:
    """head_from_phone. From a bank of real head_from_label poses (jittered) half the
    time when given, else around the cameras' common view: 0.18-0.7 m, the display's normal
    within 70 degrees of the direction to the cameras (away from them when back)."""
    o, ax = view_axis(cams)
    if bank is not None and len(bank) and rng.random() < 0.5:
        T = bank[int(rng.integers(len(bank)))].copy()
        Tl = np.eye(4)
        Tl[0, 3] = -ph.LABEL_CENTER_X                  # label frame -> phone frame
        T = T @ Tl
        if rng.random() < 0.5:                          # the label's +x end is not always the island's
            T[:3, :3] = T[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
        T[:3, :3] = hd.rot(_rand_unit(rng), np.radians(rng.normal(0, 18))) @ T[:3, :3]
        T[:3, 3] = T[:3, 3] + rng.normal(0, 0.035, 3)
    else:
        d = _cone(rng, ax, 38)
        t = o + d * rng.uniform(0.18, 0.7)
        n = _cone(rng, o - t, 70)                       # the display's normal
        x = np.cross(n, _rand_unit(rng))
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(n, x), n, t
    if back:
        n = T[:3, 2]
        if np.dot(n, o - T[:3, 3]) > 0:                 # turn it over about its long axis
            T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    else:
        if np.dot(T[:3, 2], o - T[:3, 3]) < 0:
            T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return T


# ---- grasps (phone frame)

def _edge_exit(p_xy, d_xy):
    """Where the ray p + s d (xy, phone frame) leaves the body's outline (s >= 0)."""
    half = np.array(ph.BODY_SIZE) / 2
    s = np.linspace(0, 0.2, 401)
    q = p_xy[None] + s[:, None] * d_xy[None]
    inside = ph.sd_round_rect(q, half, ph.BODY_R) <= 0
    if not inside.any():
        return None
    k = int(np.nonzero(inside)[0].max())
    return q[k]


def _palm_caps(shape, right):
    flat = hd.hand_capsules(shape, hd.HandPose(np.zeros((4, 4)), np.array([0.6, 0.3, 0, 0.3, 0.3])), right)
    palm = np.r_[0:5, 17]
    return hd.Capsules(flat.a[palm], flat.b[palm], flat.ra[palm], flat.rb[palm], flat.mat[palm], flat.group[palm])


def _hold(rng, shape, right, edge_pt, n_out, ang, fingers_to: str, thumb_target):
    """A hand under the phone (palm towards its back) with the thumb's base just outside
    the outline at edge_pt (xy, on the outline; n_out its outward normal), the fingers
    along ang (radians in the phone's xy plane), wrapping round the far edge
    (fingers_to='edge') or resting on the back ('back'); the thumb tip somewhere in
    thumb_target (_thumb_target; None: curled beside the phone)."""
    x_dir = np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.2, 0.2)])
    x_dir /= np.linalg.norm(x_dir)
    # the palm rolled about the fingers' direction so that its thumb side rises beside the
    # phone (a cupping grip)
    roll = rng.uniform(0.15, 0.8)
    for sgn in (1.0, -1.0):
        T = hd.frame(x_dir, hd.rot(x_dir, sgn * roll) @ np.array([0, 0, 1.0]), np.zeros(3))
        thumb_side = T[:3, 1] * (-1.0 if right else 1.0)
        if thumb_side[2] >= 0:
            break
    n3 = np.array([n_out[0], n_out[1], 0.0])
    cmc_want = (np.array([edge_pt[0], edge_pt[1], -ph.THICK - rng.uniform(0.004, 0.016)])
                + n3 * rng.uniform(0.004, 0.016))
    cmc_h = hd.thumb_world(shape, T, right, np.zeros((1, 5)))[0, 0]
    T[:3, 3] = cmc_want - cmc_h
    # step the hand down and out until the palm clears the phone
    pc = _palm_caps(shape, right)
    step = np.array([0, 0, -1.0]) * 0.6 + n3 * 0.8
    for _ in range(25):
        if hd.hand_penetration(pc.transformed(T)) < 0.0008:
            break
        T[:3, 3] += step * 0.002
    else:
        raise ValueError('palm stuck in the phone')
    fingers = np.zeros((4, 4))
    misses = []
    for i in range(4):
        mcp = hd._MCP[i] * shape.scale
        m = np.array([mcp[0], -mcp[1] if right else mcp[1], 0.0])
        mp = T[:3, :3] @ m + T[:3, 3]
        d = T[:3, 0][:2] / np.linalg.norm(T[:3, 0][:2])
        r = hd._FR[i] * shape.scale * shape.thick
        e = _edge_exit(mp[:2], d) if fingers_to == 'edge' else None
        if e is not None:
            n = e / np.linalg.norm(e)
            tgt = np.array([e[0] + d[0] * r * 0.4, e[1] + d[1] * r * 0.4, -ph.THICK * 0.5 + rng.uniform(-0.002, 0.007)])
            del n
        else:
            q = mp[:2] + d * rng.uniform(0.02, 0.07)
            tgt = np.array([q[0], q[1], -ph.THICK - r * 0.9])
        abd = rng.normal(0, 0.06) + (0.08 * (1.5 - i))
        fingers[i], miss = hd.fit_finger(shape, T, right, i, tgt, rng, abd=abd)
        misses.append(miss)
    if thumb_target is None:
        thumb = _free_thumb(shape, T, right, rng)
    else:
        thumb = reach_thumb(shape, T, right, rng, *thumb_target)
    return T, hd.HandPose(fingers, thumb), 0.0, misses


def _free_thumb(shape, T, right, rng, n=300):
    """A relaxed thumb pose that stays out of the phone."""
    th = np.stack([rng.uniform(0.3, 1.2, n), rng.uniform(-0.2, 0.8, n), rng.uniform(-0.6, 0.6, n),
                   rng.uniform(0.0, 0.8, n), rng.uniform(0.0, 0.9, n)], -1)
    pen = hd._penetration(hd._seg_points(hd.thumb_world(shape, T, right, th)), hd.thumb_radii(shape))
    ok = np.nonzero(pen < 0.001)[0]
    if not len(ok):
        raise ValueError('no free thumb pose')
    return th[int(rng.choice(ok))]


def reach_thumb(shape, T, right, rng, x_rng, y_rng, touch_p=0.6, n=6000):
    """Thumb angles (5,) whose tip touches (or, 1 - touch_p of the time, hovers up to 3 cm
    over) the front plane inside the box x_rng x y_rng (phone frame), the thumb out of the
    phone: sampled from the thumb's own reachable set, so every pose is one the thumb can
    take. ValueError when none is found."""
    r = hd._THUMB_R * shape.scale * shape.thick * 0.72
    th = rng.uniform(hd.THUMB_LO, hd.THUMB_HI, (n, 5))
    jp = hd.thumb_world(shape, T, right, th)
    tip = jp[:, 3]
    if rng.random() < touch_p:
        zlo, zhi = 0.85 * r, 1.25 * r
    else:
        zlo, zhi = 1.25 * r, r + 0.03
    ok = ((tip[:, 0] >= x_rng[0]) & (tip[:, 0] <= x_rng[1]) & (tip[:, 1] >= y_rng[0]) & (tip[:, 1] <= y_rng[1])
          & (tip[:, 2] >= zlo) & (tip[:, 2] <= zhi))
    if not ok.any():
        raise ValueError('thumb cannot reach the box')
    idx = np.nonzero(ok)[0]
    pen = hd._penetration(hd._seg_points(jp[idx]), hd.thumb_radii(shape))
    idx = idx[pen < 0.002]
    if not len(idx):
        raise ValueError('thumb only reaches through the phone')
    return th[int(rng.choice(idx))]


def _thumb_target(shape, x_rng, y_rng, touch_p=0.6):
    """Where the thumb tip goes: a box over the display, touching or hovering."""
    return (x_rng, y_rng, touch_p)


def grasp(rng, scenario: str) -> tuple[list, dict]:
    """[(shape, pose, right, phone_from_hand)], info. Raises ValueError when the fit is
    poor (the caller samples again)."""
    L, S = ph.BODY_SIZE
    hands, info = [], {}
    if scenario == 'alone':
        return hands, info
    if scenario == 'one_hand':
        shape = hd.HandShape.sample(rng)
        right = rng.random() < 0.7
        sy = -1.0 if right else 1.0                     # the edge the thumb comes over
        edge = (rng.uniform(-0.07, 0.01), sy * S / 2)
        ang = np.radians(rng.uniform(55, 120)) * (-sy)
        tt = _thumb_target(shape, (-0.07, 0.07), (-0.033, 0.033)) if rng.random() < 0.85 else None
        T, pose, tm, _ = _hold(rng, shape, right, edge, (0.0, sy), ang, 'edge', tt)
        hands.append((shape, pose, right, T))
    elif scenario == 'two_hand':
        for right in (True, False):
            shape = hd.HandShape.sample(rng) if right or rng.random() < 0.3 else hands[0][0]
            sy = -1.0 if right else 1.0
            edge = (rng.uniform(-0.075, -0.02), sy * S / 2)
            ang = np.radians(rng.uniform(15, 75)) * (-sy)
            tt = _thumb_target(shape, (-0.075, 0.0), (-0.033, 0.033)) if rng.random() < 0.9 else None
            T, pose, tm, _ = _hold(rng, shape, right, edge, (0.0, sy), ang, 'back', tt)
            hands.append((shape, pose, right, T))
    elif scenario == 'landscape':
        shape0 = hd.HandShape.sample(rng)
        for sx in (1.0, -1.0):
            # the thumb comes over the -y long side near the end sx (the phone held at its
            # ends); fingers behind, pointing inwards and up
            right = sx < 0
            edge = (sx * rng.uniform(0.045, 0.07), -S / 2)
            ang = np.arctan2(rng.uniform(0.6, 1.6), -sx)
            tt = _thumb_target(shape0, sorted((sx * 0.015, sx * 0.075)), (-0.033, 0.033)) if rng.random() < 0.9 else None
            T, pose, tm, _ = _hold(rng, shape0, right, edge, (0.0, -1.0), ang, 'back', tt)
            hands.append((shape0, pose, right, T))
    elif scenario == 'pinch':
        # a card pinch: the palm up below the phone's plane beyond an edge, the fingers
        # under it (the index on the back), the thumb over the edge onto the glass
        shape = hd.HandShape.sample(rng)
        right = rng.random() < 0.7
        half = np.array([L / 2, S / 2])
        side = int(rng.integers(4))
        if side < 2:
            e = np.array([(1 if side == 0 else -1) * half[0], rng.uniform(-0.5, 0.5) * half[1]])
            n = np.array([np.sign(e[0]), 0.0])
        else:
            e = np.array([rng.uniform(-0.6, 0.6) * half[0], (1 if side == 2 else -1) * half[1]])
            n = np.array([0.0, np.sign(e[1])])
        n3 = np.array([n[0], n[1], 0.0])
        lat = np.array([-n[1], n[0]])
        ri = hd._FR[0] * shape.scale * shape.thick * 0.72
        rt = hd._THUMB_R * shape.scale * shape.thick * 0.72
        flen = float(hd._PHAL[0].sum() * shape.scale * shape.lengths[0])
        m = hd._MCP[0] * shape.scale

        def near_edge(tip):
            rel = tip[:, :2] - e
            depth = -(rel @ n)
            return (depth > 0.002) & (depth < 0.04) & (np.abs(rel @ lat) < 0.03)

        for _ in range(20):
            x_dir = -n3 + np.array([0, 0, rng.uniform(-0.1, 0.3)]) + np.cross([0, 0, 1.0], n3) * rng.uniform(-0.4, 0.4)
            x_dir /= np.linalg.norm(x_dir)
            T = hd.frame(x_dir, hd.rot(x_dir, rng.uniform(-0.4, 0.4)) @ np.array([0, 0, 1.0]), np.zeros(3))
            m_h = T[:3, :3] @ np.array([m[0], -m[1] if right else m[1], 0.0])
            want = (np.array([e[0], e[1], -ph.THICK]) + n3 * flen * rng.uniform(0.2, 0.6)
                    - np.array([0, 0, rng.uniform(0.004, 0.016)]))
            T[:3, 3] = want - m_h
            # the index finger: tip on the back near the edge, out of the phone
            ang = np.stack([np.zeros(2000), rng.uniform(-0.4, 1.4, 2000), rng.uniform(0.0, 1.6, 2000)], -1)
            jp = hd._finger_world(shape, T, right, 0, ang[:, 1:], 0.0)
            ok = near_edge(jp[:, 3]) & (np.abs(jp[:, 3, 2] + ph.THICK + ri) < 0.5 * ri)
            ok &= hd._penetration(hd._seg_points(jp), hd.finger_radii(shape, 0)) < 0.002
            if not ok.any():
                continue
            k = int(rng.choice(np.nonzero(ok)[0]))
            fingers = np.array([[0, rng.uniform(0.6, 1.5), rng.uniform(0.6, 1.7), 0] for _ in range(4)])
            fingers[:, 3] = 0.65 * fingers[:, 2]
            fingers[0] = [0, ang[k, 1], ang[k, 2], 0.65 * ang[k, 2]]
            th = rng.uniform(hd.THUMB_LO, hd.THUMB_HI, (6000, 5))
            tj = hd.thumb_world(shape, T, right, th)
            okt = near_edge(tj[:, 3]) & (tj[:, 3, 2] > 0.85 * rt) & (tj[:, 3, 2] < 1.3 * rt)
            okt &= hd._penetration(hd._seg_points(tj), hd.thumb_radii(shape)) < 0.002
            if not okt.any():
                continue
            thumb = th[int(rng.choice(np.nonzero(okt)[0]))]
            hands.append((shape, hd.HandPose(fingers, thumb), right, T))
            break
        else:
            raise ValueError('no pinch')
    elif scenario == 'point':
        shape = hd.HandShape.sample(rng)
        right = rng.random() < 0.7
        r = hd._FR[0] * shape.scale * shape.thick * 0.72
        tgt = np.array([rng.uniform(-0.07, 0.07), rng.uniform(-0.032, 0.032),
                        r + (0.0 if rng.random() < 0.5 else rng.uniform(0.003, 0.03))])
        az = rng.uniform(0, 2 * np.pi)
        el = np.radians(rng.uniform(15, 65))
        d = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        T = hd.frame(-d, hd.rot(-d, rng.uniform(-0.8, 0.8)) @ np.array([0, 0, -1.0]), np.zeros(3))
        m = hd._MCP[0] * shape.scale
        m_h = T[:3, :3] @ np.array([m[0], -m[1] if right else m[1], 0.0])
        flen = float(hd._PHAL[0].sum() * shape.scale * shape.lengths[0])
        T[:3, 3] = tgt + d * flen * rng.uniform(0.8, 0.97) - m_h
        fingers = np.array([[0, rng.uniform(0.9, 1.5), rng.uniform(1.0, 1.8), 0] for _ in range(4)])
        fingers[:, 3] = 0.65 * fingers[:, 2]
        fingers[0], im = hd.fit_finger(shape, T, right, 0, tgt, rng, mcp=(-0.3, 0.8), pip=(0.0, 0.8))
        if rng.random() < 0.3:                          # index and middle together
            fingers[1] = fingers[0] * np.array([0, 1, 1, 1]) + np.array([-0.1, 0.05, 0.05, 0.03])
        thumb = _free_thumb(shape, T, right, rng)
        if im > 0.03:
            raise ValueError('point miss %.3f' % im)
        hands.append((shape, hd.HandPose(fingers, thumb), right, T))
        if rng.random() < 0.5:                          # the other hand holds the phone, thumb off the screen
            shape2 = hd.HandShape.sample(rng)
            r2 = not right
            sy = -1.0 if r2 else 1.0
            T2, pose2, _, _ = _hold(rng, shape2, r2, (rng.uniform(-0.07, 0.01), sy * S / 2), (0.0, sy),
                                    np.radians(rng.uniform(55, 120)) * (-sy), 'edge', None)
            hands.append((shape2, pose2, r2, T2))
    else:
        raise ValueError(scenario)
    info['n_hands'] = len(hands)
    return hands, info


def _wrist_towards(rng, shape, pose, right, head_from_hand, shoulder) -> hd.HandPose:
    """Wrist angles (flexion, deviation within +-45 degrees) that point the forearm closest
    to the elbow (shoulder, head frame), with a little noise."""
    best, bw = -2.0, np.zeros(2)
    tgt = shoulder - head_from_hand[:3, 3]
    tgt /= np.linalg.norm(tgt)
    for f in np.linspace(-0.8, 0.8, 9):
        for dv in np.linspace(-0.8, 0.8, 9):
            fd = hd.rot(np.array([0, 1.0, 0]), f) @ hd.rot(np.array([0, 0, 1.0]), dv) @ np.array([-1.0, 0, 0])
            if right:
                fd = fd * np.array([1, -1, 1])
            v = head_from_hand[:3, :3] @ fd
            c = float(v @ tgt)
            if c > best:
                best, bw = c, np.array([f, dv])
    pose.wrist = bw + rng.normal(0, 0.12, 2)
    return pose


def sample_scene(rng: np.random.Generator, cams: dict[str, Camera], bank: np.ndarray | None = None,
                 scenario: str | None = None, back: bool | None = None, max_tries: int = 30,
                 kinds: tuple[str, ...] | None = None) -> Scene:
    """A random scene; kinds: the display content drawn uniformly from these instead of
    content.KIND_P."""
    scenario = scenario or str(rng.choice(SCENARIOS, p=SCENARIO_P))
    back = bool(rng.random() < 0.15) if back is None else back
    for _ in range(max_tries):
        try:
            hands, info = grasp(rng, scenario)
        except ValueError:
            continue
        T_hp = sample_pose(rng, cams, back, bank)
        # forearms towards the shoulders, now that the phone is placed
        caps = hd.Capsules.empty()
        for g, (shape, pose, right, T) in enumerate(hands):
            pose = _wrist_towards(rng, shape, pose, right, T_hp @ T, ELBOWS[0 if right else 1] + rng.normal(0, 0.1, 3))
            caps = caps.concat(hd.hand_capsules(shape, pose, right, g).transformed(T))
        if len(caps) and hd.hand_penetration(caps) > 0.004:
            continue
        caps = caps.transformed(T_hp)
        if rng.random() < 0.08:                     # a pen / stylus across the view
            a = T_hp[:3, :3] @ np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.05, 0.05), rng.uniform(0.01, 0.06)]) + T_hp[:3, 3]
            d = _rand_unit(rng)
            ln = rng.uniform(0.08, 0.15)
            rp = rng.uniform(0.003, 0.006)
            pen = hd.Capsules(a[None] - d * ln / 2, a[None] + d * ln / 2, np.array([rp]), np.array([rp]),
                              np.array([hd.SLEEVE]), np.array([9]))
            caps = caps.concat(pen)
            info['pen'] = True
        kind = str(rng.choice(kinds)) if kinds else ct.sample_kind(rng)
        look = Look.sample(rng, kind)
        vel = rng.normal(0, 0.15, 3) if look.motion_px > 0 else np.zeros(3)
        omega = rng.normal(0, 1.0, 3) if look.motion_px > 0 else np.zeros(3)
        info['hands'] = [{'right': bool(r), 'scale': round(float(s.scale), 3)} for s, _, r, _ in hands]
        return Scene(T_hp, caps, kind, ct.canvas(kind, rng), look, scenario, back, vel, omega, info)
    raise RuntimeError('no valid grasp for %s in %d tries' % (scenario, max_tries))

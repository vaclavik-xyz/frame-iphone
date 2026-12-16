"""Synthetic takes with a known mirror, for checking tools/mirror_labels.py without a
recording that has one (tools/mirror_synth.py, tests/test_mirror_match.py).

A scrolling phone picture (light or dark mode) is painted into camera views at a known
pose: every camera pixel's ray meets the phone plane (fisheye model, supersampled), the
picture is looked up there as fip.display places it, and turned into camera grey with a
saturating map and a per-set gain (auto exposure); a black bezel around it; thumbs as
capsules a few millimetres above the glass (so the two cameras see them in slightly
different places, as real ones); glare as small bright blobs on the glass. The mirror
frames are logged with a known latency after the phone showed them. What the cameras see
of each thumb and glare blob is kept as truth, also on the screen grid of the pose the
labels give (the true pose plus noise, and the shorter outline the tracker measures).

Everything here is an assumption about the real thing (the camera's response, the skin's
grey, the glare's size): it checks the method's mechanics, not its real-world accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .display import SCREEN_M
from .geom import rodrigues
from .mirror_match import GRID, plane_maps
from .pose import Pose

BEZEL_M = 0.004


def ui_canvas(h: int, w: int, rng: np.random.Generator, dark: bool) -> np.ndarray:
    """A tall phone picture (h x w grey, h >> w for scrolling): rows of text, list cells,
    pictures, buttons; light mode (white background, dark text) or dark mode."""
    bg, fg = (0, 235) if dark else (250, 25)
    c = np.full((h, w), bg, np.uint8)
    y = int(rng.integers(5, 20))
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN)
    chars = np.array(list('abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789   .,'))
    while y < h - 10:
        kind = rng.random()
        if kind < 0.5:                                        # a paragraph of text lines
            scale = rng.uniform(0.28, 0.5) * w / 147
            for _ in range(int(rng.integers(2, 7))):
                txt = ''.join(rng.choice(chars, int(rng.integers(8, 24))))
                y += int(14 * scale / 0.35)
                if y >= h - 4:
                    break
                cv2.putText(c, txt, (int(rng.integers(3, 12)), y), fonts[int(rng.integers(0, 3))], scale, fg, 1,
                            cv2.LINE_AA)
            y += int(rng.integers(6, 16))
        elif kind < 0.75:                                     # a picture block
            bh = int(rng.integers(30, 90) * w / 147)
            x0 = int(rng.integers(0, 10))
            blk = rng.integers(40, 220, (max(2, bh // 12), max(2, (w - 2 * x0) // 12))).astype(np.uint8)
            blk = cv2.resize(blk, (w - 2 * x0, bh), interpolation=cv2.INTER_CUBIC)
            c[y:y + bh, x0:w - x0] = blk[:max(0, min(bh, h - y))]
            y += bh + int(rng.integers(6, 14))
        elif kind < 0.9:                                      # list cells with separators
            for _ in range(int(rng.integers(2, 5))):
                ch = int(rng.integers(18, 30) * w / 147)
                cell = int(np.clip(bg + (35 if dark else -18) * rng.random(), 0, 255))
                c[y:y + ch, 4:w - 4] = cell
                cv2.circle(c, (14, y + ch // 2), max(3, ch // 3), int(rng.integers(60, 200)), -1)
                txt = ''.join(rng.choice(chars, int(rng.integers(6, 14))))
                cv2.putText(c, txt, (28, y + ch // 2 + 4), fonts[0], 0.35 * w / 147, fg, 1, cv2.LINE_AA)
                y += ch + 2
        else:                                                 # a button
            bw, bh = int(w * rng.uniform(0.4, 0.8)), int(rng.integers(16, 26))
            x0 = (w - bw) // 2
            cv2.rectangle(c, (x0, y), (x0 + bw, y + bh), int(rng.integers(90, 200)), -1)
            y += bh + 10
    return c


@dataclass
class Thumb:
    p0: tuple[float, float]       # phone-frame (x, y) of the base, m (outside the screen)
    p1: tuple[float, float]       # of the tip
    r: float                      # radius, m
    h: float                      # height above the glass, m
    grey: float                   # brightness in the camera


@dataclass
class Glare:
    xy: tuple[float, float]
    sigma: float                  # m
    amp: float


@dataclass
class Scene:
    pose: Pose                    # true pose of the tracked rectangle (head frame)
    disp_dx: float                # display centre along +x from the rectangle's centre, m
    picture: np.ndarray           # grey, portrait
    gain: float                   # camera gain this set
    thumbs: list[Thumb] = field(default_factory=list)
    glares: list[Glare] = field(default_factory=list)


def camera_linear(m: np.ndarray, gain: float, white: float = 3.0, black: float = 0.05) -> np.ndarray:
    """The assumed camera signal (grey units, not yet clipped) for a picture grey: the
    display's light is linear in (m / 255)^2.2, and a white screen gives white x 255, three
    times what saturates the sensor (docs/detection.md: the screen saturates). Clipping
    comes after the optics' blur (render), as in a camera."""
    return 255.0 * gain * (white * (np.asarray(m, np.float32) / 255.0) ** 2.2 + black)


def _seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / max(L2, 1e-12), 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def render(bg: np.ndarray, cam, sc: Scene, rng: np.random.Generator, ss: int = 2, blur: float = 0.7,
           noise: float = 2.0):
    """The scene painted into a copy of bg (uint8 camera image). Returns (image, thumb mask,
    glare mask), the masks bool at camera resolution."""
    img = bg.astype(np.float32).copy()
    occ_full = np.zeros(bg.shape, bool)
    glare_full = np.zeros(bg.shape, bool)
    R, t = np.asarray(sc.pose.R), np.asarray(sc.pose.t)
    Ld, Sd = SCREEN_M
    # everything drawn lies within the display, its bezel and the thumbs
    xs = [sc.disp_dx - Ld / 2 - BEZEL_M, sc.disp_dx + Ld / 2 + BEZEL_M]
    ys = [-Sd / 2 - BEZEL_M, Sd / 2 + BEZEL_M]
    for th in sc.thumbs:
        xs += [th.p0[0] - th.r, th.p0[0] + th.r, th.p1[0] - th.r, th.p1[0] + th.r]
        ys += [th.p0[1] - th.r, th.p0[1] + th.r, th.p1[1] - th.r, th.p1[1] + th.r]
    box = np.array([[x, y, z] for x in (min(xs), max(xs)) for y in (min(ys), max(ys)) for z in (0.0, 0.015)])
    uv, depth = cam.project(box @ R.T + t)
    if (depth <= 0.05).any():
        return bg.copy(), occ_full, glare_full
    h, w = bg.shape
    x0, y0 = max(0, int(np.floor(uv[:, 0].min())) - 3), max(0, int(np.floor(uv[:, 1].min())) - 3)
    x1, y1 = min(w, int(np.ceil(uv[:, 0].max())) + 4), min(h, int(np.ceil(uv[:, 1].max())) + 4)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return bg.copy(), occ_full, glare_full
    bw, bh = x1 - x0, y1 - y0
    su, sv = np.meshgrid(x0 - 0.5 + (np.arange(bw * ss) + 0.5) / ss, y0 - 0.5 + (np.arange(bh * ss) + 0.5) / ss)
    d = cam.rays(np.stack([su.ravel(), sv.ravel()], axis=1))
    o = cam.origin
    n = R[:, 2]
    nd = d @ n
    good = nd < -1e-6                           # rays that meet the plane from the front

    def hit(height):
        s = (n @ (t + height * n - o)) / np.where(good, nd, -1.0)
        P = o + s[:, None] * d - t
        return P @ R[:, 0], P @ R[:, 1], s > 0

    px, py, front = hit(0.0)
    val = np.full(px.size, np.nan, np.float32)
    in_disp = good & front & (np.abs(px - sc.disp_dx) <= Ld / 2) & (np.abs(py) <= Sd / 2)
    in_bez = good & front & (np.abs(px - sc.disp_dx) <= Ld / 2 + BEZEL_M) & (np.abs(py) <= Sd / 2 + BEZEL_M) & ~in_disp
    ph, pw = sc.picture.shape
    mu = ((-py / Sd + 0.5) * pw - 0.5).astype(np.float32)          # portrait: right = -y
    mv = ((0.5 - (px - sc.disp_dx) / Ld) * ph - 0.5).astype(np.float32)   # up = +x
    m = cv2.remap(sc.picture.astype(np.float32), mu.reshape(bh * ss, bw * ss), mv.reshape(bh * ss, bw * ss),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    val[in_disp] = camera_linear(m[in_disp], sc.gain)
    val[in_bez] = 18.0 * sc.gain
    gl = np.zeros(px.size, np.float32)
    for g in sc.glares:
        gl += g.amp * np.exp(-((px - g.xy[0]) ** 2 + (py - g.xy[1]) ** 2) / (2 * g.sigma ** 2))
    gl[~(in_disp | in_bez)] = 0
    lit = ~np.isnan(val)
    val[lit] = val[lit] + gl[lit]
    glare_sub = lit & (gl > 40)                      # the glare adds noticeable light
    occ_sub = np.zeros(px.size, bool)
    for th in sc.thumbs:
        qx, qy, f2 = hit(th.h)
        dist = _seg_dist(qx, qy, th.p0, th.p1)
        on = good & f2 & (dist <= th.r)
        shade = th.grey * (0.72 + 0.28 * np.cos(np.clip(dist / th.r, 0, 1) * np.pi / 2))
        val[on] = shade[on] * sc.gain
        occ_sub |= on
    glare_sub &= ~occ_sub
    cover = (~np.isnan(val)).reshape(bh * ss, bw * ss).astype(np.float32)
    vv = np.nan_to_num(val).reshape(bh * ss, bw * ss)
    cov = cv2.resize(cover, (bw, bh), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(vv, (bw, bh), interpolation=cv2.INTER_AREA)
    win = img[y0:y1, x0:x1]
    fg = np.where(cov > 0, sm / np.maximum(cov, 1e-6), 0)
    win[:] = win * (1 - cov) + fg * cov
    if blur > 0:
        win[:] = cv2.GaussianBlur(win, (0, 0), blur)
    win += rng.normal(0, noise, win.shape).astype(np.float32)
    occ_full[y0:y1, x0:x1] = cv2.resize(occ_sub.reshape(bh * ss, bw * ss).astype(np.float32), (bw, bh),
                                        interpolation=cv2.INTER_AREA) > 0.5
    glare_full[y0:y1, x0:x1] = cv2.resize(glare_sub.reshape(bh * ss, bw * ss).astype(np.float32), (bw, bh),
                                          interpolation=cv2.INTER_AREA) > 0.5
    return np.clip(img, 0, 255).astype(np.uint8), occ_full, glare_full


def grid_truth(mask: np.ndarray, cam, pose: Pose, size, grid=GRID) -> Optional[np.ndarray]:
    """A camera-resolution mask on the screen grid of pose (what each cell's pixel shows)."""
    maps = plane_maps(cam, pose, size, grid)
    if maps is None:
        return None
    return cv2.remap(mask.astype(np.float32), maps[0], maps[1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT) > 0.5


def random_thumbs(rect_l: float, rng: np.random.Generator, n: int) -> list[Thumb]:
    """n thumbs coming over a long side (typing) or the bottom (-x) end (scrolling)."""
    out = []
    Sd = SCREEN_M[1]
    for _ in range(n):
        r = rng.uniform(0.0065, 0.009)
        if rng.random() < 0.75:
            side = rng.choice([-1.0, 1.0])
            bx = rng.uniform(-0.05, 0.03)
            base = (bx, side * (Sd / 2 + 0.03))
            tip = (bx + rng.uniform(-0.02, 0.03), side * (Sd / 2 - rng.uniform(0.012, 0.05)))
        else:
            by = rng.uniform(-0.02, 0.02)
            base = (-rect_l / 2 - 0.04, by)
            tip = (-rect_l / 2 + rng.uniform(0.015, 0.06), by + rng.uniform(-0.01, 0.01))
        out.append(Thumb(base, tip, r, rng.uniform(0.002, 0.01), rng.uniform(130, 205)))
    return out


def random_glares(rect_m, rng: np.random.Generator, n: int) -> list[Glare]:
    L, S = rect_m
    return [Glare((rng.uniform(-L / 2.2, L / 2.2), rng.uniform(-S / 2.4, S / 2.4)), rng.uniform(0.001, 0.0025),
                  rng.uniform(150, 260)) for _ in range(n)]


def jitter_pose(p: Pose, rng: np.random.Generator, mm: float, deg: float) -> Pose:
    dR = rodrigues(rng.normal(0, np.radians(deg), 3))
    return Pose(p.R @ dR, p.t + rng.normal(0, mm / 1000.0, 3), p.scale)


@dataclass
class Timeline:
    """Display content over time: scroll offsets of a tall canvas, the mirror frames (display
    time, scroll offset) sent while it moves, and the latency of their arrival."""
    canvas: np.ndarray
    pic_hw: tuple[int, int]
    t0_ns: int
    frames: list[tuple[int, int]]     # (display t_ns, scroll px)

    def scroll_at(self, t_ns: int) -> int:
        k = int(np.searchsorted([f[0] for f in self.frames], t_ns, side='right')) - 1
        return self.frames[max(k, 0)][1]

    def picture(self, scroll: int) -> np.ndarray:
        h, _ = self.pic_hw
        return self.canvas[scroll:scroll + h]


def scroll_timeline(canvas: np.ndarray, pic_hw, t0_ns: int, seconds: float, rng: np.random.Generator,
                    fps: float = 60.0) -> Timeline:
    """Flicks and pauses: a frame every 1/fps while the picture moves, none while it rests."""
    h = pic_hw[0]
    top = canvas.shape[0] - h
    frames = [(t0_ns, 0)]
    t, pos = 0.0, 0.0
    dt = 1.0 / fps
    while t < seconds:
        if rng.random() < 0.3:
            t += rng.uniform(0.1, 0.4)                           # a pause: no frames
            continue
        v = rng.uniform(300, 1400) * rng.choice([-1.0, 1.0])     # px/s, decaying
        for _ in range(int(rng.integers(10, 40))):
            t += dt
            pos = float(np.clip(pos + v * dt, 0, top))
            v *= 0.93
            frames.append((t0_ns + int(t * 1e9), int(round(pos))))
    return Timeline(canvas, tuple(pic_hw), t0_ns, frames)


def build_take(bases: list[dict], out: str, rng: np.random.Generator, dark: bool = False, reps: int = 15,
               latency_ms: float = 110.0, hz: float = 30.0, motion=(1.5, 0.8), label_noise=(1.0, 0.3),
               top_inset_mm: float = 1.5, n_thumbs_p=(0.3, 0.45, 0.25), glare_p: float = 0.25,
               pic_hw=(320, 147), jitter_ms: float = 2.0, size=None) -> dict:
    """A recording directory (fip.sources.recording) of len(bases) * reps sets with a
    mirror.bin, labels.jsonl (tools/nn_labels.py format, the labelled pose = the true one
    with label_noise (mm, deg)), poses.jsonl and truth.npz / truth.json.

    bases: [{"images": {cam: uint8}, "cams": {cam: Camera}, "head": 4x4 world_from_head,
    "pose": Pose (head frame) of the tracked rectangle, "scale"}]; each is reused reps
    times with the pose moved by motion (mm, deg). The display's top edge lies top_inset_mm
    beyond the rectangle's +x edge (docs/detection.md: the detected top edge sits 1-2 mm
    inside the display's)."""
    import json
    import os

    from .pose import DEFAULT_SIZE
    from .sources.mirror import pack
    from .sources.recording import pack_set
    size = DEFAULT_SIZE if size is None else size
    os.makedirs(out, exist_ok=True)
    n = len(bases) * reps
    t0 = 10_000_000_000
    times = [t0 + int(k * 1e9 / hz) for k in range(n)]
    canvas = ui_canvas(pic_hw[0] * 12, pic_hw[1], rng, dark)
    tl = scroll_timeline(canvas, pic_hw, t0 - 500_000_000, n / hz + 1.0, rng)
    arrivals = sorted((T + int(latency_ms * 1e6) + int(rng.normal(0, jitter_ms) * 1e6), T, s) for T, s in tl.frames)
    with open(os.path.join(out, 'mirror.bin'), 'wb') as f:
        for k, (ta, _, sc) in enumerate(arrivals):
            f.write(pack(ta, -1, k + 1, tl.picture(sc), (pic_hw[1] * 6, pic_hw[0] * 6)))
    cams_order = sorted(bases[0]['images'])
    occ_t = np.zeros((n, len(cams_order), GRID[1], GRID[0]), bool)
    glare_t = np.zeros_like(occ_t)
    has_t = np.zeros((n, len(cams_order)), bool)
    labels, heads = [], []
    with open(os.path.join(out, 'sets.bin'), 'wb') as fs:
        for k, t in enumerate(times):
            b = bases[k // reps]
            true = jitter_pose(b['pose'], rng, *motion)
            L = size[0] * true.scale
            disp_dx = L / 2 + top_inset_mm / 1000.0 - SCREEN_M[0] / 2
            nth = int(rng.choice(len(n_thumbs_p), p=n_thumbs_p))
            sc = Scene(true, disp_dx, tl.picture(tl.scroll_at(t)), float(rng.uniform(0.85, 1.15)),
                       random_thumbs(L, rng, nth),
                       random_glares((L, size[1] * true.scale), rng, int(rng.integers(1, 3))) if rng.random() < glare_p else [])
            lab = jitter_pose(true, rng, *label_noise)
            frames = []
            for ci, cname in enumerate(cams_order):
                cam = b['cams'][cname]
                img, occ, gl = render(b['images'][cname], cam, sc, rng)
                frames.append((cname, img, t, t))
                go = grid_truth(occ, cam, lab, size)
                gg = grid_truth(gl, cam, lab, size)
                if go is not None and gg is not None:
                    occ_t[k, ci], glare_t[k, ci], has_t[k, ci] = go, gg, True
            fs.write(pack_set(frames))
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = lab.R, lab.t
            W = np.asarray(b['head']) @ M
            labels.append({'i': k, 't_ns': t, 'src': 'synthetic', 'scale': float(lab.scale), 'world': W.tolist()})
            heads.append(np.asarray(b['head']))
    with open(os.path.join(out, 'poses.jsonl'), 'w') as f:
        for tt in range(times[0] - 100_000_000, times[-1] + 100_000_000, 4_000_000):
            k = int(np.clip(round((tt - t0) * hz / 1e9), 0, n - 1))
            f.write(json.dumps({'t': tt, 'hmd': {'m': heads[k][:3].ravel().tolist(), 'ok': True}}) + '\n')
    with open(os.path.join(out, 'labels.jsonl'), 'w') as f:
        for r in labels:
            f.write(json.dumps(r) + '\n')
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(dict(name='synthetic', synthetic=True, raw_minus_mono_ns=0, start_mono_ns=times[0],
                       end_mono_ns=times[-1], mirror=True), f)
    truth = dict(latency_ms=latency_ms, dark=dark, sets=n, cams=cams_order, top_inset_mm=top_inset_mm,
                 disp_dx_minus_default_mm=top_inset_mm, label_noise=list(label_noise), motion=list(motion))
    np.savez_compressed(os.path.join(out, 'truth.npz'), occ=occ_t, glare=glare_t, has=has_t)
    with open(os.path.join(out, 'truth.json'), 'w') as f:
        json.dump(truth, f, indent=1)
    return truth

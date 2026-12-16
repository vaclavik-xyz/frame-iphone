"""Finger cut-out: where the real fingers cover the phone's screen, in screen coordinates.

The overlay (fip.live) draws the AirPlay mirror over the real phone, and with it over the
thumb that touches the glass. This finds the screen cells that a finger covers, so the
overlay can be made transparent there and the headset's passthrough shows the real
finger (docs/fingers.md).

Per tracked set and side camera: the screen rectangle of the tracker's pose is sampled on
a grid in the phone's own frame (``plane_maps``: every cell centre projected through the
camera's fisheye model, as fip.identity.rectify does); a score of "screen visible here"
per cell comes either from the finger net run on the camera's view warped onto that grid
(``grid_score``, ``GridNet``, tools/finger_train.py: the default) or from a modal
segmentation network run on the camera's window around the screen and pulled onto the
grid (``plane_score``); the two cameras are fused (``fuse``); ``FingerMask`` turns the fused
score into an alpha mask (1: draw the overlay, 0: let the finger through) with light
temporal smoothing and cleanup; ``picture_alpha`` resamples it onto the mirror picture as
the overlay draws it (portrait or landscape, fip.display).

Grid convention (as fip.identity.rectify): long side horizontal, column 0 at the
rectangle's -x end, row 0 at its +y side; cell centres at (j + 0.5) / W, (i + 0.5) / H.

A finger touches the glass and is at most a couple of centimetres above it where it
crosses the screen, so its shadow on the screen plane moves by only a few millimetres
between the cameras and the eyes: one mask in screen coordinates serves both eyes
(docs/fingers.md has the numbers).

No torch here: numpy and OpenCV, so the headset runs it.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from .display import SCREEN_M

GRID = (224, 96)            # (columns along +x, rows along y): about 0.65 mm a cell; multiples of 32 for GridNet


def plane_points(pose, size, grid=GRID) -> np.ndarray:
    """Head-frame points (H*W, 3) of the grid's cell centres on the pose's rectangle
    (size * pose.scale), row-major, row 0 at +y."""
    W, H = grid
    L, S = size[0] * pose.scale, size[1] * pose.scale
    xs = (np.arange(W) + 0.5) / W * L - L / 2
    ys = S / 2 - (np.arange(H) + 0.5) / H * S
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1) @ np.asarray(pose.R).T + np.asarray(pose.t)


def _lerp_matrix(n: int, m: int) -> np.ndarray:
    """(n, m) linear interpolation from m samples spread over 0..n-1 (both ends included)."""
    pos = np.arange(n) * (m - 1) / max(n - 1, 1)
    i0 = np.minimum(pos.astype(int), m - 2)
    f = pos - i0
    A = np.zeros((n, m))
    A[np.arange(n), i0] = 1 - f
    A[np.arange(n), i0 + 1] = f
    return A


def plane_maps(cam, pose, size, grid=GRID, step: int = 8) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Camera pixel coordinates (mapx, mapy, float32, H x W) of the grid's cells, or None
    when part of the rectangle is not in front of the camera. step > 1: the fisheye
    projection is done on a lattice of about every step-th cell (ends included) and
    interpolated bilinearly in between (a 20 x cheaper projection; the projection is smooth
    over the screen, tests/test_fingers.py bounds the difference)."""
    W, H = grid
    if step <= 1:
        uv, depth = cam.project(plane_points(pose, size, grid))
        if (depth <= 0.05).any():
            return None
        return uv[:, 0].reshape(H, W).astype(np.float32), uv[:, 1].reshape(H, W).astype(np.float32)
    nx, ny = max(2, -(-(W - 1) // step) + 1), max(2, -(-(H - 1) // step) + 1)
    L, S = size[0] * pose.scale, size[1] * pose.scale
    js = np.linspace(0, W - 1, nx)
    is_ = np.linspace(0, H - 1, ny)
    X, Y = np.meshgrid((js + 0.5) / W * L - L / 2, S / 2 - (is_ + 0.5) / H * S)
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1) @ np.asarray(pose.R).T + np.asarray(pose.t)
    uv, depth = cam.project(pts)
    if (depth <= 0.05).any():
        return None
    Ay, Ax = _lerp_matrix(H, ny), _lerp_matrix(W, nx)
    mx = Ay @ uv[:, 0].reshape(ny, nx) @ Ax.T
    my = Ay @ uv[:, 1].reshape(ny, nx) @ Ax.T
    return mx.astype(np.float32), my.astype(np.float32)


def window_of(mapx: np.ndarray, mapy: np.ndarray, shape, pad: int = 16) -> Optional[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of the image window around the mapped cells, padded and clipped;
    None when it is too small or outside the image."""
    h, w = shape[:2]
    x0 = max(0, int(np.floor(mapx.min())) - pad)
    y0 = max(0, int(np.floor(mapy.min())) - pad)
    x1 = min(w, int(np.ceil(mapx.max())) + pad + 1)
    y1 = min(h, int(np.ceil(mapy.max())) + pad + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return x0, y0, x1, y1


def pull(score: np.ndarray, mapx: np.ndarray, mapy: np.ndarray, x0: float = 0.0, y0: float = 0.0,
         scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """score sampled at the cells: score is an image window whose pixel (0, 0) is image
    pixel (x0, y0), resized by scale (cv2.resize convention: pixel centres map as
    (x + 0.5) * scale - 0.5). Returns (values, valid bool) on the grid, values uint8 for a
    uint8 score (a camera image) and float32 otherwise; cells outside the window are not
    valid."""
    mx = ((mapx - x0 + 0.5) * scale - 0.5).astype(np.float32)
    my = ((mapy - y0 + 0.5) * scale - 0.5).astype(np.float32)
    h, w = score.shape[:2]
    valid = (mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1)
    src = score if score.dtype in (np.uint8, np.float32) else score.astype(np.float32)
    v = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return v, valid


def plane_score(prob_fn: Callable[[np.ndarray, float], np.ndarray], img: np.ndarray, cam, pose, size,
                grid=GRID, pad: int = 16, max_side: int = 384, lens: Optional[np.ndarray] = None):
    """prob_fn(window, scale) -> per-pixel score of the window resized by scale (e.g.
    ScreenNet.prob), pulled onto the grid. The window is the camera's view of the
    rectangle plus pad px, looked at full size unless its long side exceeds max_side.
    lens: optional lens mask (cells outside it are not valid): float32 0/1 is used as it is,
    anything else is converted on every call. Returns (score, valid) or None."""
    maps = plane_maps(cam, pose, size, grid)
    if maps is None:
        return None
    mapx, mapy = maps
    win = window_of(mapx, mapy, img.shape, pad)
    if win is None:
        return None
    x0, y0, x1, y1 = win
    sub = img[y0:y1, x0:x1]
    s = min(1.0, max_side / max(sub.shape))
    p = prob_fn(sub, s)
    # the score's own size decides the scale actually used (rounding in the resize)
    sc = p.shape[1] / float(sub.shape[1])
    v, valid = pull(p, mapx, mapy, x0, y0, sc)
    if lens is not None:
        lf = lens if lens.dtype == np.float32 else (lens > 0).astype(np.float32)
        lv, _ = pull(lf, mapx, mapy)
        valid &= lv > 0.5
    return v, valid


def grid_score(score_fn: Callable[[np.ndarray], np.ndarray], img: np.ndarray, cam, pose, size, grid=GRID,
               lens: Optional[np.ndarray] = None):
    """The camera's view of the rectangle warped onto the grid (uint8), and score_fn of it
    (e.g. GridNet.screen: the screen score per cell). lens as in plane_score. Returns
    (score, valid) or None."""
    maps = plane_maps(cam, pose, size, grid)
    if maps is None:
        return None
    mapx, mapy = maps
    crop, valid = pull(img, mapx, mapy)
    if not valid.any():
        return None
    if lens is not None:
        lf = lens if lens.dtype == np.float32 else (lens > 0).astype(np.float32)
        lv, _ = pull(lf, mapx, mapy)
        valid &= lv > 0.5
    return score_fn(crop), valid


class GridNet:
    """The finger net on the screen grid (tools/finger_train.py), through OpenCV's DNN: one
    camera's view warped to GRID in, per cell the score that the screen is seen there out."""

    def __init__(self, path: str):
        self.path = path
        self.net = cv2.dnn.readNetFromONNX(path)

    def screen(self, crop: np.ndarray) -> np.ndarray:
        self.net.setInput(crop.astype(np.float32)[None, None] / 255.0 - 0.5)
        logit = self.net.forward()[0, 0]
        return (1.0 / (1.0 + np.exp(logit))).astype(np.float32)        # 1 - P(finger)


def fuse(scores: Sequence[tuple[np.ndarray, np.ndarray]], mode: str = 'mean') -> tuple[np.ndarray, np.ndarray]:
    """Fused screen score over the cameras' (score, valid) pairs: 'mean', 'min' (a cell is
    covered when either camera sees it covered: the union of the holes) or 'max' (both:
    their intersection). Cells one camera doesn't see take the other's. Returns (score,
    valid in any)."""
    if not scores:
        raise ValueError('nothing to fuse')
    S = np.stack([s for s, _ in scores]).astype(np.float32)
    V = np.stack([v for _, v in scores])
    any_v = V.any(axis=0)
    if mode == 'mean':
        n = V.sum(axis=0)
        out = np.where(n > 0, (S * V).sum(axis=0) / np.maximum(n, 1), 1.0)
    elif mode == 'min':
        out = np.where(V, S, np.inf).min(axis=0)
    elif mode == 'max':
        out = np.where(V, S, -np.inf).max(axis=0)
    else:
        raise ValueError(f'mode must be mean, min or max, got {mode!r}')
    out = np.where(any_v, out, 1.0).astype(np.float32)
    return out, any_v


@dataclass
class MaskParams:
    thresh: float = 0.5        # a cell is covered when its (smoothed) screen score is below this
    band: float = 5.0          # mm along the rectangle's outline where a hole alone doesn't count
    min_area: float = 40.0     # mm^2: smaller holes are dropped (glare, specks)
    grow: float = 2.0          # mm added around each hole (eye-camera parallax, lag)
    feather: float = 1.0       # mm: Gaussian sigma of the hole's soft edge
    ema: float = 0.6           # weight of the newest score (1: no smoothing)
    reset_s: float = 0.25      # a gap this long between updates starts the smoothing afresh
    max_hole: float = 0.35     # a cut-out covering more of the rectangle is not drawn (a pose off the phone)
    strip_depth: float = 10.0  # mm: a hole along an edge, less deep than this from it and
    strip_len: float = 30.0    # mm: longer than this along it, is a strip, not a finger (0: off)


class FingerMask:
    """Alpha mask (H x W float32, 1: draw the overlay, 0: show the finger) from fused screen
    scores, with an exponential average over time and cleanup:

    - a hole is the cells whose score is below thresh;
    - holes lying along an edge, shallow and long (_strip), are dropped;
    - holes are judged by their part inside the rectangle shrunk by band (the outline is a
      few px off: a thin false rim along it): parts smaller than min_area are dropped; a
      kept part takes back the band cells of its hole within band (and a cell) of it (a
      thumb coming in from the side), not the rim along the edge it may touch;
    - the rest grow by grow and get a soft edge (feather);
    - when the holes cover more than max_hole of the rectangle, none is drawn: on the
      recordings that came from poses off the phone (mostly one-camera poses), where the
      rectangle shows the desk or the hand, not from fingers (docs/fingers.md).
    """

    def __init__(self, params: MaskParams = MaskParams(), grid=GRID):
        self.p, self.grid = params, grid
        self.score: Optional[np.ndarray] = None
        self.t_ns: Optional[int] = None

    def reset(self):
        self.score, self.t_ns = None, None

    def update(self, t_ns: int, score: np.ndarray, valid: np.ndarray, rect_m: tuple[float, float]) -> np.ndarray:
        """rect_m: the rectangle's (long, short) size in metres (size * pose.scale)."""
        p = self.p
        s = np.where(valid, score, 1.0).astype(np.float32)
        if self.score is None or self.t_ns is None or (t_ns - self.t_ns) > p.reset_s * 1e9:
            self.score = s
        else:
            self.score = p.ema * s + (1.0 - p.ema) * self.score
        self.t_ns = t_ns
        alpha = holes_to_alpha(self.score < p.thresh, rect_m, p, self.grid)
        if 1.0 - float(alpha.mean()) > p.max_hole:
            return np.ones_like(alpha)
        return alpha


def _strip(st, bx: int, by: int, W: int, H: int, mm_x: float, mm_y: float, p: MaskParams) -> bool:
    """Does a hole's inside part (its stats row) lie along an edge: touching the band there,
    shallower than strip_depth from it and longer than strip_len along it? The tracked
    rectangle a few mm off the screen in one camera shows the bezel or what is behind as
    such a strip (docs/fingers.md); a finger comes in deeper than it is wide along the edge,
    or is at least strip_depth deep."""
    x, y, w, h = (int(v) for v in st[:4])
    sides = []
    if y <= by + 1:
        sides.append(((y + h - by) * mm_y, w * mm_x))
    if y + h >= H - by - 1:
        sides.append(((H - by - y) * mm_y, w * mm_x))
    if x <= bx + 1:
        sides.append(((x + w - bx) * mm_x, h * mm_y))
    if x + w >= W - bx - 1:
        sides.append(((W - bx - x) * mm_x, h * mm_y))
    return any(depth < p.strip_depth and length > p.strip_len for depth, length in sides)


def holes_to_alpha(holes: np.ndarray, rect_m, p: MaskParams, grid=GRID) -> np.ndarray:
    """Cleanup of a boolean hole grid (see FingerMask) into alpha (1 draw, 0 hole)."""
    W, H = grid
    mm_x = rect_m[0] * 1000.0 / W          # mm per cell along each axis
    mm_y = rect_m[1] * 1000.0 / H
    cell_mm2 = mm_x * mm_y
    bx = int(round(p.band / mm_x))
    by = int(round(p.band / mm_y))
    inner = np.zeros((H, W), bool)
    inner[by:H - by, bx:W - bx] = True
    core = (holes & inner).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    keep = np.zeros(n, bool)
    if n > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] * cell_mm2 >= p.min_area
        if p.strip_len > 0:
            for c in np.nonzero(keep)[0]:
                keep[c] = not _strip(stats[c], bx, by, W, H, mm_x, mm_y, p)
    m = keep[lab]
    if m.any() and (bx > 0 or by > 0):
        reach = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * (bx + 1) + 1, 2 * (by + 1) + 1))) > 0
        m = m | (holes & ~inner & reach)
    m = m.astype(np.float32)
    if p.grow > 0 and m.any():
        kx = 2 * max(1, int(round(p.grow / mm_x))) + 1
        ky = 2 * max(1, int(round(p.grow / mm_y))) + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky)))
    if p.feather > 0 and m.any():
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=p.feather / mm_x, sigmaY=p.feather / mm_y)
    return (1.0 - np.clip(m, 0.0, 1.0)).astype(np.float32)


def picture_alpha(alpha: np.ndarray, rect_m, pic_hw: tuple[int, int], landscape: bool, up_plus_y: bool = True,
                  offset_x_m: float = 0.0, screen_m=SCREEN_M, work_long: int = 256) -> np.ndarray:
    """The grid's alpha resampled onto the mirror picture (h x w float32), as fip.display
    places it: the picture is the physical screen (screen_m) centred offset_x_m along the
    phone's +x from the tracked rectangle's centre; portrait: picture up = +x, right = -y;
    landscape: up = +y (up_plus_y) or -y, right = up x out. Cells outside the grid draw
    (alpha 1). Computed at work_long px on the long side, then resized."""
    h, w = pic_hw
    W, H = alpha.shape[1], alpha.shape[0]
    L, S = rect_m
    k = min(1.0, work_long / float(max(h, w)))
    ph, pw = max(1, int(round(h * k))), max(1, int(round(w * k)))
    pic_w_m = screen_m[0] if landscape else screen_m[1]
    px = pic_w_m / pw                                  # metres per working pixel
    cc, rr = np.meshgrid(np.arange(pw, dtype=np.float32), np.arange(ph, dtype=np.float32))
    right = (cc + 0.5 - pw / 2.0) * px
    up = (ph / 2.0 - (rr + 0.5)) * px
    if not landscape:
        x, y = offset_x_m + up, -right
    elif up_plus_y:
        x, y = offset_x_m + right, up
    else:
        x, y = offset_x_m - right, -up
    mx = ((x + L / 2.0) / L * W - 0.5).astype(np.float32)
    my = ((S / 2.0 - y) / S * H - 0.5).astype(np.float32)
    a = cv2.remap(alpha.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    if (ph, pw) != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    return a


def apply_alpha(rgba: np.ndarray, alpha: np.ndarray, at: tuple[int, int] = (0, 0)) -> np.ndarray:
    """rgba (uint8, straight alpha) with its alpha multiplied by alpha (float [0, 1]) in the
    window starting at at = (row, col) of alpha's size; a copy."""
    out = rgba.copy()
    r, c = at
    h, w = alpha.shape
    win = out[r:r + h, c:c + w, 3]
    win[:] = (win.astype(np.float32) * alpha).astype(np.uint8)
    return out


def up_plus_y(phone_world: np.ndarray, world_up=(0.0, 1.0, 0.0)) -> bool:
    """For a landscape picture: is the picture's up the phone's +y (as fip.display chooses)?"""
    return bool(np.asarray(phone_world)[:3, 1] @ np.asarray(world_up) >= 0)


def shadow_on_plane(pose, height_m: float, viewpoint: np.ndarray, at=(0.0, 0.0)) -> Optional[np.ndarray]:
    """Where a point height_m above the screen (along its normal, over the phone-frame point
    at) hides the screen plane, seen from viewpoint (all in the pose's frame, e.g. the head
    frame); None when the viewpoint is not above the plane on that side."""
    R, t = np.asarray(pose.R), np.asarray(pose.t)
    n = R[:, 2]
    base = t + R @ np.array([at[0], at[1], 0.0])
    P = base + height_m * n
    V = np.asarray(viewpoint, float)
    den = n @ (P - V)
    if abs(den) < 1e-12 or n @ (V - t) <= height_m:
        return None
    return V + (P - V) * ((n @ (t - V)) / den)


@dataclass
class Cut:
    """One finger cut-out: alpha on the grid (1 draw, 0 hole) for the set at t_ns."""
    t_ns: int
    alpha: np.ndarray
    rect_m: tuple[float, float]
    ms: float
    scores: dict = field(default_factory=dict)       # cam -> (score, valid), for looking at
    world: Optional[np.ndarray] = None               # 4x4 world_from_phone of the pose it was made on

    def alpha_for(self, drawn: Optional[np.ndarray]) -> np.ndarray:
        """The alpha in the frame of the drawn pose (4x4 world): turned 180 degrees when the
        drawn pose's +x points the other way (the pose filter holds back a turn the tracker
        made, fip/filter.py)."""
        if drawn is not None and self.world is not None and self.world[:3, 0] @ np.asarray(drawn)[:3, 0] < 0:
            return self.alpha[::-1, ::-1]
        return self.alpha


class FingerCutout:
    """Finger cut-outs from the tracker's poses (fip.live --finger-cutout).

    kind 'window': model is a (modal) segmentation network run on each camera's window
    around the screen, its probability pulled onto the grid (plane_score); 'grid': model is
    the finger net (GridNet) run on each camera's view warped onto the grid (grid_score).
    compute(): one set, synchronously (tools/finger_mask.py). start()/submit()/latest(): a
    worker thread that takes the newest submitted (set, pose) and drops older ones, so the
    tracker never waits for it. prob_fns (cam -> fn(window, scale) -> score, or for 'grid'
    fn(crop) -> score) replace the network, for tests."""

    def __init__(self, model: Optional[str], cams: dict, params: MaskParams = MaskParams(), fuse_mode: str = 'min',
                 max_side: int = 384, lens: Optional[dict] = None, prob_fns: Optional[dict] = None,
                 grid=GRID, keep_scores: bool = False, parallel: bool = True, kind: str = 'grid'):
        if kind not in ('window', 'grid'):
            raise ValueError(f"kind must be 'window' or 'grid', got {kind!r}")
        self.cams, self.kind = cams, kind
        if prob_fns is None:
            if kind == 'grid':
                prob_fns = {k: GridNet(model).screen for k in cams}
            else:
                from .screen_net import ScreenNet
                prob_fns = {k: ScreenNet(model).prob for k in cams}
        self.prob_fns = prob_fns
        self.lens = {k: (v > 0).astype(np.float32) for k, v in (lens or {}).items()}
        # the cameras in parallel: the network's forward pass is most of the cost (about 4 ms
        # a camera for a 200 px window on the Frame, docs/fingers.md) and releases the GIL
        self._pool = ThreadPoolExecutor(max_workers=len(cams)) if parallel and len(cams) > 1 else None
        self.fuse_mode, self.max_side, self.grid = fuse_mode, max_side, grid
        self.keep_scores = keep_scores
        self.mask = FingerMask(params, grid)
        self._cv = threading.Condition()
        self._job = None
        self._latest: Optional[Cut] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self.version = 0

    def compute(self, fs, pose, size, world: Optional[np.ndarray] = None) -> Optional[Cut]:
        t0 = time.perf_counter()

        def one(k):
            f, fn = fs.frames.get(k), self.prob_fns.get(k)
            if f is None or fn is None:
                return k, None
            if self.kind == 'grid':
                return k, grid_score(fn, f.image, self.cams[k], pose, size, self.grid, lens=self.lens.get(k))
            return k, plane_score(fn, f.image, self.cams[k], pose, size, self.grid, max_side=self.max_side,
                                  lens=self.lens.get(k))

        ks = list(self.cams)
        got_all = list(self._pool.map(one, ks)) if self._pool is not None else [one(k) for k in ks]
        scores, by = [], {}
        for k, got in got_all:
            if got is not None:
                scores.append(got)
                by[k] = got
        if not scores:
            self.mask.reset()
            return None
        rect_m = (size[0] * pose.scale, size[1] * pose.scale)
        fused, valid = fuse(scores, self.fuse_mode)
        alpha = self.mask.update(fs.t_ns, fused, valid, rect_m)
        return Cut(fs.t_ns, alpha, rect_m, (time.perf_counter() - t0) * 1000, by if self.keep_scores else {}, world)

    # ---- worker thread

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, fs, pose, size, world: Optional[np.ndarray] = None):
        """Newest wins: a set not yet started is replaced. pose None: lost (the mask's
        smoothing starts afresh, the last cut-out stays until it is stale). world: the
        pose in the world frame (Cut.alpha_for)."""
        with self._cv:
            self._job = (fs, pose, size, world)
            self._cv.notify()

    def latest(self) -> Optional[Cut]:
        with self._cv:
            return self._latest

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
        if self._pool is not None:
            self._pool.shutdown(wait=False)

    def _run(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                fs, pose, size, world = self._job
                self._job = None
            if pose is None:
                self.mask.reset()
                continue
            try:
                cut = self.compute(fs, pose, size, world)
            except Exception as e:                     # optional: never take the overlay down
                import sys
                print('finger cut-out failed: %s' % e, file=sys.stderr)
                cut = None
            if cut is not None:
                with self._cv:
                    self._latest = cut
                    self.version += 1

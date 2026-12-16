"""The AirPlay mirror against the side cameras: where the screen shows what the phone sent,
and where something covers it (tools/mirror_labels.py, docs/recording.md).

On the screen grid (the finger cut-out's convention, ``fip.fingers`` on branch
``t3/finger-occlusion-overlay-mask``: GRID = 224 x 96 cells over the tracked rectangle,
long side horizontal, column 0 at the rectangle's -x end, row 0 at its +y side, cell
centres at (j + 0.5) / W, (i + 0.5) / H):

- ``camera_grid``: one camera's view of the rectangle, every cell projected through the
  KB4 fisheye model (``plane_maps``, as fip.fingers);
- ``mirror_grid``: the mirror picture at the same cells. The picture is the physical
  screen (fip.display.SCREEN_M) placed as fip.display draws it (portrait: picture up = +x,
  right = -y; landscape: up = +y or -y, right = up x out), its centre ``Placement.dx_m``
  along +x from the rectangle's (the detected outline is shorter than the display and
  not centred on it, docs/detection.md), scaled by ``Placement.k``, blurred by
  ``Placement.sigma`` cells (the cameras are much less sharp than the mirror);
- ``Photometric``: mirror grey -> expected camera grey, monotone, fitted per take with
  medians and isotonic regression and refitted without outliers (fingers, glare), plus a
  per-view exposure (a gain on the light before the sensor clips, and an offset). The
  screen saturates in these cameras, so the map is flat at the top; a dark-mode screen
  sits low and a finger over it is brighter. The mirror is compared as light (grey
  linearised with GAMMA) because the optics blur light, not grey values;
- ``label_view``: cells whose camera grey falls outside the expected range (the
  prediction's local min/max over ``tol_mm``, which absorbs a pose a millimetre off and
  the blur, widened by the fit's spread) disagree. Darker, or brighter but not saturated:
  an occluder (a finger, a thumb). Brighter and saturated, in a small patch: glare.
  Specks too small for a finger and disagreeing strips along the outline are left unknown.

Classes: UNKNOWN 0, SCREEN 1, OCCLUDER 2, GLARE 3. As a finger_data-style probability that
the screen is seen (255) or covered (0): SCREEN and GLARE 255, OCCLUDER 0, UNKNOWN 128.

Content agreement (``agreement``): the share of a view's valid cells that agree, and the
correlation of camera and prediction. With the pose turned 180 degrees (the camera grid
turned, ``flipped``) the picture lands upside down and agrees less where the content is
not symmetric: what tells the front, the top, and catches the live tracker's flips.

No torch: numpy and OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from .display import SCREEN_M

GRID = (224, 96)            # as fip.fingers.GRID: (columns along +x, rows along y)
GAMMA = 2.2                 # the display's light is about linear in (grey / 255)^GAMMA

UNKNOWN, SCREEN, OCCLUDER, GLARE = 0, 1, 2, 3
PROB = np.array([128, 255, 0, 255], np.uint8)       # class -> "screen seen" probability, 0..255


# ---- the screen grid (the same sampling as fip.fingers.plane_points / plane_maps)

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
    projection on a lattice of about every step-th cell, bilinear in between."""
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


def camera_grid(img: np.ndarray, cam, pose, size, grid=GRID, lens: Optional[np.ndarray] = None,
                margin: float = 1.0) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The camera's grey at the grid's cells (float32) and which cells are valid (inside the
    image by margin px, and inside the lens mask when given), or None."""
    maps = plane_maps(cam, pose, size, grid)
    if maps is None:
        return None
    mx, my = maps
    h, w = img.shape[:2]
    valid = (mx >= margin) & (my >= margin) & (mx <= w - 1 - margin) & (my <= h - 1 - margin)
    if not valid.any():
        return None
    v = cv2.remap(img.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if lens is not None:
        lv = cv2.remap((lens > 0).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid &= lv > 0.5
    return v, valid


# ---- the mirror on the grid

@dataclass(frozen=True)
class Placement:
    """The mirror picture on the tracked rectangle. dx_m None: the display's top edge on the
    rectangle's +x edge (fip.display.anchored_offset without the island)."""
    dx_m: Optional[float] = None    # picture centre along the phone's +x from the rectangle's, m
    dy_m: float = 0.0               # along +y, m
    k: float = 1.0                  # picture size / SCREEN_M
    sigma: float = 1.0              # Gaussian blur of the mirror on the grid, cells

    def dx(self, rect_m) -> float:
        return rect_m[0] / 2 - SCREEN_M[0] / 2 if self.dx_m is None else self.dx_m


def picture_maps(mirror_hw, rect_m, place: Placement, up_plus_y: bool = True, grid=GRID,
                 screen_m=SCREEN_M) -> tuple[np.ndarray, np.ndarray]:
    """Mirror pixel coordinates (mapx, mapy) of the grid's cells (as fip.fingers.picture_alpha
    places the picture, inverted). Portrait when the mirror is taller than wide."""
    W, H = grid
    h, w = mirror_hw
    L, S = rect_m
    xs = (np.arange(W, dtype=np.float64) + 0.5) / W * L - L / 2
    ys = S / 2 - (np.arange(H, dtype=np.float64) + 0.5) / H * S
    x, y = np.meshgrid(xs, ys)
    x = x - place.dx(rect_m)
    y = y - place.dy_m
    long_m, short_m = screen_m[0] * place.k, screen_m[1] * place.k
    if h >= w:                                   # portrait: up = +x, right = -y
        right, up = -y, x
        pw, ph = short_m, long_m
    elif up_plus_y:                              # landscape, up = +y: right = +x
        right, up = x, y
        pw, ph = long_m, short_m
    else:                                        # landscape, up = -y: right = -x
        right, up = -x, -y
        pw, ph = long_m, short_m
    u = (right / pw + 0.5) * w - 0.5
    v = (0.5 - up / ph) * h - 0.5
    return u.astype(np.float32), v.astype(np.float32)


def linear(mirror: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Mirror grey -> the screen's light, on a 0..255 scale. Blurring (the cameras' optics,
    a cell's area) mixes light, not grey values: a thin dark stroke on white mostly vanishes
    in a camera that saturates on white."""
    return (255.0 * (mirror.astype(np.float32) / 255.0) ** gamma).astype(np.float32)


def mirror_grid(mirror: np.ndarray, rect_m, place: Placement, up_plus_y: bool = True,
                grid=GRID, gamma: float = GAMMA) -> tuple[np.ndarray, np.ndarray]:
    """The mirror's light (linear, 0..255) at the grid's cells (float32, blurred by
    place.sigma cells) and which cells lie on the picture."""
    mx, my = picture_maps(mirror.shape[:2], rect_m, place, up_plus_y, grid)
    h, w = mirror.shape[:2]
    on = (mx >= -0.5) & (my >= -0.5) & (mx <= w - 0.5) & (my <= h - 0.5)
    # the grid cell is about 0.65 mm and a 320 px mirror pixel about 0.5 mm: area-sample by
    # pre-blurring the picture to the cell size before the point lookup
    cell_px = rect_m[0] / grid[0] * max(h, w) / (SCREEN_M[0] * place.k)
    m = linear(mirror, gamma)
    if cell_px > 1.2:
        m = cv2.GaussianBlur(m, (0, 0), 0.5 * cell_px)
    v = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if place.sigma > 0:
        v = cv2.GaussianBlur(v, (0, 0), place.sigma)
    return v, on


# ---- photometric map

def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression by pool-adjacent-violators."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        vals.append(yi)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            wsum = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / max(wsum, 1e-12)
            c = cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v], [wsum], [c]
    return np.repeat(vals, cnt)


@dataclass
class Photometric:
    """Expected camera grey and its spread for each mirror grey (0..255)."""
    lut: np.ndarray                  # 256 float32
    spread: np.ndarray               # 256 float32: robust sigma of the camera around lut
    n: int = 0                       # cells it was fitted on

    def __call__(self, m: np.ndarray) -> np.ndarray:
        return np.interp(m, np.arange(256), self.lut).astype(np.float32)

    def predict(self, m: np.ndarray, a: float = 1.0, b: float = 0.0) -> np.ndarray:
        """Expected camera grey for light m with the view's gain a and offset b. Both act
        before the sensor clips: where the map is saturated (its top) it stays saturated."""
        p = self(a * m)
        top = float(self.lut[-1])
        if top >= 240.0:
            return np.clip(np.where(p >= top - 2.0, p, p + b), 0, 255).astype(np.float32)
        return np.clip(p + b, 0, 255).astype(np.float32)

    def sigma(self, m: np.ndarray) -> np.ndarray:
        return np.interp(m, np.arange(256), self.spread).astype(np.float32)

    def to_json(self) -> dict:
        return dict(lut=np.round(self.lut, 2).tolist(), spread=np.round(self.spread, 2).tolist(), n=self.n)

    @classmethod
    def identity(cls) -> 'Photometric':
        return cls(np.arange(256, dtype=np.float32), np.full(256, 8.0, np.float32))


def fit_photometric(m: np.ndarray, c: np.ndarray, bin_w: int = 8, iters: int = 3, k: float = 3.0,
                    floor: float = 10.0, min_count: int = 30) -> Photometric:
    """Monotone mirror grey -> camera grey from paired cells (1-D arrays), robust to the
    cells that disagree (fingers, glare: a minority): per bin of mirror grey the median
    camera grey, made non-decreasing (isotonic, weighted by counts), then refitted without
    the cells further than k robust sigmas (at least floor) from it."""
    m = np.asarray(m, np.float32).ravel()
    c = np.asarray(c, np.float32).ravel()
    keep = np.ones(m.size, bool)
    edges = np.arange(0, 256 + bin_w, bin_w)
    centres = (edges[:-1] + edges[1:]) / 2 - 0.5
    lut = np.arange(256, dtype=np.float32)
    spread = np.full(256, floor, np.float32)
    for _ in range(max(1, iters)):
        b = np.clip((m[keep] // bin_w).astype(int), 0, len(centres) - 1)
        cc = c[keep]
        med = np.full(len(centres), np.nan)
        mad = np.full(len(centres), np.nan)
        cnt = np.bincount(b, minlength=len(centres))
        for j in np.nonzero(cnt >= min_count)[0]:
            v = cc[b == j]
            med[j] = np.median(v)
            mad[j] = 1.4826 * np.median(np.abs(v - med[j]))
        ok = ~np.isnan(med)
        if not ok.any():
            break
        iso = _pav(med[ok], cnt[ok].astype(float))
        lut = np.clip(np.interp(np.arange(256), centres[ok], iso), 0, 255).astype(np.float32)
        sp = np.interp(np.arange(256), centres[ok], np.maximum(mad[ok], 1.0)).astype(np.float32)
        spread = sp
        r = c - np.interp(m, np.arange(256), lut)
        keep = np.abs(r) <= np.maximum(k * np.interp(m, np.arange(256), spread), floor)
    return Photometric(lut, spread, int(keep.sum()))


def view_gain(c: np.ndarray, m: np.ndarray, sel: np.ndarray, phot: 'Photometric', gains=None,
              offset: float = 40.0, sat: float = 250.0, min_cells: int = 150) -> tuple[float, float]:
    """The view's exposure: gain a on the light and offset b, c ~ phot.predict(m, a, b), over
    the selected cells (the camera's auto exposure moves between sets). Both act before
    the sensor clips, so a saturated white stays saturated. For each a on a grid, b is the
    median residual of the unsaturated cells (within +-offset); the pair with the least
    median absolute residual wins (robust to fingers and glare)."""
    if sel.sum() < min_cells:
        return 1.0, 0.0
    cs, ms = c[sel], m[sel]
    if gains is None:
        gains = np.arange(0.7, 1.401, 0.025)
    best = (np.inf, 1.0, 0.0)
    for a in gains:
        p = phot(a * ms)
        un = (p < sat) & (cs < sat)
        b = float(np.clip(np.median(cs[un] - p[un]), -offset, offset)) if un.sum() >= min_cells // 3 else 0.0
        r = float(np.median(np.abs(cs - phot.predict(ms, a, b))))
        if r < best[0] - 1e-6 or (abs(r - best[0]) <= 1e-6 and abs(a - 1) < abs(best[1] - 1)):
            best = (r, float(a), b)
    return best[1], best[2]


# ---- labels

@dataclass
class LabelParams:
    align_mm: float = 2.5         # per view, the mirror is shifted by up to this to fit the camera best
    align_step_mm: float = 0.33   # ... in steps of this (the pose is a millimetre or two off)
    sigmas: tuple = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)   # ... and blurred by the best of these (cells): the
                                  # cameras' blur on the grid depends on distance and angle
    tol_mm: float = 0.7           # then the prediction's min/max over this radius bounds the camera
    k: float = 3.0                # ... widened by k robust sigmas of the photometric fit
    floor: float = 14.0           # ... at least this much grey
    cap: float = 45.0             # ... at most this much (blurred text edges inflate the spread)
    tex_mm: float = 3.0           # window of the texture test: where the prediction varies (local
    tex_min: float = 20.0         # std over tex_min) and the camera much less (under tex_ratio of
    tex_ratio: float = 0.5        # it), something smooth covers the content (a finger over text)
    sat: float = 235.0            # brighter than this and than expected, in a small patch: glare
    glare_max_mm2: float = 60.0   # a larger bright disagreement is an occluder (a lit finger)
    min_area_mm2: float = 25.0    # smaller occluder patches are left unknown
    band_mm: float = 3.0          # along the outline a disagreement alone doesn't count
    join_mm: float = 1.5          # disagreeing fragments this close are one patch
    from_edge: bool = True        # an occluder reaches the outline (or the view's edge): a finger
                                  # comes in from off the screen
    gain: bool = True             # per-view gain and offset


@dataclass
class ViewLabel:
    cls: np.ndarray               # H x W uint8: UNKNOWN, SCREEN, OCCLUDER, GLARE
    pred: np.ndarray              # H x W float32: expected camera grey
    resid: np.ndarray             # H x W float32: how far outside the expected range (signed)
    gain: tuple[float, float]
    shift_mm: tuple[float, float]  # the mirror's shift that fitted best, (along +x, along -y rows)
    sigma: float                   # the blur that fitted best, cells
    agree: float                  # SCREEN cells / valid cells
    ncc: float                    # correlation of camera and prediction over valid cells
    informative: bool             # the prediction varies enough to tell anything

    @property
    def prob(self) -> np.ndarray:
        return PROB[self.cls]


def _ellipse(rx: int, ry: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(rx, 0) + 1, 2 * max(ry, 0) + 1))


def ncc(a: np.ndarray, b: np.ndarray, sel: np.ndarray) -> float:
    if sel.sum() < 50:
        return 0.0
    x, y = a[sel].astype(np.float64), b[sel].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 1e-9 else 0.0


def shift_grid(a: np.ndarray, dx: float, dy: float, border: float) -> np.ndarray:
    """a moved by (dx, dy) cells (sub-cell, bilinear); cells from outside take border."""
    if dx == 0 and dy == 0:
        return a
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(a.astype(np.float32), M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def align_view(c: np.ndarray, valid: np.ndarray, m0: np.ndarray, on: np.ndarray, phot: Photometric, rect_m,
               max_mm: float, step_mm: float, sigmas=(1.0,), sigma0: float = 1.0,
               grid=GRID) -> tuple[np.ndarray, np.ndarray, tuple[float, float], float]:
    """The unblurred mirror grid m0 shifted (up to max_mm, in step_mm) and blurred (the best
    of sigmas, cells) to correlate best with the camera (through the photometric map;
    correlation ignores gain and offset). A whole-view shift takes up most of a pose's error
    over the small screen; the blur differs with the phone's distance and angle. Shift
    searched at sigma0, then the blur, then the shift again by a step around it. Returns
    (m, on, (dx, dy) cells, sigma)."""
    W, H = grid

    def blur(sg):
        return cv2.GaussianBlur(m0, (0, 0), sg) if sg > 0 else m0

    def best_shift(p, cands):
        best = (-2.0, 0.0, 0.0)
        for dx, dy in cands:
            ps = shift_grid(p, dx, dy, -1.0)
            sc = ncc(c, ps, valid & (ps >= 0))
            if sc > best[0] + 1e-9:
                best = (sc, dx, dy)
        return best

    sx, sy = step_mm / (rect_m[0] * 1000 / W), step_mm / (rect_m[1] * 1000 / H)
    n = int(round(max_mm / step_mm)) if max_mm > 0 else 0
    grid_c = [(ix * sx, iy * sy) for iy in range(-n, n + 1) for ix in range(-n, n + 1)]
    sc, dx, dy = best_shift(phot(blur(sigma0)), grid_c)
    sg_best = (sc, sigma0)
    for sg in sigmas:
        if sg == sigma0:
            continue
        ps = shift_grid(phot(blur(sg)), dx, dy, -1.0)
        v = ncc(c, ps, valid & (ps >= 0))
        if v > sg_best[0] + 1e-9:
            sg_best = (v, sg)
    sg = sg_best[1]
    if n:
        _, dx, dy = best_shift(phot(blur(sg)), [(dx + a * sx, dy + b * sy) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    m = blur(sg)
    return (shift_grid(m, dx, dy, 0.0), shift_grid(on.astype(np.float32), dx, dy, 0.0) > 0.5, (dx, dy), sg)


def label_view(c: np.ndarray, valid: np.ndarray, m0: np.ndarray, on: np.ndarray, phot: Photometric, rect_m,
               params: LabelParams = LabelParams(), sigma0: float = 1.0, grid=GRID) -> ViewLabel:
    """Classes for one camera's view on the grid: c the camera grid, m0 the mirror grid
    (light, not blurred: mirror_grid with a Placement of sigma 0), on where the picture
    covers the cell; sigma0 the take's blur, where the per-view search starts."""
    W, H = grid
    m, on, (sdx, sdy), sg = align_view(c, valid, m0, on, phot, rect_m, params.align_mm, params.align_step_mm,
                                       params.sigmas, sigma0, grid)
    v = valid & on
    a, b = view_gain(c, m, v, phot) if params.gain else (1.0, 0.0)
    pred = phot.predict(m, a, b)
    mm_x, mm_y = rect_m[0] * 1000 / W, rect_m[1] * 1000 / H
    ker = _ellipse(int(round(params.tol_mm / mm_x)), int(round(params.tol_mm / mm_y)))
    sig = np.clip(params.k * phot.sigma(a * m), params.floor, max(params.cap, params.floor))
    lo = cv2.erode(pred, ker) - cv2.dilate(sig, ker)
    hi = cv2.dilate(pred, ker) + cv2.dilate(sig, ker)
    resid = np.where(c < lo, c - lo, np.where(c > hi, c - hi, 0.0)).astype(np.float32)
    resid[~v] = 0.0
    bright = resid > 0
    dark = resid < 0
    # texture the mirror shows and the camera doesn't: inside dense text the envelope spans
    # black to white, and a grey finger falls within it
    kx = max(3, 2 * int(round(params.tex_mm / mm_x / 2)) + 1)
    ky = max(3, 2 * int(round(params.tex_mm / mm_y / 2)) + 1)

    def local_std(a):
        mu = cv2.blur(a, (kx, ky))
        return np.sqrt(np.maximum(cv2.blur(a * a, (kx, ky)) - mu * mu, 0))
    sp, sc = local_std(pred), local_std(c.astype(np.float32))
    flat = v & (sp > params.tex_min) & (sc < params.tex_ratio * sp) & (c < params.sat)
    dark |= flat
    cell_mm2 = mm_x * mm_y
    bx, by = int(round(params.band_mm / mm_x)), int(round(params.band_mm / mm_y))
    inner = np.zeros((H, W), bool)
    inner[by:H - by, bx:W - bx] = True
    # where a finger comes in: next to the band along the outline, or next to where the view
    # is cut (image or lens edge); a finger's patch reaches it, as the hand is off the screen
    entry = (cv2.dilate((~inner | ~v).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & inner
    # glare: brighter than expected and saturated, in a small patch
    glare = np.zeros((H, W), bool)
    hot = bright & (c >= params.sat)
    if hot.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
        small = np.zeros(n, bool)
        small[1:] = st[1:, cv2.CC_STAT_AREA] * cell_mm2 <= params.glare_max_mm2
        glare = small[lab]
    occ = (dark | (bright & ~glare)).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    # fragments of one finger (cut where it crosses content the tests can't judge) are one
    # patch when within join_mm of each other; areas count the disagreeing cells only
    core = occ & inner
    jx, jy = int(round(params.join_mm / mm_x)), int(round(params.join_mm / mm_y))
    joined = cv2.dilate(core.astype(np.uint8), _ellipse(jx, jy)) > 0 if (jx or jy) else core
    n, lab, st, _ = cv2.connectedComponentsWithStats((joined & inner).astype(np.uint8), connectivity=8)
    lab = np.where(core, lab, 0)
    keep = np.zeros(n, bool)
    if n > 1:
        area = np.bincount(lab.ravel(), minlength=n)
        st = st.copy()
        st[:, cv2.CC_STAT_AREA] = area
        big = st[:, cv2.CC_STAT_AREA] * cell_mm2 >= params.min_area_mm2
        touches = np.bincount(lab[entry], minlength=n) > 0 if params.from_edge else np.ones(n, bool)
        keep[1:] = big[1:] & touches[1:]
        # an isolated, small, brighter patch (not reaching the outline): glare that doesn't saturate
        res_sum = np.bincount(lab.ravel(), weights=resid.ravel(), minlength=n)
        iso_bright = ~touches & (res_sum > 0) & (st[:, cv2.CC_STAT_AREA] * cell_mm2 <= params.glare_max_mm2)
        iso_bright[0] = False
        glare |= iso_bright[lab]
    kept = keep[lab] & core
    if kept.any() and (jx or jy):                   # the gaps between a finger's fragments
        kept |= (cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(jx, jy)) > 0) & v & inner
    if kept.any() and (bx > 0 or by > 0):          # a kept patch takes its part in the band
        reach = cv2.dilate(kept.astype(np.uint8), _ellipse(bx + 1, by + 1)) > 0
        kept |= occ & ~inner & reach
    cls = np.full((H, W), SCREEN, np.uint8)
    cls[(occ | bright | dark) & ~kept & ~glare] = UNKNOWN
    cls[glare & ~kept] = GLARE
    cls[kept] = OCCLUDER
    cls[~v] = UNKNOWN
    nv = int(v.sum())
    agree = float((cls == SCREEN).sum() / nv) if nv else 0.0
    informative = bool(nv > 200 and np.std(pred[v]) > 6.0)
    shift_mm = (sdx * mm_x, sdy * mm_y)
    return ViewLabel(cls, pred, resid, (a, b), shift_mm, sg, agree, ncc(c, pred, v), informative)


def flipped(c: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The camera grid of the same rectangle turned 180 degrees about its normal
    (fip.pose.Pose.flipped): cell (i, j) becomes (H-1-i, W-1-j)."""
    return c[::-1, ::-1], valid[::-1, ::-1]


# ---- per take: latency, placement, photometric fit

@dataclass
class View:
    cam: str
    c: np.ndarray                 # camera grid, float32
    valid: np.ndarray


@dataclass
class SetViews:
    i: int
    t_ns: int
    rect_m: tuple[float, float]
    views: list[View]
    up_plus_y: Optional[bool] = None     # landscape: is the picture's up the phone's +y (None: unknown)
    extra: dict = field(default_factory=dict)


MirrorFn = Callable[[int], Optional[tuple[int, np.ndarray]]]     # t_ns -> (mirror t_ns, grey) shown then


class MirrorGrids:
    """Cache of mirror grids by (set, mirror frame, placement)."""

    def __init__(self, mirror_fn: MirrorFn):
        self.fn = mirror_fn
        self.cache: dict = {}

    def get(self, s: SetViews, t_ns: int, place: Placement, up_plus_y: Optional[bool] = None):
        got = self.fn(t_ns)
        if got is None:
            return None
        tm, img = got
        up = s.up_plus_y if up_plus_y is None else up_plus_y
        up = True if up is None else up
        key = (s.i, tm, place, up)
        if key not in self.cache:
            if len(self.cache) > 20000:
                self.cache.clear()
            self.cache[key] = (tm,) + mirror_grid(img, s.rect_m, place, up)
        return self.cache[key]


def content_score(sets: Sequence[SetViews], grids: MirrorGrids, latency_ns: int, place: Placement,
                  min_std: float = 8.0) -> tuple[float, int]:
    """Mean correlation of camera and (blurred) mirror grids over the views whose mirror
    content varies (min_std), and how many views that was. Correlation is unchanged by any
    gain and offset, and a saturating monotone map keeps it high, so it needs no
    photometric fit: what latency and placement are searched with."""
    vals = []
    for s in sets:
        g = grids.get(s, s.t_ns + latency_ns, place)
        if g is None:
            continue
        _, m, on = g
        for v in s.views:
            sel = v.valid & on
            if sel.sum() < 200 or np.std(m[sel]) < min_std or np.std(v.c[sel]) < 2.0:
                continue
            vals.append(ncc(v.c, m, sel))
    return (float(np.mean(vals)) if vals else float('nan')), len(vals)


def estimate_latency(sets, grids: MirrorGrids, place: Placement, lo_ms: float = -100.0, hi_ms: float = 500.0,
                     step_ms: float = 5.0) -> tuple[float, list[tuple[float, float, int]]]:
    """The latency (ms, mirror arrival minus the time the phone showed it) that makes the
    cameras agree best with the mirror, and the score curve [(ms, score, views)]."""
    curve = []
    for ms in np.arange(lo_ms, hi_ms + 1e-9, step_ms):
        sc, n = content_score(sets, grids, int(ms * 1e6), place)
        curve.append((float(ms), sc, n))
    ok = [c for c in curve if np.isfinite(c[1])]
    if not ok:
        return float('nan'), curve
    best = max(ok, key=lambda c: c[1])
    return best[0], curve


def estimate_placement(sets, grids: MirrorGrids, latency_ns: int, start: Placement = Placement(),
                       rect_m=(0.146, 0.070), passes: int = 2) -> tuple[Placement, float]:
    """Placement (dx, dy, k, sigma) by coordinate search on content_score."""
    p = replace(start, dx_m=start.dx(rect_m))
    best = content_score(sets, grids, latency_ns, p)[0]
    if not np.isfinite(best):
        return p, best
    axes = [('dx_m', 0.001, 10), ('dy_m', 0.0005, 6), ('k', 0.01, 6), ('sigma', 0.5, 6)]
    for _ in range(passes):
        for name, step, span in axes:
            base = getattr(p, name)
            for d in np.arange(-span, span + 1) * step:
                q = replace(p, **{name: base + d})
                if name == 'sigma' and q.sigma < 0:
                    continue
                sc = content_score(sets, grids, latency_ns, q)[0]
                if np.isfinite(sc) and sc > best + 1e-6:
                    best, p_new = sc, q
                    p = p_new
            # keep searching around the new value on the next pass
    return p, best


def fit_take(sets, grids: MirrorGrids, latency_ns: int, place: Placement, rounds: int = 2,
             max_cells: int = 400_000, seed: int = 0, params: Optional[LabelParams] = None) -> Photometric:
    """The take's photometric map from paired cells of the sample sets, with per-view gain
    taken out between rounds. With params, a last round on the views aligned and blurred
    per view (align_view) as label_view will use them: without, the misfit of blurred
    text edges inflates the spread."""
    rng = np.random.default_rng(seed)
    pairs = []
    p0 = replace(place, sigma=0.0)
    for s in sets:
        g = grids.get(s, s.t_ns + latency_ns, p0)
        if g is None:
            continue
        _, m0, on = g
        m = cv2.GaussianBlur(m0, (0, 0), place.sigma) if place.sigma > 0 else m0
        for v in s.views:
            sel = v.valid & on
            if sel.sum() >= 200:
                pairs.append([m, v.c, sel, m0, on, v.valid, s.rect_m])
    if not pairs:
        return Photometric.identity()

    def fit(pairs, gains):
        ms, cs = [], []
        for (m, c, sel, *_), (a, b) in zip(pairs, gains):
            ms.append(np.clip(a * m[sel], 0, 255))
            cc = c[sel]
            cs.append(np.where(cc < 250.0, cc - b, cc))      # the offset acts before the sensor clips
        M, C = np.concatenate(ms), np.concatenate(cs)
        if M.size > max_cells:
            idx = rng.choice(M.size, max_cells, replace=False)
            M, C = M[idx], C[idx]
        return fit_photometric(M, C)

    gains = [(1.0, 0.0)] * len(pairs)
    phot = Photometric.identity()
    for _ in range(max(1, rounds)):
        phot = fit(pairs, gains)
        gains = [view_gain(c, m, sel, phot) for m, c, sel, *_ in pairs]
    if params is not None:
        for pr in pairs:
            m, c, sel, m0, on, valid, rect_m = pr
            ma, ona, _, _ = align_view(c, valid, m0, on, phot, rect_m, params.align_mm, params.align_step_mm,
                                       params.sigmas, place.sigma)
            pr[0], pr[2] = ma, valid & ona
        gains = [view_gain(c, m, sel, phot) for m, c, sel, *_ in pairs]
        for _ in range(max(1, rounds)):
            phot = fit(pairs, gains)
            gains = [view_gain(c, m, sel, phot) for m, c, sel, *_ in pairs]
    return phot

"""Lit-screen candidates in one camera image: bright, solid, four-sided patches with sub-pixel
corners.

The screen comes in two looks (docs/measurements.md): held near the face it is a
near-saturated quad; further away or at a grazing angle it is mid grey with its content
showing. One global threshold handles neither well, so the image is thresholded at a few
levels, each binary image is closed (fills icons and text), and every closed patch whose
outline is a convex quadrilateral is a candidate. Patches found at several levels are
merged, keeping the best-fitting one.

Corners: four lines are fitted to the straight parts of the outline (the rounded corners
left out) and intersected, giving the tangent rectangle of the rounded outline. The
threshold's outline depends on the threshold (a saturated core at 220 measured 139 x 66 mm
where a lower one gave about 162 x 78, docs/measurements.md), so each side is then moved
to where the brightness crosses halfway between the screen and its surroundings, measured
on profiles across the side (``refine_edges``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

LEVELS = (100, 140, 180, 220, 245)   # 245: a saturated screen in a bright (IR-lit, near) hand
MIN_AREA = 250            # px: about a 160 mm phone at 1.5 m in the side cameras
MAX_AREA = 120_000
MIN_SOLIDITY = 0.80        # a thumb across the outline notches it (docs/detection.md)
MAX_ASPECT = 4.0          # long/short side in the image (the phone is 2.1; foreshortening)


@dataclass
class Candidate:
    corners: np.ndarray            # (4,2) float, clockwise in the image (y down)
    level: int
    area: float
    solidity: float
    fit_px: float                  # rms distance of the outline's straight parts to the quad
    mean_in: float
    mean_ring: float
    sat: float
    centre: np.ndarray = field(init=False)

    def __post_init__(self):
        self.centre = self.corners.mean(axis=0)

    @property
    def sides(self) -> np.ndarray:
        return np.linalg.norm(self.corners - np.roll(self.corners, -1, axis=0), axis=1)

    @property
    def size(self) -> float:
        return float(np.sqrt(max(self.area, 1.0)))


def _line_intersect(l1, l2):
    """Lines as (vx, vy, x0, y0)."""
    (a, b, x1, y1), (c, d, x2, y2) = l1, l2
    den = a * d - b * c
    if abs(den) < 1e-9:
        return None
    s = ((x2 - x1) * d - (y2 - y1) * c) / den
    return np.array([x1 + s * a, y1 + s * b])


def clockwise(q: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise in an image with y down (positive shoelace sum)."""
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    return q[np.argsort(ang)]


def fit_quad(contour: np.ndarray):
    """(corners (4,2), rms px) for a closed outline, or None if it isn't four-sided."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in (0.02, 0.035, 0.05, 0.07, 0.09):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(4, 2).astype(float)
            break
        if len(a) < 4:
            break
    if approx is None:
        return None
    approx = clockwise(approx)
    pts = contour.reshape(-1, 2).astype(float)
    lines, used = [], []
    for k in range(4):
        a, b = approx[k], approx[(k + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 4:
            return None
        u = ab / L
        rel = pts - a
        s = rel @ u
        d = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        keep = (s > 0.2 * L) & (s < 0.8 * L) & (d < max(2.0, 0.08 * L))
        if keep.sum() < 4:
            return None
        sel = pts[keep]
        lines.append(cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
        used.append(sel)
    corners = []
    for k in range(4):
        p = _line_intersect(lines[k - 1], lines[k])
        if p is None:
            return None
        corners.append(p)
    corners = np.array(corners)
    # the intersection of side k-1 and k is the corner at approx[k]
    if np.max(np.linalg.norm(corners - approx, axis=1)) > 0.25 * np.sqrt(cv2.contourArea(hull)):
        return None
    res = []
    for (vx, vy, x0, y0), sel in zip(lines, used):
        res.append(np.abs((sel[:, 0] - x0) * vy - (sel[:, 1] - y0) * vx))
    rms = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
    return clockwise(corners), rms


def refine_edges(img: np.ndarray, corners: np.ndarray, half: float = 10.0, n: int = 16):
    """Corners after moving each side to its half-level crossing, or the input if that fails.
    half: profile half-length in px (clipped to a third of the shorter side)."""
    out = find_edges(img, corners, half, n)
    return corners if out is None else out


def _side_points(img: np.ndarray, a: np.ndarray, b: np.ndarray, centre: np.ndarray,
                 steps: np.ndarray, n: int, min_step: float):
    """Half-level crossings across the side a-b: (points (k,2), outward unit normal). A
    profile counts where it steps down from inside to outside by min_step or more."""
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    nrm = np.array([u[1], -u[0]])
    if (centre - a) @ nrm > 0:
        nrm = -nrm                             # outward
    # all n profiles of this side at once: rows = profiles, columns = steps outward
    p0 = a[None] + np.linspace(0.2, 0.8, n)[:, None] * (b - a)[None]               # (n,2)
    xy = (p0[:, None, :] + steps[None, :, None] * nrm[None, None, :]).astype(np.float32)
    prof = cv2.remap(img, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(float)                    # (n, m)
    q = prof.shape[1] // 4
    inside = np.median(prof[:, :q], axis=1)
    outside = np.median(prof[:, -q:], axis=1)
    mid = (inside + outside) / 2
    cross = (prof[:, :-1] >= mid[:, None]) & (prof[:, 1:] < mid[:, None])            # (n, m-1)
    dist = np.where(cross, np.abs(steps[None, :-1]), np.inf)
    j = np.argmin(dist, axis=1)
    good = (inside - outside >= min_step) & np.isfinite(dist[np.arange(n), j])
    pts = []
    for i in np.nonzero(good)[0]:
        jj = j[i]
        s0 = steps[jj] + (prof[i, jj] - mid[i]) / (prof[i, jj] - prof[i, jj + 1]) * (steps[jj + 1] - steps[jj])
        pts.append(p0[i] + s0 * nrm)
    return np.array(pts, np.float64).reshape(-1, 2), nrm


def _profile_steps(c: np.ndarray, half: float) -> tuple[float, np.ndarray]:
    sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    half = float(min(half, max(3.0, sides.min() / 3)))
    return half, np.linspace(-half, half, int(4 * half) + 1)


def _all_four(c: np.ndarray, pts: list, half: float):
    """find_edges' result from each side's crossings, or None."""
    lines = [cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel() for p in pts]
    out = []
    for k in range(4):
        q = _line_intersect(lines[k - 1], lines[k])
        if q is None:
            return None
        out.append(q)
    out = np.array(out)
    if np.max(np.linalg.norm(out - c, axis=1)) > half * 1.5:
        return None
    return clockwise(out)


def find_edges(img: np.ndarray, corners: np.ndarray, half: float = 10.0, n: int = 16,
               min_points: int = 5, min_step: float = 20.0):
    """Like refine_edges, but None unless all four sides were found: at least min_points of
    the n profiles across each side step down by min_step or more from inside to outside."""
    c = clockwise(corners.astype(float))
    centre = c.mean(axis=0)
    half, steps = _profile_steps(c, half)
    pts = []
    for k in range(4):
        p, _ = _side_points(img, c[k], c[(k + 1) % 4], centre, steps, n, min_step)
        if len(p) < min_points:
            return None
        pts.append(p)
    return _all_four(c, pts, half)


@dataclass
class EdgeFit:
    """refine_sides' result: the corners, which sides were moved onto an edge, and how
    ('all4': find_edges' result; 'partial': some sides; 'none': no side, the input's lines
    moved by unrefined_shift)."""
    corners: np.ndarray
    sides: tuple
    path: str


def refine_sides(img: np.ndarray, corners: np.ndarray, half: float = 6.0, n: int = 16,
                 min_points: int = 10, min_step: float = 40.0, max_shift: float = 4.0,
                 inlier_px: float = 1.0, max_rms: float = 0.5,
                 unrefined_shift: float = 0.0) -> EdgeFit:
    """Move each side of a network's quad onto the screen's edge where that side shows one.

    Where all four sides show the step find_edges needs, its result is returned unchanged
    (path 'all4'). Otherwise each side on its own: its half-level crossings (the same edge
    as find_edges: brighter inside, a step of min_step or more, at least min_points of the n
    profiles) are fitted with a line, kept only if

    - at least min_points crossings lie within inlier_px of it and their rms is under
      max_rms px (a finger or glare across part of the side breaks the line), and
    - it lies within max_shift px of the input side at both ends (a finger lying along the
      side further in than that is refused; on screens where all four sides refine, 4-8% of
      the sides' ends move more than 4 px, docs/detection.md).

    The other sides keep the input's line, moved inwards by unrefined_shift px (the
    segmentation mask's outline lies about 0.9 px outside the edge; the corner network's
    has no measurable offset). Corners are the intersections of adjacent lines. The
    profiles' choice of edge (a bright-to-dark step, not the strongest gradient of either
    sign) is measured in docs/detection.md: dark-to-bright edges were almost never there."""
    c = clockwise(corners.astype(float))
    centre = c.mean(axis=0)
    half, steps = _profile_steps(c, half)
    pts = [_side_points(img, c[k], c[(k + 1) % 4], centre, steps, n, min_step) for k in range(4)]
    if all(len(p) >= min_points for p, _ in pts):
        out = _all_four(c, [p for p, _ in pts], half)
        if out is not None:
            return EdgeFit(out, (True,) * 4, 'all4')
    lines, sides = [], []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        p, nrm = pts[k]
        line = None
        if len(p) >= min_points:
            vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            res = np.abs((p[:, 0] - x0) * vy - (p[:, 1] - y0) * vx)
            inl = p[res <= inlier_px]
            if len(inl) >= min_points:
                vx, vy, x0, y0 = cv2.fitLine(inl.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                rms = float(np.sqrt(np.mean(((inl[:, 0] - x0) * vy - (inl[:, 1] - y0) * vx) ** 2)))
                # the fitted line's offset from the input side, along its normal, at both ends
                d = [_offset_along(np.array([x0, y0]), np.array([vx, vy]), e, nrm) for e in (a, b)]
                if rms <= max_rms and all(x is not None and abs(x) <= max_shift for x in d):
                    line = np.array([vx, vy, x0, y0])
        sides.append(line is not None)
        if line is None:
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            p0 = a - unrefined_shift * nrm
            line = np.array([u[0], u[1], p0[0], p0[1]])
        lines.append(line)
    if not any(sides) and unrefined_shift == 0.0:
        return EdgeFit(c, (False,) * 4, 'none')
    out = []
    for k in range(4):
        q = _line_intersect(lines[k - 1], lines[k])
        if q is None:
            return EdgeFit(c, (False,) * 4, 'none')
        out.append(q)
    out = np.array(out)
    # two lines each within max_shift of the input move their corner by more only at a
    # sharp angle; refuse that rather than extrapolate
    if np.max(np.linalg.norm(out - c, axis=1)) > 2.5 * max_shift + abs(unrefined_shift):
        return EdgeFit(c, (False,) * 4, 'none')
    return EdgeFit(clockwise(out), tuple(sides), 'partial' if any(sides) else 'none')


def _offset_along(p0: np.ndarray, v: np.ndarray, e: np.ndarray, nrm: np.ndarray):
    """Signed distance s along nrm from e to the line p0 + t v (None if parallel to nrm)."""
    # e + s nrm = p0 + t v  ->  [nrm, -v] [s, t]^T = p0 - e
    A = np.array([[nrm[0], -v[0]], [nrm[1], -v[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    return float(np.linalg.solve(A, p0 - e)[0])


def find_candidates(img: np.ndarray, mask: np.ndarray | None = None, roi=None,
                    levels=LEVELS, close_px: int = 7, min_solidity: float = MIN_SOLIDITY,
                    downscale: int = 1, min_area: float = MIN_AREA, max_area: float = MAX_AREA,
                    refine: bool = True) -> list[Candidate]:
    """Lit-quad candidates in a grey image. roi: (x0, y0, x1, y1) to search only there.
    close_px: the closing kernel that fills the screen's content (icons, dark widgets);
    the tracker raises it, and lowers min_solidity, when it knows how big the screen is."""
    if roi is None and downscale > 1 and min(img.shape) >= 400:
        # the whole image: look at half size (4x fewer pixels), then put the corners back on
        # the full-size edges (refine_edges below); a phone at 1.5 m still spans ~60 px there
        small = cv2.resize(img, (img.shape[1] // downscale, img.shape[0] // downscale), interpolation=cv2.INTER_AREA)
        ms = None if mask is None else cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = find_candidates(small, ms, None, levels, max(3, close_px // downscale), min_solidity,
                              downscale=1, min_area=MIN_AREA / downscale ** 2,
                              max_area=MAX_AREA / downscale ** 2, refine=False)
        for cand in out:
            cand.corners = refine_edges(img, (cand.corners + 0.5) * downscale - 0.5)
            cand.centre = cand.corners.mean(axis=0)
            cand.area *= downscale ** 2
        return out
    x0 = y0 = 0
    sub = img
    if roi is not None:
        x0, y0, x1, y1 = (int(v) for v in roi)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        sub = img[y0:y1, x0:x1]
    m = None if mask is None else mask[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]]
    found: list[Candidate] = []
    close_px = int(close_px) | 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for level in levels:
        bw = (sub >= level).astype(np.uint8)
        if m is not None:
            bw &= (m > 0).astype(np.uint8)
        if not bw.any():
            continue
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            area = cv2.contourArea(c)
            if not min_area <= area <= max_area:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solidity = area / max(hull_area, 1.0)
            if solidity < min_solidity:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if x <= 0 or y <= 0 or x + w >= sub.shape[1] or y + h >= sub.shape[0]:
                continue                       # cut off by the image or the search window
            q = fit_quad(c)
            if q is None:
                continue
            corners, rms = q
            sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
            long_, short = max(sides[0] + sides[2], sides[1] + sides[3]), min(sides[0] + sides[2], sides[1] + sides[3])
            if long_ / max(short, 1e-6) > MAX_ASPECT:
                continue
            pad = 6
            bx0, by0 = max(0, x - pad), max(0, y - pad)
            bx1, by1 = min(sub.shape[1], x + w + pad), min(sub.shape[0], y + h + pad)
            comp = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
            cv2.drawContours(comp, [c - [bx0, by0]], -1, 1, -1)
            roi_img = sub[by0:by1, bx0:bx1]
            ring = (cv2.dilate(comp, k_ring) > 0) & (comp == 0)
            inside = roi_img[comp > 0]
            found.append(Candidate(
                corners=corners + [x0, y0], level=level, area=float(area), solidity=float(solidity),
                fit_px=rms, mean_in=float(inside.mean()),
                mean_ring=float(roi_img[ring].mean()) if ring.any() else 0.0,
                sat=float((inside >= 250).mean())))
    out = _merge(found)
    if refine:
        for cand in out:
            cand.corners = refine_edges(img, cand.corners)
            cand.centre = cand.corners.mean(axis=0)
    return out


def _merge(cands: list[Candidate]) -> list[Candidate]:
    """Keep one candidate per place: the one whose outline fits a quad best, relative to size."""
    cands = sorted(cands, key=lambda c: c.fit_px / c.size)
    out: list[Candidate] = []
    for c in cands:
        if any(np.linalg.norm(c.centre - o.centre) < 0.35 * min(c.size, o.size) for o in out):
            continue
        out.append(c)
    return out

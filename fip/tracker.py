"""Track the phone's screen from frame sets: candidates, stereo pairing, pose, choice.

Per FrameSet (fip.source):

1. Candidates in each side camera (fip.detect): in a window around the predicted screen
   while tracking, over the whole lens circle otherwise and every ``full_every`` sets.
2. Stereo: every pair of candidates whose centre rays meet within ``max_miss`` at a
   plausible distance gets a joint pose fit (fip.pose.stereo_pose); kept when its fitted
   size is near the model's and its rays fit.
3. Choice: the pose nearest the prediction while tracking. Acquiring (no prediction, or
   a stereo pose far from it), a pose counts only when the Dynamic Island is seen
   (fip.identity): that turns away bright blobs that pass the quad tests (a lamp, a
   window). Or, without the island (a saturated screen at arm's length hides it), when a
   stereo pose of the screen's measured size has stayed in one place in the world for a
   few sets (``_steady``). Without a stereo pose, one camera's pose
   (known size) is used only near the prediction.
4. Which end is the top (the 180° ambiguity of a rectangle): the island's end, +x, when it
   is seen (while tracking, against the previous pose only after ``turn_sets`` sets in a
   row); otherwise the turn nearest the previous pose.

Hand input (ft-hands) is optional: ``step(fs, hints=palms)`` adds full-size searches around
the hands while nothing is tracked; without it the tracker works from the screen alone, as
docs/plan.md requires. A screen showing nothing but black hides the island too, so it is
not acquired (docs/detection.md).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .camera import Camera
from .detect import Candidate, find_candidates, find_edges
from .flow import FlowBridge
from .geom import angle_deg
from .identity import island, island_direct, island_from_edge, rectify
from .pose import DEFAULT_SIZE, Pose, mono_poses, stereo_pose
from .source import FrameSet

SIDE = ('slam_left', 'slam_right')


@dataclass
class Result:
    t_ns: int
    pose: Optional[Pose] = None           # head frame
    world: Optional[np.ndarray] = None    # 4x4 world_from_phone, if the head pose is known
    kind: str = 'none'                    # stereo | mono | none
    ncand: dict = field(default_factory=dict)
    chosen: dict = field(default_factory=dict)   # cam -> Candidate used
    island: float = 0.0                   # summed island evidence, + at the pose's +x end
    island_turned: bool = False           # the island turned the pose 180° from what the
                                          # prediction (continuity) would have chosen
    island_mm: Optional[float] = None     # running median: island centre below the pose's +x edge
    steady: bool = False                  # acquired without the island (PhoneTracker._steady)
    by_net: bool = False                  # acquired without the island (PhoneTracker._by_net)


def screen_levels(img: np.ndarray, corners: np.ndarray, inset: float = 0.84) -> tuple[float, float]:
    """(median, 90th percentile) grey inside a quad, rectified to 32 x 64 and shrunk about
    its centre (inset) so the bezel and the outline's error stay out."""
    q = np.asarray(corners, np.float32)
    if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, axis=0)
    c = q.mean(axis=0)
    q = c + (q - c) * inset
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [31, 0], [31, 63], [0, 63]], np.float32))
    r = cv2.warpPerspective(img, M, (32, 64), flags=cv2.INTER_AREA)
    med, p90 = np.percentile(r, [50, 90])
    return float(med), float(p90)


def _closest_point(o1, d1, o2, d2):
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


class PhoneTracker:
    def __init__(self, cams: dict[str, Camera], size=DEFAULT_SIZE, max_miss=0.02,
                 scale_range=(0.7, 1.3), max_rms=0.004, gate_m=0.10, full_every=10,
                 window_px=60, mono_tilt_deg=25.0, require_island=True,
                 island_score=80.0, island_dip=100.0, full_res_every=3,
                 steady_n=6, steady_s=1.0, steady_m=0.015, steady_scale=(0.85, 1.0),
                 net=None, lit=True, net_acquire_rms=0.003, flow_bridge=True, parallel=True,
                 turn_sets=3, acquire_content=(70.0, 40.0)):
        """net: a fip.screen_net.ScreenNet whose candidates are added to the lit-quad
        detector's (lit=False: the network's alone), docs/network.md."""
        self.net, self.lit = net, lit
        self.net_acquire_rms = net_acquire_rms
        self.flow = FlowBridge() if flow_bridge else None
        self.cams = {k: cams[k] for k in SIDE if k in cams}
        self.masks = {k: c.lens_mask(85) for k, c in self.cams.items()}
        can_parallel = parallel and len(self.cams) > 1 and (net is None or hasattr(net, 'clone'))
        self.parallel = bool(can_parallel)
        self._nets: dict[str, object] = {}
        if net is not None:
            for i, k in enumerate(self.cams):
                self._nets[k] = net if (i == 0 or not self.parallel) else net.clone()
        self._pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=len(self.cams)) if self.parallel else None
        self.size = size
        self.max_miss, self.scale_range, self.max_rms = max_miss, scale_range, max_rms
        self.gate_m, self.full_every, self.window_px = gate_m, full_every, window_px
        self.mono_tilt_deg = mono_tilt_deg
        self.require_island = require_island
        self.island_score, self.island_dip = island_score, island_dip
        self.full_res_every = full_res_every
        self.steady_n, self.steady_s, self.steady_m = steady_n, steady_s, steady_m
        self.steady_scale = steady_scale
        self.steady_seen: list[tuple[int, np.ndarray]] = []   # (t, world position) while acquiring
        self.lost = 0                              # sets in a row without a pose
        # While tracking, the island turns the pose against continuity only after this many
        # posed sets in a row say so: a phone can't turn over in 33 ms, but one misread
        # island (dark app, keyboard at the bottom) did, flipping the overlay (live test t14).
        self.turn_sets = turn_sets
        # Acquiring without the island (_by_net, _steady), every chosen view must show the
        # screen lit or with content: a black display is the same as a switched-off one, and
        # a phone with its screen off held in two hands posed 39 sets of the 2314 no-phone
        # take with networks trained on dark-mode phones (2026-12-16, docs/network.md).
        # (median grey, p90 - p50) inside the quad, rectified and inset; None: off.
        self.acquire_content = acquire_content
        self._turn_votes = 0
        self.island_mm: list[float] = []           # recent island_from_edge measurements
        self.island_every = 5                      # measure it every 5th posed set (4 px/mm crops)
        self.posed = 0
        self.scales: list[float] = []
        self.prev: Optional[tuple[int, np.ndarray]] = None      # (t, world or head 4x4)
        self.prev2: Optional[tuple[int, np.ndarray]] = None
        self.n = 0
        self._need_full = False

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def __del__(self):
        self.close()

    # ---- prediction (in the world frame when head poses are known, else the head frame)

    def _predict(self, t_ns) -> Optional[np.ndarray]:
        if self.prev is None or t_ns - self.prev[0] > 500_000_000:
            return None
        M = self.prev[1].copy()
        if self.prev2 is not None and 0 < self.prev[0] - self.prev2[0] < 200_000_000:
            dt = (t_ns - self.prev[0]) / (self.prev[0] - self.prev2[0])
            M[:3, 3] += min(dt, 3.0) * (self.prev[1][:3, 3] - self.prev2[1][:3, 3])
        return M

    @staticmethod
    def _to4(p: Pose) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = p.R, p.t
        return M

    def _head_pose(self, fs: FrameSet):
        f = fs.frames.get('slam_left') or fs.frames.get('slam_right')
        return None if f is None else f.head_pose

    # ---- one set

    def step(self, fs: FrameSet, hints=None) -> Result:
        """hints: optional head-frame points (this set's head frame) near which the phone may
        be, e.g. palms from ft-hands; used only while nothing is tracked."""
        self.hints = hints
        res = self._step(fs)
        if res.pose is None:
            self.lost += 1
        return res

    def _step(self, fs: FrameSet) -> Result:
        self.n += 1
        res = Result(fs.t_ns)
        head = self._head_pose(fs)
        pred_w = self._predict(fs.t_ns)
        pred = None
        if pred_w is not None:
            pred = (np.linalg.inv(head) @ pred_w) if head is not None else pred_w
        full = pred is None or self.n % self.full_every == 0

        def _detect_cam(k: str) -> tuple[str, list[Candidate]]:
            cam = self.cams[k]
            f = fs.frames.get(k)
            if f is None:
                return k, []
            roi, pred_box, kw = None, None, {}
            if pred is not None:
                uv, depth = cam.project((Pose(pred[:3, :3], pred[:3, 3])).corners(self.size))
                if (depth > 0.05).all():
                    sides = np.linalg.norm(uv - np.roll(uv, -1, axis=0), axis=1)
                    # near the predicted screen: close gaps up to a third of its short side
                    # (dark widgets on a dim screen break it up otherwise) and allow a less
                    # solid patch; the prediction and the stereo check guard against the rest
                    kw = dict(close_px=max(7, int(0.3 * sides.min())), min_solidity=0.8)
                    p_lo, p_hi = uv.min(axis=0), uv.max(axis=0)
                    pred_box = (float(p_lo[0]), float(p_lo[1]), float(p_hi[0]), float(p_hi[1]))
                    lo, hi = p_lo - self.window_px, p_hi + self.window_px
                    roi = (lo[0], lo[1], hi[0], hi[1])
            out: list[Candidate] = []
            if self.lit:
                if roi is None:
                    # whole image: at half size, except every full_res_every-th set while nothing is
                    # tracked (a phone lying ~0.7 m away is too small at half size, docs/detection.md)
                    lost_turn = pred is None and self.lost % self.full_res_every == self.full_res_every - 1
                    kw['downscale'] = 1 if lost_turn else 2
                    out = find_candidates(f.image, self.masks[k], **kw)
                else:
                    out = find_candidates(f.image, self.masks[k], roi=roi, **kw)
                    if full or not out:
                        # the whole image as well, at half size: something better elsewhere. Added
                        # to the window's candidates, not instead of them: at half size a hand-held
                        # phone broken up by fingers is often missed (every full_every-th set was
                        # lost in the 2026-12-13 in-hand take, docs/detection.md)
                        more = find_candidates(f.image, self.masks[k], downscale=2)
                        out += [c for c in more if all(np.linalg.norm(c.centre - o.centre) > 0.35 * min(c.size, o.size)
                                                       for o in out)]
            cam_net = self._nets.get(k)
            if cam_net is not None:
                if pred_box is not None and getattr(cam_net, 'accepts_pred_box', False):
                    found = cam_net.candidates(f.image, self.masks[k], roi=roi, pred_box=pred_box)
                else:
                    found = cam_net.candidates(f.image, self.masks[k], roi=roi)
                if roi is not None and (not found or self._need_full):
                    # whole-image fallback when the phone left the window or previous step had no pose
                    more = cam_net.candidates(f.image, self.masks[k])
                    found += [c for c in more if all(np.linalg.norm(c.centre - o.centre) > 0.35 * min(c.size, o.size)
                                                     for o in found)]
                out += [c for c in found if all(np.linalg.norm(c.centre - o.centre) > 0.35 * min(c.size, o.size)
                                                for o in out)]
            if pred is None and getattr(self, 'hints', None):
                for h in self.hints:                   # search around each hand palm hint
                    box = np.array(h)[None] + 0.15 * np.array([[sx, sy, sz] for sx in (-1, 1)
                                                               for sy in (-1, 1) for sz in (-1, 1)])
                    uv, depth = cam.project(box)
                    if (depth <= 0.05).any():
                        continue
                    lo, hi = uv.min(axis=0), uv.max(axis=0)
                    h_roi = (lo[0], lo[1], hi[0], hi[1])
                    if self.lit:
                        extra = find_candidates(f.image, self.masks[k], roi=h_roi)
                        out += [c for c in extra if all(np.linalg.norm(c.centre - o.centre) > 0.3 * min(c.size, o.size)
                                                        for o in out)]
                    if cam_net is not None:
                        extra_n = cam_net.candidates(f.image, self.masks[k], roi=h_roi)
                        out += [c for c in extra_n if all(np.linalg.norm(c.centre - o.centre) > 0.3 * min(c.size, o.size)
                                                          for o in out)]
            return k, out

        if self._pool is not None and len(self.cams) > 1:
            cands = dict(self._pool.map(_detect_cam, list(self.cams.keys())))
        else:
            cands = dict(_detect_cam(k) for k in self.cams)
        res.ncand = {k: len(v) for k, v in cands.items()}

        used_flow = False
        poses = self._stereo(cands)
        if not poses:
            poses = self._cross(cands, fs)
        if poses:
            res.kind = 'stereo'
        elif pred is not None:
            poses = self._mono(cands, pred)
            if poses:
                res.kind = 'mono'
        if not poses and pred is not None and self.flow is not None:
            cam_imgs = {k: fs.frames[k].image for k in self.cams if k in fs.frames}
            fc = self.flow.predict(fs.t_ns, cam_imgs, self.masks)
            if fc:
                poses = self._stereo(fc)
                if poses:
                    res.kind = 'stereo'
                    used_flow = True
                else:
                    poses = self._mono(fc, pred)
                    if poses:
                        res.kind = 'mono'
                        used_flow = True
        if not poses:
            self._need_full = pred is not None
            if self.flow is not None and self.lost >= 2:
                self.flow.reset()
            return res

        near = []
        if pred is not None:
            near = [p for p in poses if np.linalg.norm(p[0].t - pred[:3, 3]) < self.gate_m]
            if res.kind == 'mono':
                # one camera: the planar tilt ambiguity; the normal must agree with the prediction
                near = [p for p in near if p[0].R[:, 2] @ pred[:3, 2] > np.cos(np.radians(self.mono_tilt_deg))]
        if near:
            best = min(near, key=lambda p: np.linalg.norm(p[0].t - pred[:3, 3])
                       + 0.001 * np.degrees(np.arccos(np.clip(p[0].R[:, 2] @ pred[:3, 2], -1, 1))))
            score = self._island(fs, best[0])
        else:
            if res.kind == 'mono':                      # one camera never acquires
                res.kind = 'none'
                return res
            # acquiring: the best-fitting pose on which the island is seen
            best, score = None, 0.0
            for p in sorted(poses, key=lambda p: p[0].rms_rad + 0.01 * abs(p[0].scale - 1.0)):
                sc = self._island(fs, p[0])
                if not self.require_island or abs(sc) >= self.island_score:
                    best, score = p, sc
                    break
            if best is None:
                best = self._by_net(poses, fs)
                if best is not None:
                    res.by_net = True
                else:
                    best = self._steady(fs, poses, head)
                    if best is None:
                        res.kind = 'none'
                        return res
                    res.steady = True
                score = self._island(fs, best[0])
        pose, chosen = best
        if abs(score) >= self.island_score:
            if score < 0:
                pose, score = pose.flipped(), -score
            if pred is not None:
                by_continuity = self._orient(pose, pred, head)
                if by_continuity is pose:
                    self._turn_votes = 0
                else:
                    self._turn_votes += 1
                    if self._turn_votes >= self.turn_sets:
                        res.island_turned = True
                        self._turn_votes = 0
                    else:
                        pose, score = by_continuity, -score
            else:
                self._turn_votes = 0
        else:
            pose = self._orient(pose, pred, head)
            score = self._island(fs, pose) if pose is not best[0] else score
        res.pose, res.chosen, res.island = pose, chosen, score
        self.lost = 0
        self._need_full = False
        self.posed += 1
        if score >= self.island_score and self.posed % self.island_every == 0:
            for k, cam in self.cams.items():
                f = fs.frames.get(k)
                d = island_from_edge(f.image, cam, pose, self.size) if f is not None else None
                if d is not None:
                    self.island_mm = (self.island_mm + [d])[-25:]
        if self.island_mm:
            res.island_mm = float(np.median(self.island_mm))
        if res.kind == 'stereo':
            self.scales = (self.scales + [pose.scale])[-50:]
        M = self._to4(pose)
        Mw = head @ M if head is not None else M
        res.world = Mw if head is not None else None
        self.prev2, self.prev = self.prev, (fs.t_ns, Mw)
        if self.flow is not None:
            cam_imgs = {k: fs.frames[k].image for k in self.cams if k in fs.frames}
            corners_by_cam = {k: c.corners for k, c in chosen.items() if k in cam_imgs}
            if corners_by_cam:
                self.flow.update(fs.t_ns, cam_imgs, corners_by_cam, is_flow=used_flow)
        return res

    def _content(self, fs: FrameSet, chosen) -> bool:
        """Every chosen view shows a lit screen or content (acquire_content), see __init__."""
        if self.acquire_content is None:
            return True
        lit, contrast = self.acquire_content
        for k, c in chosen.items():
            f = fs.frames.get(k)
            if f is None:
                continue
            med, p90 = screen_levels(f.image, c.corners)
            if med < lit and p90 - med < contrast:
                return False
        return True

    def _by_net(self, poses, fs=None):
        """Acquiring without the island: a stereo pose whose candidates the network found in
        both cameras, of the screen's size, fitting well. The network itself tells a phone's
        display from other bright quads (no candidate in the takes without a phone,
        docs/network.md); the island is covered by a thumb or by the content too often while
        typing or scrolling (live test 4: lost with good network pairs in both cameras)."""
        if self.net is None or not self.net_acquire_rms:
            return None
        from .screen_net import NET_LEVEL
        lo, hi = self.steady_scale
        ok = [p for p in poses if len(p[1]) == 2 and all(c.level == NET_LEVEL for c in p[1].values())
              and p[0].rms_rad <= self.net_acquire_rms and lo < p[0].scale < hi
              and (fs is None or self._content(fs, p[1]))]
        return min(ok, key=lambda p: p[0].rms_rad) if ok else None

    def _steady(self, fs: FrameSet, poses, head):
        """Acquiring without the island: the best-fitting stereo pose of the phone's size, once
        it has stayed in one place in the world for steady_n of the sets in the last steady_s
        seconds. A saturated screen at arm's length or on the desk hides the island (it is
        about 2 px there, 2026-12-13 live test), but it doesn't move while the head does."""
        if not self.steady_n:
            return None
        lo, hi = self.steady_scale
        fit = [p for p in poses if lo < p[0].scale < hi and self._content(fs, p[1])]
        self.steady_seen = [(t, w) for t, w in self.steady_seen if fs.t_ns - t < self.steady_s * 1e9]
        if not fit:
            return None
        best = min(fit, key=lambda p: p[0].rms_rad + 0.01 * abs(p[0].scale - 1.0))
        w = (head @ self._to4(best[0]))[:3, 3] if head is not None else best[0].t
        self.steady_seen.append((fs.t_ns, w))
        if sum(np.linalg.norm(v - w) < self.steady_m for _, v in self.steady_seen) < self.steady_n:
            return None
        self.steady_seen = []
        return best

    def _island(self, fs: FrameSet, pose: Pose) -> float:
        """Island evidence summed over the side cameras: + at the pose's +x end, - at -x,
        0 unless at least one view shows a dip of island_dip grey levels."""
        total, deepest = 0.0, 0.0
        for k, cam in self.cams.items():
            f = fs.frames.get(k)
            if f is None:
                continue
            isl = island_direct(f.image, cam, pose, self.size)
            if isl is None:
                continue
            total += isl.plus - isl.minus
            deepest = max(deepest, isl.plus, isl.minus)
        return total if deepest >= self.island_dip else 0.0

    def _stereo(self, cands):
        if any(k not in cands for k in SIDE):
            return []
        L, R = self.cams['slam_left'], self.cams['slam_right']
        out = []
        for a in cands['slam_left']:
            ra = L.rays(a.centre[None])[0]
            for b in cands['slam_right']:
                rb = R.rays(b.centre[None])[0]
                X, miss = _closest_point(L.origin, ra, R.origin, rb)
                if X is None or miss > self.max_miss or not 0.12 < np.linalg.norm(X) < 1.2:
                    continue
                p = stereo_pose(L, a.corners, R, b.corners, self.size)
                if p is None or not self.scale_range[0] < p.scale < self.scale_range[1] or p.rms_rad > self.max_rms:
                    continue
                out.append((p, {'slam_left': a, 'slam_right': b}))
        return out

    def _cross(self, cands, fs):
        """Stereo from a whole candidate in one camera: a pose hypothesis with the learned
        size, projected into the other camera, whose edges are then found there by
        refine_edges. Works when the other camera sees the screen broken up (dark widgets,
        a hand across an end) so that it has no whole candidate of its own."""
        if any(k not in self.cams or k not in fs.frames for k in SIDE):
            return []
        scale = float(np.median(self.scales)) if self.scales else 0.9
        out = []
        for ka in SIDE:
            kb = SIDE[1] if ka == SIDE[0] else SIDE[0]
            A, B = self.cams[ka], self.cams[kb]
            img_b = fs.frames[kb].image
            for c in cands.get(ka, []):
                if c.mean_in < 150:
                    continue
                for hyp in mono_poses(A, c.corners, self.size, scale)[:2]:
                    uv, depth = B.project(hyp.corners(self.size))
                    if (depth < 0.05).any():
                        continue
                    if (uv < 2).any() or (uv[:, 0] > B.width - 3).any() or (uv[:, 1] > B.height - 3).any():
                        continue
                    if not self._lit(img_b, uv):
                        continue
                    # every side must be a real step from screen to surroundings in this
                    # camera (12 of 16 profiles), else the hypothesis is only confirming itself
                    ref = find_edges(img_b, uv, half=12.0, min_points=12, min_step=40.0)
                    if ref is None:
                        continue
                    pa, pb = (c.corners, ref) if ka == SIDE[0] else (ref, c.corners)
                    p = stereo_pose(self.cams[SIDE[0]], pa, self.cams[SIDE[1]], pb, self.size)
                    if p is None or not self.scale_range[0] < p.scale < self.scale_range[1] or p.rms_rad > self.max_rms:
                        continue
                    other = Candidate(ref, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    out.append((p, {ka: c, kb: other}))
        return out

    @staticmethod
    def _lit(img, uv) -> bool:
        """Is the quad uv brighter inside than in a band around it (a lit screen there)?"""
        q = np.round(uv).astype(np.int32)
        x0, y0 = np.maximum(q.min(axis=0) - 15, 0)
        x1, y1 = np.minimum(q.max(axis=0) + 15, [img.shape[1] - 1, img.shape[0] - 1])
        sub = img[y0:y1 + 1, x0:x1 + 1]
        m = np.zeros(sub.shape, np.uint8)
        cv2.fillPoly(m, [q - [x0, y0]], 1)
        ring = (cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0) & (m == 0)
        if m.sum() < 50 or not ring.any():
            return False
        inside = sub[m > 0]
        return float(np.median(inside)) > max(120.0, float(np.median(sub[ring])) + 40.0)

    def _mono(self, cands, pred):
        scale = float(np.median(self.scales)) if self.scales else 1.0
        out = []
        for k, cs in cands.items():
            for c in cs:
                for p in mono_poses(self.cams[k], c.corners, self.size, scale)[:2]:
                    if p.rms_rad < self.max_rms:
                        out.append((p, {k: c}))
        return out

    def _orient(self, pose: Pose, pred, head) -> Pose:
        alt = pose.flipped()
        if pred is not None:
            return pose if angle_deg(pose.R, pred[:3, :3]) <= angle_deg(alt.R, pred[:3, :3]) else alt
        up = np.array([0.0, 1.0, 0.0])
        Rw = (head[:3, :3] if head is not None else np.eye(3))
        return pose if (Rw @ pose.R[:, 0]) @ up >= (Rw @ alt.R[:, 0]) @ up else alt

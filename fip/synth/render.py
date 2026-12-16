"""Ray-trace a synthetic scene (fip.synth.scene) through a side camera's KB4 fisheye model.

Every pixel's ray comes from the camera's own model (fip.camera.Camera.unproject, the same
Kannala-Brandt polynomial), so the picture bends exactly as the labels (projected with
Camera.project) say; no pinhole render warped afterwards. Geometry is a
signed distance field: the phone (fip.synth.phone.phone_sdf, mirrored here in torch) and
the hands' tapered capsules joined per hand by a smooth minimum. Sphere tracing finds the
first hit of one ray per pixel inside the box the scene projects to, only over the span
where the ray is inside a bounding sphere; pixels whose class changes nearby get 2 x 2
rays (averaged; the mask's class by majority).

Shading imitates the side cameras (monochrome, near-IR, active illumination near the
cameras): Lambert with a headlight at the camera (1/r^2) plus a room ambient; skin is
bright and smooth in IR (high albedo, wrapped lighting, a little specular); the display
emits (a white pixel well above 255 DN: saturated, with a glow); glass reflects the
headlight; an auto-exposure-like gain and gamma, lens blur, read and shot noise, optional
motion blur (the foreground smeared along the phone's image motion; the labels are at
mid-exposure), then the real background behind.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from ..camera import Camera
from . import content as ct
from . import phone as ph
from .scene import Scene

SMOOTH_K = 0.0016       # m, smooth-union width between one hand's capsules
MAX_STEPS = 96
T_NEAR, T_FAR = 0.03, 2.5


def _t(x, dev, dt=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dt, device=dev)


# ---- the camera

def unproject_t(cam: Camera, uv: torch.Tensor) -> torch.Tensor:
    """Pixels (N, 2) -> unit rays (N, 3) in the camera frame (fip.camera.Camera.unproject)."""
    mx = (uv[:, 0] - cam.cx) / cam.fx
    my = (uv[:, 1] - cam.cy) / cam.fy
    td = torch.hypot(mx, my)
    th = td.clone()
    k1, k2, k3, k4 = (float(v) for v in cam.k)
    for _ in range(10):
        t2 = th * th
        f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - td
        df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
        th = torch.clamp(th - f / df, 0.0, math.pi)
    s = torch.where(td > 1e-12, torch.sin(th) / torch.clamp(td, min=1e-12), torch.ones_like(td))
    return torch.stack([mx * s, my * s, torch.cos(th)], 1)


# ---- signed distances (mirror fip.synth.phone)

def sd_round_rect(p2, half, r):
    q = p2.abs() - (half - r)
    return torch.linalg.norm(q.clamp(min=0), dim=-1) + q.max(dim=-1).values.clamp(max=0) - r


def sd_slab(p, half, r_xy, z0, z1, bevel, cx=0.0):
    c = torch.tensor([cx, 0.0], device=p.device)
    d2 = sd_round_rect(p[..., :2] - c, half, r_xy) + bevel
    dz = (p[..., 2] - 0.5 * (z0 + z1)).abs() - (0.5 * (z1 - z0) - bevel)
    w = torch.stack([d2, dz], -1)
    return w.max(dim=-1).values.clamp(max=0) + torch.linalg.norm(w.clamp(min=0), dim=-1) - bevel


class _Geo:
    """The scene's geometry on the device for one sub-frame."""

    def __init__(self, scene: Scene, T_hp: np.ndarray, caps, dev):
        self.dev = dev
        self.R = _t(T_hp[:3, :3], dev)
        self.tc = _t(T_hp[:3, 3], dev)
        self.body_half = torch.tensor([ph.BODY_SIZE[0] / 2, ph.BODY_SIZE[1] / 2], device=dev)
        self.plat_half = torch.tensor([ph.PLATEAU_LEN / 2, ph.BODY_SIZE[1] / 2 - 0.0012], device=dev)
        # capsules relative to the phone's centre (float32 sums of squares stay exact enough)
        self.c0 = self.tc
        self.a = _t(caps.a, dev) - self.c0
        self.ba = _t(caps.b - caps.a, dev)
        self.bb = (self.ba * self.ba).sum(-1).clamp(min=1e-12)
        self.aa = (self.a * self.a).sum(-1)
        self.aba = (self.a * self.ba).sum(-1)
        self.ra = _t(caps.ra, dev)
        self.dr = _t(caps.rb - caps.ra, dev)
        self.mat = _t(caps.mat, dev, torch.long)
        g = np.asarray(caps.group)
        self.groups = [_t(np.nonzero(g == k)[0], dev, torch.long) for k in np.unique(g)]
        # bounding spheres: the phone, and each capsule
        cen = [np.asarray(T_hp[:3, 3])]
        rad = [0.5 * np.hypot(*ph.BODY_SIZE) + 0.004]
        if len(caps):
            cen += list(0.5 * (caps.a + caps.b))
            rad += list(0.5 * np.linalg.norm(caps.b - caps.a, axis=1) + np.maximum(caps.ra, caps.rb) + SMOOTH_K * 3)
        self.bc = _t(np.array(cen), dev)
        self.br = _t(np.array(rad), dev)

    def local(self, p):
        return (p - self.tc) @ self.R

    def phone(self, p):
        pl = self.local(p)
        body = sd_slab(pl, self.body_half, ph.BODY_R, -ph.THICK, 0.0, ph.BODY_BEVEL)
        plat = sd_slab(pl, self.plat_half, ph.PLATEAU_R, -ph.THICK - ph.PLATEAU_H, -ph.THICK + 0.0005,
                       ph.PLATEAU_BEVEL, cx=ph.PLATEAU_CX)
        return torch.minimum(body, plat), body, plat, pl

    def caps(self, p):
        """(hands distance (N,), per-capsule distances (N, C))."""
        if len(self.ra) == 0:
            return torch.full(p.shape[:1], 1e3, device=self.dev), None
        q = p - self.c0
        pba = q @ self.ba.T - self.aba[None]                       # (p - a) . ba
        h = (pba / self.bb[None]).clamp(0, 1)
        pa2 = (q * q).sum(-1, keepdim=True) - 2 * (q @ self.a.T) + self.aa[None]
        d2 = (pa2 - 2 * h * pba + h * h * self.bb[None]).clamp(min=0)
        d = torch.sqrt(d2) - (self.ra[None] + self.dr[None] * h)
        out = torch.full(p.shape[:1], 1e3, device=self.dev)
        k = SMOOTH_K
        for idx in self.groups:
            dg = d[:, idx]
            m = dg.min(dim=1).values
            sm = m - k * torch.log(torch.exp(-(dg - m[:, None]) / k).sum(1))
            out = torch.minimum(out, sm)
        return out, d

    def sdf(self, p):
        return torch.minimum(self.phone(p)[0], self.caps(p)[0])


def _bounds(geo: _Geo, o, d):
    """Per ray, the span (t0, t1) over which it is inside any bounding sphere (t1 < t0:
    it misses them all)."""
    oc = o[None] - geo.bc                                      # (S, 3)
    b = d @ oc.T                                               # (R, S)
    c = (oc * oc).sum(-1)[None] - geo.br[None] ** 2
    disc = b * b - c
    ok = disc > 0
    sq = torch.sqrt(disc.clamp(min=0))
    t0 = torch.where(ok, -b - sq, torch.full_like(b, float('inf'))).min(1).values
    t1 = torch.where(ok, -b + sq, torch.full_like(b, -float('inf'))).max(1).values
    return t0.clamp(min=T_NEAR), t1.clamp(max=T_FAR)


def _trace(geo: _Geo, o, d):
    """Sphere tracing within the bounding spheres: t at the hit (inf where none)."""
    n = d.shape[0]
    t0, t1 = _bounds(geo, o, d)
    t = t0.clone()
    hit = torch.zeros(n, dtype=torch.bool, device=d.device)
    alive = torch.nonzero(t1 > t0)[:, 0]
    for _ in range(MAX_STEPS):
        if alive.numel() == 0:
            break
        ta = t[alive]
        dist = geo.sdf(o + d[alive] * ta[:, None])
        h = dist < 4e-5 + 3e-5 * ta
        hit[alive[h]] = True
        ta = ta + torch.where(h, torch.zeros_like(dist), dist * 0.92)
        t[alive] = ta
        alive = alive[(~h) & (ta < t1[alive])]
    return torch.where(hit, t, torch.full_like(t, float('inf')))


def _normals(geo: _Geo, p):
    e = 2e-5
    k = torch.tensor([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], dtype=p.dtype, device=p.device)
    n = sum(k[i] * geo.sdf(p + e * k[i])[:, None] for i in range(4))
    return n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp(min=1e-12)


def _noise3(p, seed):
    """Cheap smooth pseudo-noise in about [-1, 1] over 3D points (metres)."""
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    k = torch.randn(6, 3, generator=g).to(p.device) * torch.tensor([60.0, 120, 250, 60, 120, 250]).to(p.device)[:, None]
    ph_ = torch.rand(6, generator=g).to(p.device) * 6.283
    return torch.sin(p @ k.T + ph_).mean(-1) * 1.6


def shade(scene: Scene, geo: _Geo, cam_o: torch.Tensor, p, d, canvas_t: torch.Tensor, seeds) -> tuple:
    """(dn (N,), emissive part (N,), class (N,)) for hit points p seen along d."""
    lk = scene.look
    dev = p.device
    n = _normals(geo, p)
    dphone, body, plat, pl = geo.phone(p)
    dh, dcap = geo.caps(p)
    is_phone = dphone <= dh
    nl = n @ geo.R                                  # normal in the phone frame
    v = cam_o - p
    r = torch.linalg.norm(v, dim=-1).clamp(min=1e-3)
    l = v / r[:, None]
    ndl = (n * l).sum(-1)
    head = lk.light / (r * r + 0.12 ** 2)          # the headlight's irradiance (not a point source up close)
    amb = lk.ambient * (0.65 + 0.35 * n[:, 1])     # a little more from above (head +y up)
    cls = torch.zeros(p.shape[0], dtype=torch.uint8, device=dev)
    dn = torch.zeros(p.shape[0], device=dev)
    em = torch.zeros(p.shape[0], device=dev)

    # hands and occluders
    hm = ~is_phone
    if hm.any():
        mat = geo.mat[dcap[hm].argmin(dim=1)]
        sleeve = mat == 1
        tex = _noise3(p[hm], seeds[0])
        alb = torch.where(sleeve, lk.sleeve * (1 + 0.22 * tex), lk.skin * (1 + 0.06 * tex))
        wrap = ((ndl[hm] + 0.45) / 1.45).clamp(min=0)
        spec = torch.where(sleeve, torch.zeros_like(wrap), 0.04 * ndl[hm].clamp(min=0) ** 12)
        dn[hm] = alb * (amb[hm] + head[hm] * wrap) + spec * head[hm]
        cls[hm] = torch.where(sleeve, 8, 7).to(torch.uint8)

    pm = is_phone
    if pm.any():
        pp, nn_ = pl[pm], nl[pm]
        lam = ndl[pm].clamp(min=0)
        hh, aa = head[pm], amb[pm]
        on_plat = plat[pm] <= body[pm] + 1e-6
        front = (nn_[:, 2] > 0.6) & (pp[:, 2] > -ph.BODY_BEVEL)
        backf = (nn_[:, 2] < -0.6) & ~on_plat
        c = torch.full((pp.shape[0],), 4, dtype=torch.uint8, device=dev)       # frame
        out = lk.frame * (aa + hh * lam) + 0.5 * hh * lam ** 40
        # front: display / island / bezel
        xy = pp[:, :2]
        on_disp = sd_round_rect(xy, torch.tensor([ph.DISPLAY_SIZE[0] / 2, ph.DISPLAY_SIZE[1] / 2], device=dev),
                                ph.DISPLAY_R) <= 0
        on_isl = sd_round_rect(xy - torch.tensor([ph.ISLAND_CX, 0.0], device=dev),
                               torch.tensor(ph.ISLAND_HALF, device=dev), ph.ISLAND_HALF[0]) <= 0
        glass_spec = 0.9 * hh * lam ** 300 + 0.04 * hh * lam ** 8
        bez = front & ~on_disp
        c[bez] = 3
        out[bez] = 0.03 * (aa[bez] + hh[bez] * lam[bez]) + glass_spec[bez]
        disp = front & on_disp & ~on_isl
        isl = front & on_disp & on_isl
        c[isl] = 2
        out[isl] = 0.02 * (aa[isl] + hh[isl] * lam[isl]) + glass_spec[isl]
        if disp.any():
            c[disp] = 1
            e = torch.zeros(int(disp.sum()), device=dev)
            if scene.kind != 'off':
                uv = _uv(xy[disp])
                e = _sample(canvas_t, uv) * lk.screen
            refl = glass_spec[disp] + 0.02 * (aa[disp] + hh[disp] * lam[disp])
            if lk.glare > 0:
                g = torch.Generator(device='cpu').manual_seed(int(seeds[1]))
                ang = float(torch.rand(1, generator=g)) * 3.1416
                off = (float(torch.rand(1, generator=g)) - 0.5) * 0.12
                w = 0.004 + 0.02 * float(torch.rand(1, generator=g))
                s = xy[disp] @ torch.tensor([math.cos(ang), math.sin(ang)], device=dev) - off
                refl = refl + lk.glare * torch.exp(-(s / w) ** 2)
            em_d = e
            out[disp] = em_d + refl
            em[pm.nonzero()[:, 0][disp]] = em_d
        # back glass, plateau, lenses
        c[backf] = 5
        out[backf] = lk.back * (aa[backf] + hh[backf] * lam[backf]) + 0.06 * hh[backf] * lam[backf] ** 20
        pf = on_plat & (nn_[:, 2] < -0.6)
        c[on_plat] = 6
        alb_p = lk.back * 0.8
        out[on_plat] = alb_p * (aa[on_plat] + hh[on_plat] * lam[on_plat]) + 0.2 * hh[on_plat] * lam[on_plat] ** 60
        if pf.any():
            lens_d = torch.stack([torch.linalg.norm(xy[pf] - torch.tensor(c_, device=dev), dim=-1)
                                  for c_ in ph.LENSES], -1).min(-1).values
            ring = (lens_d < ph.LENS_R) & (lens_d > ph.LENS_R * 0.78)
            glass = lens_d <= ph.LENS_R * 0.78
            o_pf = out[pf]
            o_pf[ring] = 0.7 * (aa[pf][ring] + hh[pf][ring] * lam[pf][ring]) + 0.6 * hh[pf][ring] * lam[pf][ring] ** 30
            o_pf[glass] = 0.03 * (aa[pf][glass] + hh[pf][glass] * lam[pf][glass]) + 0.9 * hh[pf][glass] * lam[pf][glass] ** 200
            out[pf] = o_pf
        dn[pm] = out
        cls[pm] = c
    return dn, em, cls


def _uv(xy):
    L, S = ph.DISPLAY_SIZE
    col = (S / 2 - xy[:, 1]) / S * ct.W - 0.5
    row = (L / 2 - xy[:, 0]) / L * ct.H - 0.5
    return torch.stack([col, row], -1)


def _sample(img_t, uv):
    """Bilinear sample of an (H, W) tensor at (col, row) points."""
    h, w = img_t.shape
    g = torch.stack([(uv[:, 0] + 0.5) / w * 2 - 1, (uv[:, 1] + 0.5) / h * 2 - 1], -1)
    return torch.nn.functional.grid_sample(img_t[None, None], g[None, None], mode='bilinear',
                                           padding_mode='border', align_corners=False)[0, 0, 0]


# ---- where to trace

def roi(cam: Camera, T_hp: np.ndarray, caps, pad: int = 6) -> tuple[int, int, int, int] | None:
    """Pixel box (x0, y0, x1, y1) the scene can cover, None when nothing is in front."""
    body = ph.rect_corners(ph.BODY_SIZE, z=0.0)
    pts = [np.vstack([body, body - [0, 0, ph.THICK + ph.PLATEAU_H]]) @ T_hp[:3, :3].T + T_hp[:3, 3]]
    rads = [np.full(8, 0.004)]
    if len(caps):
        t = np.linspace(0, 1, 16)
        pts.append((caps.a[:, None] * (1 - t)[:, None] + caps.b[:, None] * t[:, None]).reshape(-1, 3))
        rads.append((caps.ra[:, None] * (1 - t) + caps.rb[:, None] * t).ravel())
    P, Rr = np.vstack(pts), np.concatenate(rads)
    pc = (P - cam.origin) @ cam.R
    dist = np.linalg.norm(pc, axis=1)
    if (dist <= Rr * 1.05).any():                     # the camera inside a capsule
        return 0, 0, cam.width, cam.height
    th = np.arccos(np.clip(pc[:, 2] / dist, -1, 1))
    al = np.arcsin(np.clip(Rr / dist, 0, 1))          # each sample sphere's angular radius
    keep = th - al < np.radians(100)                  # beyond: behind the image circle
    if not keep.any():
        return None
    pc, th, al = pc[keep], th[keep], al[keep]
    # directions beyond the image circle projected as if at 97 degrees (outside the image
    # anyway; the box is clipped to it)
    thc = np.minimum(th, np.radians(97))
    xy = pc[:, :2] / np.maximum(np.linalg.norm(pc[:, :2], axis=1, keepdims=True), 1e-12)
    dirs = np.concatenate([xy * np.sin(thc)[:, None], np.cos(thc)[:, None]], 1)
    uv = cam.project_cam(dirs)
    rpx = al * cam.fx * 1.4 + pad
    x0 = int(np.floor(max(0, (uv[:, 0] - rpx).min())))
    y0 = int(np.floor(max(0, (uv[:, 1] - rpx).min())))
    x1 = int(np.ceil(min(cam.width, (uv[:, 0] + rpx).max() + 1)))
    y1 = int(np.ceil(min(cam.height, (uv[:, 1] + rpx).max() + 1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _line_kernel(direction, length: float) -> np.ndarray:
    """A normalised line kernel of length px along direction (unit, image x/y)."""
    n = int(np.ceil(length)) | 1
    k = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2
    for t in np.linspace(-length / 2, length / 2, 4 * n + 1):
        x, y = c + t * direction[0], c + t * direction[1]
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < n + 2 and 0 <= y0 + dy < n + 2:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()


def _moved(T: np.ndarray, vel, omega, dt) -> np.ndarray:
    """The rigid motion over dt: rotation about the phone's centre plus a translation."""
    from .hand import rot
    M = np.eye(4)
    w = np.asarray(omega, float)
    a = float(np.linalg.norm(w)) * dt
    R = rot(w / max(np.linalg.norm(w), 1e-12), a) if a > 0 else np.eye(3)
    c = T[:3, 3]
    M[:3, :3] = R
    M[:3, 3] = c - R @ c + np.asarray(vel, float) * dt
    return M


class Renderer:
    def __init__(self, cams: dict[str, Camera], device: str = 'cuda', ss: int = 2, chunk: int = 1 << 18):
        self.cams = cams
        self.dev = torch.device(device)
        self.ss = ss
        self.chunk = chunk
        self._rays = {}

    def _dirs(self, name: str, uv: torch.Tensor) -> torch.Tensor:
        cam = self.cams[name]
        return unproject_t(cam, uv) @ _t(cam.R, self.dev).T

    def _trace_shade(self, geo, scene, o, d, canvas_t, seeds):
        n = d.shape[0]
        dn = torch.zeros(n, device=self.dev)
        em = torch.zeros(n, device=self.dev)
        cls = torch.zeros(n, dtype=torch.uint8, device=self.dev)
        hit = torch.zeros(n, dtype=torch.bool, device=self.dev)
        for s in range(0, n, self.chunk):
            dc = d[s:s + self.chunk]
            t = _trace(geo, o, dc)
            h = torch.isfinite(t)
            if h.any():
                idx = h.nonzero()[:, 0] + s
                p = o + d[idx] * t[h][:, None]
                a, b, c = shade(scene, geo, o, p, d[idx], canvas_t, seeds)
                dn[idx], em[idx], cls[idx] = a, b, c
                hit[idx] = True
        return dn, em, cls, hit

    def _render_once(self, scene, name, T_hp, caps, box, seeds, canvas_t):
        """Per pixel of box: (DN, emissive DN, class, coverage). One ray through each pixel
        centre; ss x ss rays (averaged, the class by majority) where the class changes
        within a pixel's 3 x 3 neighbourhood."""
        geo = _Geo(scene, T_hp, caps, self.dev)
        o = _t(self.cams[name].origin, self.dev)
        x0, y0, x1, y1 = box
        hh, ww = y1 - y0, x1 - x0
        ys = torch.arange(y0, y1, device=self.dev, dtype=torch.float32)
        xs = torch.arange(x0, x1, device=self.dev, dtype=torch.float32)
        Y, X = torch.meshgrid(ys, xs, indexing='ij')
        uv = torch.stack([X.reshape(-1), Y.reshape(-1)], 1)
        dn, em, cls, hit = self._trace_shade(geo, scene, o, self._dirs(name, uv), canvas_t, seeds)
        dn, em, cls, a = dn.view(hh, ww), em.view(hh, ww), cls.view(hh, ww), hit.float().view(hh, ww)
        s = self.ss
        if s > 1:
            c = cls.float()[None, None]
            mx = torch.nn.functional.max_pool2d(c, 3, 1, 1)
            mn = -torch.nn.functional.max_pool2d(-c, 3, 1, 1)
            edge = (mx != mn)[0, 0]
            idx = edge.reshape(-1).nonzero()[:, 0]
            if idx.numel():
                off = (torch.arange(s, device=self.dev, dtype=torch.float32) + 0.5) / s - 0.5
                oy, ox = torch.meshgrid(off, off, indexing='ij')
                sub = uv[idx][:, None, :] + torch.stack([ox.reshape(-1), oy.reshape(-1)], 1)[None]
                d2, e2, c2, h2 = self._trace_shade(geo, scene, o, self._dirs(name, sub.reshape(-1, 2)), canvas_t, seeds)
                k = s * s
                flat = lambda t: t.reshape(-1)  # noqa: E731
                dnf, emf, af, clsf = flat(dn), flat(em), flat(a), flat(cls)
                dnf[idx] = d2.view(-1, k).mean(1)
                emf[idx] = e2.view(-1, k).mean(1)
                af[idx] = h2.float().view(-1, k).mean(1)
                oh = torch.nn.functional.one_hot(c2.view(-1, k).long(), 9).sum(1).float()
                oh[:, 1:] += 0.1
                clsf[idx] = oh.argmax(-1).to(torch.uint8)
                dn, em, a, cls = dnf.view(hh, ww), emf.view(hh, ww), af.view(hh, ww), clsf.view(hh, ww)
        return dn, em, cls, a

    def render(self, scene: Scene, name: str, background: np.ndarray, rng: np.random.Generator):
        """(image uint8 (H, W), class mask uint8 (H, W)) of the scene in camera name over a
        real background image of the same camera."""
        cam = self.cams[name]
        lk = scene.look
        Hh, Ww = cam.height, cam.width
        bg = background.astype(np.float32)
        mask = np.zeros((Hh, Ww), np.uint8)
        box = roi(cam, scene.head_from_phone, scene.caps)
        fg = np.zeros((Hh, Ww), np.float32)          # premultiplied foreground DN
        alpha = np.zeros((Hh, Ww), np.float32)
        emis = np.zeros((Hh, Ww), np.float32)
        if box is not None:
            x0, y0, x1, y1 = box
            canvas_t = _t(scene.canvas, self.dev)
            seeds = rng.integers(0, 2 ** 31, 2)
            dn, em, cls, a = self._render_once(scene, name, scene.head_from_phone, scene.caps, box, seeds, canvas_t)
            mask[y0:y1, x0:x1] = cls.cpu().numpy()
            fg[y0:y1, x0:x1] = dn.cpu().numpy()
            emis[y0:y1, x0:x1] = em.cpu().numpy()
            alpha[y0:y1, x0:x1] = a.cpu().numpy()
            # motion blur: the foreground smeared along the phone centre's image motion, over
            # motion_px (the scene moves rigidly; the labels are at mid-exposure)
            if lk.motion_px > 0.8 and (np.any(scene.vel) or np.any(scene.omega)):
                M1 = _moved(scene.head_from_phone, scene.vel, scene.omega, 1e-3)
                c0, _ = cam.project(scene.head_from_phone[:3, 3][None])
                c1, _ = cam.project((M1 @ scene.head_from_phone)[:3, 3][None])
                v = (c1 - c0)[0]
                if np.linalg.norm(v) > 1e-9:
                    k = _line_kernel(v / np.linalg.norm(v), lk.motion_px)
                    for arr in (fg, emis, alpha):
                        arr[:] = cv2.filter2D(arr, -1, k, borderType=cv2.BORDER_CONSTANT)
        # vignetting of the foreground (the background has its own)
        if box is not None:
            vig = self._vignette(name)
            fg *= vig
            emis *= vig
        if lk.blur > 0.3:
            fg = cv2.GaussianBlur(fg, (0, 0), lk.blur)
            alpha = cv2.GaussianBlur(alpha, (0, 0), lk.blur)
        img = fg + bg * (1 - alpha)
        if lk.bloom > 0 and emis.max() > 200:
            glow = cv2.GaussianBlur(np.maximum(emis - 200, 0), (0, 0), lk.bloom_sigma)
            img = img + lk.bloom * glow
        img = img * lk.gain
        img = 255.0 * np.clip(img / 255.0, 0, None) ** lk.gamma
        img = img + rng.normal(0, 1, img.shape).astype(np.float32) * (lk.noise + 0.08 * np.sqrt(np.clip(img, 0, 255)))
        return np.clip(img, 0, 255).astype(np.uint8), mask

    def _vignette(self, name):
        if ('vig', name) not in self._rays:
            cam = self.cams[name]
            v, u = np.mgrid[0:cam.height, 0:cam.width]
            ray = cam.unproject(np.stack([u.ravel(), v.ravel()], 1).astype(float))
            th = np.arccos(np.clip(ray[:, 2], -1, 1))
            self._rays[('vig', name)] = (np.cos(0.7 * th) ** 2).reshape(cam.height, cam.width).astype(np.float32)
        return self._rays[('vig', name)]

"""Procedural 3D mesh generator and OBJ/MTL exporter for iPhone 17 Pro Max.

All dimensions are in metres in the ``fip.pose`` right-handed phone frame:
  - Origin ``(0, 0, 0)``: centre of the front glass plane.
  - ``+x``: up along the long side (towards the Dynamic Island).
  - ``+y``: short side; since ``x × y = z``, ``+y`` is viewer's left when facing the screen
    (Action, Volume+, Volume- buttons) and ``-y`` is viewer's right (Power, Camera Control).
  - ``+z``: outward normal from the front display. The body spans ``z in [-0.00825, 0.0]``
    and the separate ``display`` mesh sits at ``z = +0.0001 m`` in front of the glass.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

# Physical dimensions of iPhone 17 Pro Max (metres)
BODY_LENGTH_M = 0.1630
BODY_WIDTH_M = 0.0776
BODY_THICKNESS_M = 0.00825
BODY_CORNER_R_M = 0.0118
BODY_BEVEL_M = 0.0011

# Active OLED display dimensions (matches fip.display.SCREEN_M = (0.1584, 0.0729))
DISPLAY_LENGTH_M = 0.1584
DISPLAY_WIDTH_M = 0.0729
DISPLAY_CORNER_R_M = 0.0095
DISPLAY_Z_M = 0.0001

OPENVR_MAX_VERTICES = 65535


@dataclass(frozen=True)
class Material:
    """Wavefront MTL material parameters."""

    name: str
    kd: tuple[float, float, float]
    ka: tuple[float, float, float] = (0.05, 0.05, 0.05)
    ks: tuple[float, float, float] = (0.4, 0.4, 0.4)
    ns: float = 64.0
    d: float = 1.0
    ke: tuple[float, float, float] = (0.0, 0.0, 0.0)
    map_kd: str | None = None


@dataclass
class MeshGroup:
    """A named triangle mesh group with a single material."""

    name: str
    material: str
    vertices: np.ndarray  # (N, 3) float32, metres
    normals: np.ndarray   # (N, 3) float32, unit vectors
    uvs: np.ndarray       # (N, 2) float32, [0, 1]
    faces: np.ndarray     # (M, 3) int32, CCW outward

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])


@dataclass
class PhoneMesh:
    """Complete multi-group 3D mesh of the phone."""

    groups: list[MeshGroup]
    materials: dict[str, Material]

    @property
    def vertex_count(self) -> int:
        return sum(g.vertex_count for g in self.groups)

    @property
    def face_count(self) -> int:
        return sum(g.face_count for g in self.groups)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = np.concatenate([g.vertices for g in self.groups], axis=0)
        return pts.min(axis=0), pts.max(axis=0)

    def group(self, name: str) -> MeshGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"Unknown mesh group: {name!r}")

    def export_obj(
        self,
        out_dir: str | Path,
        name: str = "iphone17_promax",
        display_texture: str | None = None,
    ) -> tuple[Path, Path]:
        return export_obj(out_dir, mesh=self, name=name, display_texture=display_texture)


def _default_materials() -> dict[str, Material]:
    mats = [
        Material(
            name="frame",
            kd=(0.56, 0.54, 0.51),
            ka=(0.12, 0.12, 0.11),
            ks=(0.78, 0.76, 0.73),
            ns=96.0,
        ),
        Material(
            name="front_glass",
            kd=(0.03, 0.03, 0.035),
            ka=(0.01, 0.01, 0.01),
            ks=(0.65, 0.65, 0.70),
            ns=160.0,
        ),
        Material(
            name="back_glass",
            kd=(0.28, 0.29, 0.31),
            ka=(0.06, 0.06, 0.07),
            ks=(0.38, 0.39, 0.41),
            ns=48.0,
        ),
        Material(
            name="camera_plateau",
            kd=(0.35, 0.35, 0.37),
            ka=(0.08, 0.08, 0.08),
            ks=(0.58, 0.58, 0.60),
            ns=84.0,
        ),
        Material(
            name="camera_ring",
            kd=(0.64, 0.62, 0.59),
            ka=(0.14, 0.14, 0.13),
            ks=(0.88, 0.86, 0.84),
            ns=140.0,
        ),
        Material(
            name="camera_lens",
            kd=(0.02, 0.03, 0.06),
            ka=(0.01, 0.01, 0.02),
            ks=(0.92, 0.94, 1.00),
            ns=220.0,
        ),
        Material(
            name="camera_flash",
            kd=(0.84, 0.80, 0.70),
            ka=(0.18, 0.17, 0.15),
            ks=(0.60, 0.60, 0.55),
            ns=90.0,
        ),
        Material(
            name="camera_lidar",
            kd=(0.07, 0.07, 0.09),
            ka=(0.02, 0.02, 0.02),
            ks=(0.55, 0.55, 0.60),
            ns=120.0,
        ),
        Material(
            name="button",
            kd=(0.62, 0.60, 0.57),
            ka=(0.13, 0.13, 0.12),
            ks=(0.82, 0.80, 0.78),
            ns=110.0,
        ),
        Material(
            name="display",
            kd=(1.00, 1.00, 1.00),
            ka=(0.15, 0.15, 0.15),
            ks=(0.12, 0.12, 0.12),
            ns=64.0,
            ke=(0.08, 0.08, 0.08),
        ),
    ]
    return {m.name: m for m in mats}


def _rounded_rect_loop(
    length_x: float,
    width_y: float,
    radius: float,
    corner_segs: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return CCW 2D points (N, 2) and unit outward 2D normals (N, 2) in the XY plane."""
    hx = length_x * 0.5
    hy = width_y * 0.5
    r = min(radius, hx * 0.999, hy * 0.999)
    cx = hx - r
    cy = hy - r

    # 4 corners in CCW order: (+x,+y), (-x,+y), (-x,-y), (+x,-y)
    corners = [
        (cx, cy, 0.0, np.pi * 0.5),
        (-cx, cy, np.pi * 0.5, np.pi),
        (-cx, -cy, np.pi, np.pi * 1.5),
        (cx, -cy, np.pi * 1.5, np.pi * 2.0),
    ]
    pts = []
    nrms = []
    for ox, oy, a0, a1 in corners:
        angles = np.linspace(a0, a1, corner_segs + 1)
        ca = np.cos(angles)
        sa = np.sin(angles)
        pts.append(np.stack([ox + r * ca, oy + r * sa], axis=1))
        nrms.append(np.stack([ca, sa], axis=1))

    return np.concatenate(pts, axis=0), np.concatenate(nrms, axis=0)


def _merge_parts(
    name: str,
    material: str,
    parts: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> MeshGroup:
    verts_l, norms_l, uvs_l, faces_l = [], [], [], []
    offset = 0
    for v, n, uv, f in parts:
        verts_l.append(np.asarray(v, dtype=np.float32))
        norms_l.append(np.asarray(n, dtype=np.float32))
        uvs_l.append(np.asarray(uv, dtype=np.float32))
        faces_l.append(np.asarray(f, dtype=np.int32) + offset)
        offset += v.shape[0]
    return MeshGroup(
        name=name,
        material=material,
        vertices=np.concatenate(verts_l, axis=0),
        normals=np.concatenate(norms_l, axis=0),
        uvs=np.concatenate(uvs_l, axis=0),
        faces=np.concatenate(faces_l, axis=0),
    )


def _cap_rounded_rect(
    length_x: float,
    width_y: float,
    radius: float,
    z: float,
    normal_z: float,
    corner_segs: int = 10,
    center_xy: tuple[float, float] = (0.0, 0.0),
    uv_mode: str = "planar",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flat convex rounded-rect cap at height z facing +z (normal_z > 0) or -z (normal_z < 0)."""
    loop, _ = _rounded_rect_loop(length_x, width_y, radius, corner_segs=corner_segs)
    n_pts = loop.shape[0]
    cx, cy = center_xy

    verts = np.empty((n_pts + 1, 3), dtype=np.float32)
    verts[0] = (cx, cy, z)
    verts[1:, 0] = loop[:, 0] + cx
    verts[1:, 1] = loop[:, 1] + cy
    verts[1:, 2] = z

    nz = 1.0 if normal_z >= 0.0 else -1.0
    norms = np.zeros_like(verts)
    norms[:, 2] = nz

    uvs = np.empty((n_pts + 1, 2), dtype=np.float32)
    if uv_mode == "display":
        # Portrait AirPlay image viewed from +z with +x up, -y right:
        # u=0 at left (+y=+W/2), u=1 at right (-y=-W/2), v=0 at bottom (-x=-L/2), v=1 at top (+x=+L/2).
        uvs[:, 0] = np.clip(0.5 - (verts[:, 1] - cy) / width_y, 0.0, 1.0)
        uvs[:, 1] = np.clip(0.5 + (verts[:, 0] - cx) / length_x, 0.0, 1.0)
    else:
        uvs[:, 0] = np.clip(0.5 - (verts[:, 1] - cy) / max(width_y, 1e-6), 0.0, 1.0)
        uvs[:, 1] = np.clip(0.5 + (verts[:, 0] - cx) / max(length_x, 1e-6), 0.0, 1.0)

    idx = np.arange(1, n_pts + 1, dtype=np.int32)
    nxt = np.roll(idx, -1)
    if nz > 0.0:
        faces = np.stack([np.zeros(n_pts, dtype=np.int32), idx, nxt], axis=1)
    else:
        faces = np.stack([np.zeros(n_pts, dtype=np.int32), nxt, idx], axis=1)

    return verts, norms, uvs, faces


def _loft_rounded_rect_shell(
    length_x: float,
    width_y: float,
    radius: float,
    profile_rings: list[tuple[float, float, float, float]],
    corner_segs: int = 10,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loft a closed loop through profile_rings = [(inset, z, nr, nz), ...].

    Rings must be ordered from higher z towards lower z (decreasing z) so CCW outward winding
    is preserved on the outer side wall.
    """
    cx, cy = center_xy
    n_rings = len(profile_rings)
    first_loop, _ = _rounded_rect_loop(length_x, width_y, radius, corner_segs=corner_segs)
    n_pts = first_loop.shape[0]

    verts = np.empty((n_rings, n_pts, 3), dtype=np.float32)
    norms = np.empty((n_rings, n_pts, 3), dtype=np.float32)
    uvs = np.empty((n_rings, n_pts, 2), dtype=np.float32)

    u_ring = np.linspace(0.0, 1.0, n_pts, endpoint=False, dtype=np.float32)
    for r_idx, (inset, z, nr, nz) in enumerate(profile_rings):
        l_i = max(length_x - 2.0 * inset, 1e-5)
        w_i = max(width_y - 2.0 * inset, 1e-5)
        rad_i = max(radius - inset, 1e-5)
        loop, n2d = _rounded_rect_loop(l_i, w_i, rad_i, corner_segs=corner_segs)
        verts[r_idx, :, 0] = loop[:, 0] + cx
        verts[r_idx, :, 1] = loop[:, 1] + cy
        verts[r_idx, :, 2] = z

        n3 = np.stack([n2d[:, 0] * nr, n2d[:, 1] * nr, np.full(n_pts, nz)], axis=1)
        n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-8)
        norms[r_idx] = n3

        uvs[r_idx, :, 0] = u_ring
        uvs[r_idx, :, 1] = r_idx / max(n_rings - 1, 1)

    faces_list = []
    for r_idx in range(n_rings - 1):
        i0 = r_idx * n_pts + np.arange(n_pts, dtype=np.int32)
        i1 = r_idx * n_pts + (np.arange(n_pts, dtype=np.int32) + 1) % n_pts
        j0 = (r_idx + 1) * n_pts + np.arange(n_pts, dtype=np.int32)
        j1 = (r_idx + 1) * n_pts + (np.arange(n_pts, dtype=np.int32) + 1) % n_pts
        # Ring r_idx has higher z than ring r_idx+1; loop goes CCW around +z.
        # Outward normal points radially out: (j0 - i0) points -z, (i1 - i0) points CCW tangent.
        # (-z) × (CCW tangent) = outward! So (i0, j0, i1) and (i1, j0, j1) are CCW outward.
        t1 = np.stack([i0, j0, i1], axis=1)
        t2 = np.stack([i1, j0, j1], axis=1)
        faces_list.append(t1)
        faces_list.append(t2)

    return (
        verts.reshape(-1, 3),
        norms.reshape(-1, 3),
        uvs.reshape(-1, 2),
        np.concatenate(faces_list, axis=0),
    )


def _cylinder_tube(
    cx: float,
    cy: float,
    z_top: float,
    z_bot: float,
    r_outer: float,
    r_inner: float | None = None,
    segs: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Axis-aligned cylinder along z (z_top > z_bot) with outer wall and optional annular cap at z_bot.

    Used for camera lens rings on the back (-z) side, so the visible face is at z_bot facing -z.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)

    parts = []
    # Outer wall (rings from z_top down to z_bot)
    v_top = np.stack([cx + r_outer * ca, cy + r_outer * sa, np.full(segs, z_top)], axis=1)
    v_bot = np.stack([cx + r_outer * ca, cy + r_outer * sa, np.full(segs, z_bot)], axis=1)
    n_out = np.stack([ca, sa, np.zeros(segs)], axis=1)
    v_wall = np.concatenate([v_top, v_bot], axis=0)
    n_wall = np.concatenate([n_out, n_out], axis=0)
    u = np.linspace(0.0, 1.0, segs, endpoint=False)
    uv_wall = np.concatenate(
        [np.stack([u, np.zeros(segs)], axis=1), np.stack([u, np.ones(segs)], axis=1)],
        axis=0,
    )
    i0 = np.arange(segs, dtype=np.int32)
    i1 = (i0 + 1) % segs
    j0 = segs + i0
    j1 = segs + i1
    f_wall = np.concatenate(
        [np.stack([i0, j0, i1], axis=1), np.stack([i1, j0, j1], axis=1)],
        axis=0,
    )
    parts.append((v_wall, n_wall, uv_wall, f_wall))

    if r_inner is not None and r_inner < r_outer:
        # Annular face at z_bot facing -z
        v_o = np.stack([cx + r_outer * ca, cy + r_outer * sa, np.full(segs, z_bot)], axis=1)
        v_i = np.stack([cx + r_inner * ca, cy + r_inner * sa, np.full(segs, z_bot)], axis=1)
        v_ann = np.concatenate([v_o, v_i], axis=0)
        n_ann = np.tile(np.array([[0.0, 0.0, -1.0]]), (2 * segs, 1))
        uv_ann = np.concatenate(
            [np.stack([0.5 + 0.5 * ca, 0.5 + 0.5 * sa], axis=1),
             np.stack([0.5 + 0.35 * ca, 0.5 + 0.35 * sa], axis=1)],
            axis=0,
        )
        # Facing -z: clockwise when viewed from +z => (i0, i1, j0) and (i1, j1, j0) -> check:
        # (i1 - i0) is +CCW, (j0 - i0) is radially inward. (+CCW) × (inward) = +z!
        # So for -z normal we want (i0, j0, i1) and (i1, j0, j1). Wait:
        # (j0 - i0) = inward, (i1 - i0) = +CCW. (inward) × (+CCW) = -z!
        f_ann = np.concatenate(
            [np.stack([i0, j0, i1], axis=1), np.stack([i1, j0, j1], axis=1)],
            axis=0,
        )
        parts.append((v_ann, n_ann, uv_ann, f_ann))

        # Inner wall (facing radially inward towards axis)
        v_itop = np.stack([cx + r_inner * ca, cy + r_inner * sa, np.full(segs, z_top)], axis=1)
        v_ibot = np.stack([cx + r_inner * ca, cy + r_inner * sa, np.full(segs, z_bot)], axis=1)
        n_in = np.stack([-ca, -sa, np.zeros(segs)], axis=1)
        v_iw = np.concatenate([v_itop, v_ibot], axis=0)
        n_iw = np.concatenate([n_in, n_in], axis=0)
        # Opposite winding to outer wall so normal points inward
        f_iw = np.concatenate(
            [np.stack([i0, i1, j0], axis=1), np.stack([i1, j1, j0], axis=1)],
            axis=0,
        )
        parts.append((v_iw, n_iw, uv_wall, f_iw))

    grp = _merge_parts("tmp", "tmp", parts)
    return grp.vertices, grp.normals, grp.uvs, grp.faces


def _disk_neg_z(
    cx: float,
    cy: float,
    z: float,
    radius: float,
    segs: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Circular disk at z facing -z."""
    angles = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)

    verts = np.empty((segs + 1, 3), dtype=np.float32)
    verts[0] = (cx, cy, z)
    verts[1:, 0] = cx + radius * ca
    verts[1:, 1] = cy + radius * sa
    verts[1:, 2] = z

    norms = np.zeros_like(verts)
    norms[:, 2] = -1.0

    uvs = np.empty((segs + 1, 2), dtype=np.float32)
    uvs[0] = (0.5, 0.5)
    uvs[1:, 0] = 0.5 + 0.5 * ca
    uvs[1:, 1] = 0.5 + 0.5 * sa

    idx = np.arange(1, segs + 1, dtype=np.int32)
    nxt = np.roll(idx, -1)
    faces = np.stack([np.zeros(segs, dtype=np.int32), nxt, idx], axis=1)
    return verts, norms, uvs, faces


def _side_button(
    x_center: float,
    side_sign: float,
    length_x: float,
    depth_z: float,
    protrusion: float,
    z_center: float,
    body_half_y: float,
    corner_segs: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rounded pill-shaped button protruding from the +y (side_sign=+1) or -y (side_sign=-1) edge."""
    # Build in local (u=x, v=z, w=outward_y) where w=0 is inside the body edge and w=protrusion is outer face.
    r = min(depth_z * 0.45, length_x * 0.45)
    bevel = min(protrusion * 0.35, 0.00025)
    # Build as a loft in local (u, v, w) then map to (x, y, z)
    # Local frame: +u -> +x, +v -> +z, +w -> side_sign * (+y).
    # Notice determinant of [e_u, e_v, e_w] = det([[1,0,0],[0,0,1],[0,side_sign,0]]) = -side_sign.
    # To keep right-handedness, we use e_u = +x, e_v = -side_sign * z, e_w = side_sign * y!
    # Check: e_u × e_v = x × (-side_sign * z) = -side_sign * (-y) = +side_sign * y = e_w. Right-handed!
    w_base = -0.0003  # slightly embedded in frame so no gap
    w_outer = protrusion
    rings = [
        (bevel, w_outer, 0.35, 0.94),
        (0.0, w_outer - bevel, 0.95, 0.31),
        (0.0, w_base, 1.0, 0.0),
    ]
    v_shell, n_shell, uv_shell, f_shell = _loft_rounded_rect_shell(
        length_x, depth_z, r, rings, corner_segs=corner_segs
    )
    v_cap, n_cap, uv_cap, f_cap = _cap_rounded_rect(
        length_x - 2.0 * bevel,
        depth_z - 2.0 * bevel,
        max(r - bevel, 1e-5),
        z=w_outer,
        normal_z=+1.0,
        corner_segs=corner_segs,
    )
    merged = _merge_parts("btn", "button", [(v_shell, n_shell, uv_shell, f_shell), (v_cap, n_cap, uv_cap, f_cap)])

    def _map_pts(p: np.ndarray) -> np.ndarray:
        out = np.empty_like(p)
        out[:, 0] = x_center + p[:, 0]
        out[:, 1] = side_sign * (body_half_y + p[:, 2])
        out[:, 2] = z_center - side_sign * p[:, 1]
        return out

    def _map_nrm(n: np.ndarray) -> np.ndarray:
        out = np.empty_like(n)
        out[:, 0] = n[:, 0]
        out[:, 1] = side_sign * n[:, 2]
        out[:, 2] = -side_sign * n[:, 1]
        return out

    return _map_pts(merged.vertices), _map_nrm(merged.normals), merged.uvs, merged.faces


def build_iphone17_promax(
    corner_segs: int = 10,
    bevel_segs: int = 4,
    lens_segs: int = 28,
) -> PhoneMesh:
    """Build a procedural 3D mesh of iPhone 17 Pro Max in metres (``fip.pose`` frame)."""
    materials = _default_materials()
    groups: list[MeshGroup] = []

    L = BODY_LENGTH_M
    W = BODY_WIDTH_M
    T = BODY_THICKNESS_M
    R = BODY_CORNER_R_M
    B = BODY_BEVEL_M

    # 1. Contoured titanium frame (z from 0.0 down to -T)
    profile_rings: list[tuple[float, float, float, float]] = []
    # Front bevel arc: angle from pi/2 (front glass edge) to 0 (side wall)
    for k in range(bevel_segs + 1):
        ang = np.pi * 0.5 * (1.0 - k / bevel_segs)
        inset = B * (1.0 - np.cos(ang))
        z = -B * (1.0 - np.sin(ang))
        nr = float(np.cos(ang))
        nz = float(np.sin(ang))
        profile_rings.append((inset, z, nr, nz))
    # Back bevel arc: angle from 0 (side wall) to -pi/2 (back glass edge)
    for k in range(bevel_segs + 1):
        ang = -np.pi * 0.5 * (k / bevel_segs)
        inset = B * (1.0 - np.cos(ang))
        z = -(T - B) + B * np.sin(ang)
        nr = float(np.cos(ang))
        nz = float(np.sin(ang))
        profile_rings.append((inset, z, nr, nz))

    v_f, n_f, uv_f, f_f = _loft_rounded_rect_shell(L, W, R, profile_rings, corner_segs=corner_segs)
    groups.append(MeshGroup("frame", "frame", v_f, n_f, uv_f, f_f))

    # 2. Front glass bezel at z = 0.0
    v_fg, n_fg, uv_fg, f_fg = _cap_rounded_rect(
        L - 2.0 * B, W - 2.0 * B, R - B, z=0.0, normal_z=+1.0, corner_segs=corner_segs
    )
    groups.append(MeshGroup("front_glass", "front_glass", v_fg, n_fg, uv_fg, f_fg))

    # 3. Back matte glass at z = -T
    v_bg, n_bg, uv_bg, f_bg = _cap_rounded_rect(
        L - 2.0 * B, W - 2.0 * B, R - B, z=-T, normal_z=-1.0, corner_segs=corner_segs
    )
    groups.append(MeshGroup("back_glass", "back_glass", v_bg, n_bg, uv_bg, f_bg))

    # 4. Active OLED display at z = +0.0001 m with exact [0, 1] x [0, 1] UVs
    v_d, n_d, uv_d, f_d = _cap_rounded_rect(
        DISPLAY_LENGTH_M,
        DISPLAY_WIDTH_M,
        DISPLAY_CORNER_R_M,
        z=DISPLAY_Z_M,
        normal_z=+1.0,
        corner_segs=corner_segs,
        uv_mode="display",
    )
    groups.append(MeshGroup("display", "display", v_d, n_d, uv_d, f_d))

    # 5. Side buttons (+y = left when viewing front: Action, Vol+, Vol-; -y = right: Power, Camera Control)
    z_mid = -T * 0.5
    half_y = W * 0.5
    button_specs = [
        # (x_center, side_sign, length_x, depth_z, protrusion)
        (+0.045, +1.0, 0.0075, 0.0024, 0.0008),   # Action button
        (+0.029, +1.0, 0.0120, 0.0024, 0.0008),   # Volume +
        (+0.013, +1.0, 0.0120, 0.0024, 0.0008),   # Volume -
        (+0.023, -1.0, 0.0185, 0.0024, 0.0008),   # Power (Side) button
        (-0.028, -1.0, 0.0155, 0.0026, 0.0003),   # Camera Control (nearly flush)
    ]
    btn_parts = [
        _side_button(xc, sgn, lx, dz, prot, z_mid, half_y)
        for xc, sgn, lx, dz, prot in button_specs
    ]
    groups.append(_merge_parts("buttons", "button", btn_parts))

    # 6. Rear camera plateau (iPhone 17 Pro Max full-width upper camera bar on -z face)
    plat_len_x = 0.0385
    plat_wid_y = 0.0660
    plat_r = 0.0085
    plat_cx = 0.0560
    plat_cy = 0.0
    plat_h = 0.0022
    plat_bevel = 0.0007
    z_back = -T
    z_plat = z_back - plat_h
    plat_rings = [
        (0.0, z_back + 0.0002, 1.0, 0.0),
        (0.0, z_plat + plat_bevel, 0.96, -0.28),
        (plat_bevel, z_plat, 0.35, -0.94),
    ]
    p_shell = _loft_rounded_rect_shell(
        plat_len_x, plat_wid_y, plat_r, plat_rings, corner_segs=corner_segs, center_xy=(plat_cx, plat_cy)
    )
    p_cap = _cap_rounded_rect(
        plat_len_x - 2.0 * plat_bevel,
        plat_wid_y - 2.0 * plat_bevel,
        plat_r - plat_bevel,
        z=z_plat,
        normal_z=-1.0,
        corner_segs=corner_segs,
        center_xy=(plat_cx, plat_cy),
    )
    groups.append(_merge_parts("camera_plateau", "camera_plateau", [p_shell, p_cap]))

    # 7. Three rear camera lenses (top-left of back view = +x, -y side)
    lens_positions = [
        (0.0655, -0.0205),  # Main 48MP
        (0.0465, -0.0205),  # Ultra Wide 48MP
        (0.0560, -0.0040),  # Telephoto 48MP
    ]
    lens_r_outer = 0.0078
    lens_r_inner = 0.0061
    lens_h = 0.0020
    z_lens_top = z_plat + 0.0002
    z_lens_rim = z_plat - lens_h
    z_lens_glass = z_lens_rim + 0.0004

    ring_parts = []
    glass_parts = []
    for lx, ly in lens_positions:
        ring_parts.append(
            _cylinder_tube(lx, ly, z_lens_top, z_lens_rim, lens_r_outer, lens_r_inner, segs=lens_segs)
        )
        glass_parts.append(_disk_neg_z(lx, ly, z_lens_glass, lens_r_inner + 0.0001, segs=lens_segs))
    groups.append(_merge_parts("camera_rings", "camera_ring", ring_parts))
    groups.append(_merge_parts("camera_lenses", "camera_lens", glass_parts))

    # 8. Flash & LiDAR scanner on the +y side of the plateau (top-right when viewing back)
    flash_x, flash_y = 0.0655, 0.0215
    lidar_x, lidar_y = 0.0465, 0.0215
    z_acc = z_plat - 0.00015
    groups.append(
        _merge_parts(
            "camera_flash",
            "camera_flash",
            [_disk_neg_z(flash_x, flash_y, z_acc, 0.0030, segs=20)],
        )
    )
    groups.append(
        _merge_parts(
            "camera_lidar",
            "camera_lidar",
            [_disk_neg_z(lidar_x, lidar_y, z_acc, 0.0034, segs=20)],
        )
    )

    return PhoneMesh(groups=groups, materials=materials)


def export_obj(
    out_dir: str | Path,
    mesh: PhoneMesh | None = None,
    name: str = "iphone17_promax",
    display_texture: str | None = None,
) -> tuple[Path, Path]:
    """Export the 3D phone mesh to standard Wavefront ``.obj`` + ``.mtl`` files.

    Compatible with OpenVR ``IVRRenderModels`` (single-precision vertices, unit normals,
    UV coordinates, triangle faces, < 65,535 vertices).
    """
    if mesh is None:
        mesh = build_iphone17_promax()
    if mesh.vertex_count >= OPENVR_MAX_VERTICES:
        raise ValueError(
            f"Mesh has {mesh.vertex_count} vertices, exceeding OpenVR limit ({OPENVR_MAX_VERTICES})"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    obj_path = out_path / f"{name}.obj"
    mtl_path = out_path / f"{name}.mtl"

    # Write .mtl
    mtl_lines = [f"# Material library for {name} (iPhone 17 Pro Max, metres)"]
    for mat in mesh.materials.values():
        mtl_lines.append("")
        mtl_lines.append(f"newmtl {mat.name}")
        mtl_lines.append(f"Ka {mat.ka[0]:.4f} {mat.ka[1]:.4f} {mat.ka[2]:.4f}")
        mtl_lines.append(f"Kd {mat.kd[0]:.4f} {mat.kd[1]:.4f} {mat.kd[2]:.4f}")
        mtl_lines.append(f"Ks {mat.ks[0]:.4f} {mat.ks[1]:.4f} {mat.ks[2]:.4f}")
        if any(c > 0.0 for c in mat.ke):
            mtl_lines.append(f"Ke {mat.ke[0]:.4f} {mat.ke[1]:.4f} {mat.ke[2]:.4f}")
        mtl_lines.append(f"Ns {mat.ns:.2f}")
        mtl_lines.append(f"d {mat.d:.4f}")
        mtl_lines.append("illum 2")
        tex = display_texture if mat.name == "display" and display_texture else mat.map_kd
        if tex:
            mtl_lines.append(f"map_Kd {tex}")
    mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    # Write .obj
    obj_lines = [
        f"# {name} procedural 3D model (metres, fip.pose coordinate system)",
        f"# vertices: {mesh.vertex_count}, faces: {mesh.face_count}",
        f"mtllib {mtl_path.name}",
    ]
    v_offset = 1  # Wavefront OBJ is 1-indexed
    for grp in mesh.groups:
        obj_lines.append("")
        obj_lines.append(f"o {grp.name}")
        obj_lines.append(f"g {grp.name}")
        obj_lines.append(f"usemtl {grp.material}")
        for vx, vy, vz in grp.vertices:
            obj_lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for u, v in grp.uvs:
            obj_lines.append(f"vt {u:.6f} {v:.6f}")
        for nx, ny, nz in grp.normals:
            obj_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
        for a, b, c in grp.faces + v_offset:
            obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        v_offset += grp.vertex_count

    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path

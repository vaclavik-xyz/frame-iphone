"""Pure-Python binary glTF 2.0 (``.glb``) loader for ``fip.phone3d``.

Uses only Python stdlib (``struct``, ``json``, ``pathlib``, ``dataclasses``), ``numpy``,
and ``cv2`` — no extra pip packages required.

Normalizes the loaded phone model into the ``fip.pose`` right-handed coordinate frame:
  - ``+x``: up along the long side (towards the Dynamic Island / top of the phone)
  - ``+y``: short side, viewer's left when facing the display (Action / Volume buttons)
  - ``+z``: outward normal from the front display, front glass / display centred at ``(0, 0, 0)``

Physical dimensions are normalized to the iPhone 17 Pro Max specification:
  - Body: ``163.0 x 77.6 x 8.25 mm`` (``BODY_LENGTH_M x BODY_WIDTH_M x BODY_THICKNESS_M``)
  - Active display (``screen.001``): ``158.4 x 72.9 mm`` (``DISPLAY_LENGTH_M x DISPLAY_WIDTH_M``)
    at ``z = 0``, normals facing ``+z``, UVs in ``[0, 1]^2`` (``u = 0`` at ``+y`` left,
    ``u = 1`` at ``-y`` right, ``v = 1`` at ``+x`` top, ``v = 0`` at ``-x`` bottom).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct

import cv2
import numpy as np

from .mesh import (
    BODY_LENGTH_M,
    BODY_THICKNESS_M,
    BODY_WIDTH_M,
    DISPLAY_LENGTH_M,
    DISPLAY_WIDTH_M,
    Material,
    MeshGroup,
    PhoneMesh,
)

_GLB_MAGIC = b"glTF"
_CHUNK_JSON = b"JSON"
_CHUNK_BIN = b"BIN\x00"

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Standard Sketchfab/Blender iPhone GLB -> fip.pose proper rotation (det = +1):
#   fip +x (long, up)    = +glb_y
#   fip +y (short, left) = -glb_z
#   fip +z (front out)   = -glb_x
_R_GLB_TO_FIP = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass
class GlbMaterial:
    """PBR material extracted from a glTF 2.0 ``.glb`` file."""

    name: str
    base_color_linear: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    alpha_mode: str = "OPAQUE"  # OPAQUE, MASK, BLEND
    double_sided: bool = True
    texture_rgba: np.ndarray | None = None  # (H, W, 4) uint8 sRGB if present

    @property
    def base_color_srgb(self) -> tuple[float, float, float, float]:
        r, g, b, a = self.base_color_linear
        return (
            float(np.clip(r, 0.0, 1.0) ** (1.0 / 2.2)),
            float(np.clip(g, 0.0, 1.0) ** (1.0 / 2.2)),
            float(np.clip(b, 0.0, 1.0) ** (1.0 / 2.2)),
            float(np.clip(a, 0.0, 1.0)),
        )


@dataclass
class GlbPart:
    """One normalized triangle mesh part from a ``.glb`` file."""

    name: str
    material_name: str
    material: GlbMaterial
    vertices: np.ndarray  # (N, 3) float32, metres in fip.pose frame
    normals: np.ndarray   # (N, 3) float32, unit vectors
    uvs: np.ndarray       # (N, 2) float32
    faces: np.ndarray     # (M, 3) uint32
    is_screen: bool = False

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])


@dataclass
class GlbPhoneModel:
    """Loaded and normalized 3D phone model with separated display and body parts."""

    screen: GlbPart
    body_parts: list[GlbPart]
    source_path: str = ""
    raw_vertex_count: int = 0
    _parts: list[GlbPart] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._parts = [*self.body_parts, self.screen]

    @property
    def parts(self) -> list[GlbPart]:
        return self._parts

    @property
    def vertex_count(self) -> int:
        return sum(p.vertex_count for p in self._parts)

    @property
    def face_count(self) -> int:
        return sum(p.face_count for p in self._parts)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = np.concatenate([p.vertices for p in self._parts], axis=0)
        return pts.min(axis=0), pts.max(axis=0)

    def part(self, material_or_name: str) -> GlbPart:
        for p in self._parts:
            if p.material_name == material_or_name or p.name == material_or_name:
                return p
        raise KeyError(f"Unknown GLB part: {material_or_name!r}")

    def to_phone_mesh(self) -> PhoneMesh:
        """Convert to ``PhoneMesh`` so it works directly with ``fip.phone3d.preview``."""
        groups: list[MeshGroup] = []
        materials: dict[str, Material] = {}
        for p in self._parts:
            mat_key = "display" if p.is_screen else p.material_name
            r, g, b, a = p.material.base_color_srgb
            m = p.material.metallic
            rough = p.material.roughness
            # Convert PBR metallic/roughness to Blinn-Phong for preview.py
            kd = (r * (1.0 - 0.55 * m), g * (1.0 - 0.55 * m), b * (1.0 - 0.55 * m))
            ka = (r * 0.18, g * 0.18, b * 0.18)
            spec_base = 0.08 + 0.82 * (1.0 - rough)
            ks = (
                spec_base * (1.0 - m + m * r),
                spec_base * (1.0 - m + m * g),
                spec_base * (1.0 - m + m * b),
            )
            ns = float(np.clip(8.0 + 180.0 * (1.0 - rough) ** 2, 8.0, 200.0))
            materials[mat_key] = Material(
                name=mat_key,
                kd=(1.0, 1.0, 1.0) if p.is_screen else kd,
                ka=(0.0, 0.0, 0.0) if p.is_screen else ka,
                ks=(0.18, 0.18, 0.18) if p.is_screen else ks,
                ns=120.0 if p.is_screen else ns,
                d=a,
                ke=p.material.emissive,
            )
            groups.append(
                MeshGroup(
                    name="display" if p.is_screen else p.material_name,
                    material=mat_key,
                    vertices=p.vertices.astype(np.float32, copy=False),
                    normals=p.normals.astype(np.float32, copy=False),
                    uvs=p.uvs.astype(np.float32, copy=False),
                    faces=p.faces.astype(np.int32, copy=False),
                )
            )
        return PhoneMesh(groups=groups, materials=materials)


def _quat_to_mat3(q: list[float] | np.ndarray) -> np.ndarray:
    """Convert glTF quaternion ``[x, y, z, w]`` to a 3x3 rotation matrix."""
    x, y, z, w = [float(v) for v in q]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n > 0.0:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    M = np.eye(4, dtype=np.float64)
    if "translation" in node:
        M[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
    R = _quat_to_mat3(node["rotation"]) if "rotation" in node else np.eye(3, dtype=np.float64)
    S = np.diag(np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64))
    M[:3, :3] = R @ S
    return M


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    dtype = _COMP_DTYPE[int(acc["componentType"])]
    ncomp = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    elem_bytes = np.dtype(dtype).itemsize * ncomp
    stride = int(bv.get("byteStride", 0))

    if stride and stride != elem_bytes:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=count * stride, offset=offset)
        raw = raw.reshape(count, stride)[:, :elem_bytes]
        arr = np.frombuffer(raw.tobytes(), dtype=dtype).reshape(count, ncomp)
    else:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * ncomp, offset=offset).reshape(count, ncomp)

    if acc.get("normalized", False):
        if dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        elif dtype == np.int8:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif dtype == np.int16:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)

    return arr[:, 0] if ncomp == 1 else arr


def _decode_glb_images(gltf: dict, bin_data: bytes) -> list[np.ndarray | None]:
    out: list[np.ndarray | None] = []
    for img_info in gltf.get("images", []):
        if "bufferView" not in img_info:
            out.append(None)
            continue
        bv = gltf["bufferViews"][img_info["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=length, offset=off)
        dec = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if dec is None:
            out.append(None)
            continue
        if dec.ndim == 2:
            rgba = cv2.cvtColor(dec, cv2.COLOR_GRAY2RGBA)
        elif dec.shape[2] == 3:
            rgba = cv2.cvtColor(dec, cv2.COLOR_BGR2RGBA)
        elif dec.shape[2] == 4:
            rgba = cv2.cvtColor(dec, cv2.COLOR_BGRA2RGBA)
        else:
            rgba = dec[..., :4]
        out.append(np.ascontiguousarray(rgba, dtype=np.uint8))
    return out


def _parse_glb_chunks(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"File too small to be a valid GLB: {path}")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"Unsupported GLB header ({magic!r}, v{version}) in {path}")

    pos = 12
    gltf_json: dict | None = None
    bin_data = b""
    while pos + 8 <= min(len(data), total_len):
        chunk_len, chunk_type = struct.unpack_from("<I4s", data, pos)
        pos += 8
        chunk_bytes = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == _CHUNK_JSON:
            gltf_json = json.loads(chunk_bytes.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_data = chunk_bytes
    if gltf_json is None:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")
    return gltf_json, bin_data


def _compute_flat_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(lens, 1e-12)).astype(np.float32)


def _compact_mesh(
    vertices: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep only vertices referenced by ``faces`` and remap face indices."""
    used = np.unique(faces.ravel())
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return (
        np.ascontiguousarray(vertices[used], dtype=np.float32),
        np.ascontiguousarray(normals[used], dtype=np.float32),
        np.ascontiguousarray(uvs[used], dtype=np.float32),
        np.ascontiguousarray(remap[faces], dtype=np.uint32),
    )


def load_glb(
    path: str | Path,
    screen_material: str = "screen.001",
    body_length_m: float = BODY_LENGTH_M,
    body_width_m: float = BODY_WIDTH_M,
    body_thickness_m: float = BODY_THICKNESS_M,
    display_length_m: float = DISPLAY_LENGTH_M,
    display_width_m: float = DISPLAY_WIDTH_M,
) -> GlbPhoneModel:
    """Load a binary glTF 2.0 phone model and normalize it into ``fip.pose`` coordinates."""
    glb_path = Path(path)
    gltf, bin_data = _parse_glb_chunks(glb_path)
    images = _decode_glb_images(gltf, bin_data)
    textures = gltf.get("textures", [])

    # Parse materials
    parsed_mats: list[GlbMaterial] = []
    for idx, m in enumerate(gltf.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        tex_rgba = None
        if "baseColorTexture" in pbr:
            tex_idx = int(pbr["baseColorTexture"]["index"])
            if 0 <= tex_idx < len(textures):
                src_idx = int(textures[tex_idx]["source"])
                if 0 <= src_idx < len(images):
                    tex_rgba = images[src_idx]
        em = m.get("emissiveFactor", [0.0, 0.0, 0.0])
        parsed_mats.append(
            GlbMaterial(
                name=str(m.get("name", f"mat_{idx}")),
                base_color_linear=(float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3])),
                metallic=float(pbr.get("metallicFactor", 0.0)),
                roughness=float(pbr.get("roughnessFactor", 0.5)),
                emissive=(float(em[0]), float(em[1]), float(em[2])),
                alpha_mode=str(m.get("alphaMode", "OPAQUE")),
                double_sided=bool(m.get("doubleSided", False)),
                texture_rgba=tex_rgba,
            )
        )

    # Walk scene graph for world transforms
    nodes = gltf.get("nodes", [])
    world_mats: dict[int, np.ndarray] = {}

    def _walk(node_idx: int, parent_m: np.ndarray) -> None:
        m = parent_m @ _node_local_matrix(nodes[node_idx])
        world_mats[node_idx] = m
        for ch in nodes[node_idx].get("children", []):
            _walk(int(ch), m)

    scene_idx = int(gltf.get("scene", 0))
    for root in gltf["scenes"][scene_idx].get("nodes", []):
        _walk(int(root), np.eye(4, dtype=np.float64))

    # Extract all mesh primitives into GLB world space
    raw_parts: list[dict] = []
    raw_vert_total = 0
    for node_idx, node in enumerate(nodes):
        if "mesh" not in node or node_idx not in world_mats:
            continue
        M = world_mats[node_idx]
        R = M[:3, :3]
        t = M[:3, 3]
        det = float(np.linalg.det(R))
        Nmat = np.linalg.inv(R).T
        mesh_def = gltf["meshes"][int(node["mesh"])]
        mesh_name = str(mesh_def.get("name", f"mesh_{node['mesh']}"))

        for pi, prim in enumerate(mesh_def.get("primitives", [])):
            mode = int(prim.get("mode", 4))
            if mode != 4:
                continue  # only TRIANGLES
            attrs = prim["attributes"]
            pos = _read_accessor(gltf, bin_data, int(attrs["POSITION"])).astype(np.float64)
            raw_vert_total += len(pos)
            pos_w = pos @ R.T + t

            if "indices" in prim:
                faces = _read_accessor(gltf, bin_data, int(prim["indices"])).astype(np.uint32).reshape(-1, 3)
            else:
                faces = np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)
            if det < 0.0:
                faces = faces[:, [0, 2, 1]]

            if "NORMAL" in attrs:
                nor = _read_accessor(gltf, bin_data, int(attrs["NORMAL"])).astype(np.float64)
                nor_w = nor @ Nmat.T
                nor_w /= np.maximum(np.linalg.norm(nor_w, axis=1, keepdims=True), 1e-12)
            else:
                nor_w = _compute_flat_normals(pos_w, faces).astype(np.float64)

            if "TEXCOORD_0" in attrs:
                uv = _read_accessor(gltf, bin_data, int(attrs["TEXCOORD_0"])).astype(np.float64)
            else:
                uv = np.zeros((len(pos), 2), dtype=np.float64)

            mat_idx = int(prim.get("material", 0))
            mat = parsed_mats[mat_idx] if 0 <= mat_idx < len(parsed_mats) else GlbMaterial(name="default")
            part_name = mesh_name if pi == 0 else f"{mesh_name}_{pi}"

            # Rotate from GLB world space into fip.pose orientation
            pos_fip = pos_w @ _R_GLB_TO_FIP.T
            nor_fip = nor_w @ _R_GLB_TO_FIP.T
            nor_fip /= np.maximum(np.linalg.norm(nor_fip, axis=1, keepdims=True), 1e-12)

            raw_parts.append(
                {
                    "name": part_name,
                    "mat": mat,
                    "pos": pos_fip,
                    "nor": nor_fip,
                    "uv": uv,
                    "faces": faces,
                }
            )

    if not raw_parts:
        raise ValueError(f"No triangle meshes found in GLB: {glb_path}")

    # Find screen part
    screen_idx: int | None = None
    for i, rp in enumerate(raw_parts):
        if rp["mat"].name == screen_material or screen_material in rp["name"]:
            screen_idx = i
            break
    if screen_idx is None:
        raise ValueError(f"Screen material {screen_material!r} not found in {glb_path}")

    # Determine physical normalization (centre + scale) in fip.pose frame:
    # - X/Y centre from the screen (front display centred at (0, 0))
    # - Z front reference from the frontmost vertex of screen/front glass -> z = 0
    # - Length/width scale from main body shell (prefer 'basecolor.001' if present, else all parts)
    # - Thickness scale from front glass to back glass (prefer 'Material.005' back panel if present)
    scr_pos = raw_parts[screen_idx]["pos"]
    cx = 0.5 * (scr_pos[:, 0].min() + scr_pos[:, 0].max())
    cy = 0.5 * (scr_pos[:, 1].min() + scr_pos[:, 1].max())
    z_front = float(scr_pos[:, 2].max())

    body_ref = next((rp for rp in raw_parts if rp["mat"].name == "basecolor.001"), None)
    if body_ref is not None:
        bpos = body_ref["pos"]
        raw_len = float(bpos[:, 0].max() - bpos[:, 0].min())
        raw_wid = float(bpos[:, 1].max() - bpos[:, 1].min())
    else:
        all_p = np.concatenate([rp["pos"] for rp in raw_parts], axis=0)
        raw_len = float(all_p[:, 0].max() - all_p[:, 0].min())
        raw_wid = float(all_p[:, 1].max() - all_p[:, 1].min())

    back_ref = next((rp for rp in raw_parts if rp["mat"].name == "Material.005"), None)
    if back_ref is not None:
        z_back = float(np.median(back_ref["pos"][:, 2]))
        raw_thick = max(z_front - z_back, 1e-6)
    else:
        all_p = np.concatenate([rp["pos"] for rp in raw_parts], axis=0)
        raw_thick = max(z_front - float(all_p[:, 2].min()), 1e-6)

    scale_vec = np.array(
        [
            body_length_m / raw_len,
            body_width_m / raw_wid,
            body_thickness_m / raw_thick,
        ],
        dtype=np.float64,
    )
    inv_scale = 1.0 / scale_vec
    origin = np.array([cx, cy, z_front], dtype=np.float64)

    body_parts: list[GlbPart] = []
    screen_part: GlbPart | None = None
    bezel_backing: GlbPart | None = None

    for i, rp in enumerate(raw_parts):
        pos = (rp["pos"] - origin) * scale_vec
        nor = rp["nor"] * inv_scale
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)
        faces = rp["faces"].copy()
        uv = rp["uv"].copy()
        mat: GlbMaterial = rp["mat"]

        if i == screen_idx:
            # Separate the main flat display triangles from any thin bezel rim triangles.
            v0, v1, v2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = np.linalg.norm(fn, axis=1)
            fn_unit = fn / np.maximum(fn_len[:, None], 1e-12)
            areas = 0.5 * fn_len

            # Main flat OLED plane: triangles nearly parallel to XY plane (|nz| > 0.9)
            # In the Sketchfab GLB, the main screen panel sits at one flat z-level and has
            # largest total area (its winding may point -z because doubleSided=True).
            planar = np.abs(fn_unit[:, 2]) > 0.9
            pos_z_area = float(areas[planar & (fn_unit[:, 2] > 0.0)].sum())
            neg_z_area = float(areas[planar & (fn_unit[:, 2] < 0.0)].sum())
            if neg_z_area > pos_z_area:
                main_mask = planar & (fn_unit[:, 2] < 0.0)
            else:
                main_mask = planar & (fn_unit[:, 2] > 0.0)

            main_faces = faces[main_mask].copy()
            # Ensure every screen triangle is CCW when viewed from +z (face normal -> +z)
            mv0, mv1, mv2 = pos[main_faces[:, 0]], pos[main_faces[:, 1]], pos[main_faces[:, 2]]
            mfn_z = np.cross(mv1 - mv0, mv2 - mv0)[:, 2]
            flip = mfn_z < 0.0
            if np.any(flip):
                main_faces[flip] = main_faces[flip][:, [0, 2, 1]]

            # Build a dark bezel backing from the original un-shrunk screen footprint at z = -0.00012 m
            # so there is no gap between the 158.4x72.9 mm active OLED and the metal frame.
            bez_v, _, bez_uv, bez_f = _compact_mesh(pos, nor, uv, main_faces)
            bez_v[:, 2] = -0.00012
            bez_n = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(bez_v), 1))
            bezel_backing = GlbPart(
                name="screen_bezel_backing",
                material_name="screen_bezel",
                material=GlbMaterial(
                    name="screen_bezel",
                    base_color_linear=(0.008, 0.008, 0.010, 1.0),
                    metallic=0.0,
                    roughness=0.15,
                    alpha_mode="OPAQUE",
                    double_sided=True,
                ),
                vertices=bez_v,
                normals=bez_n,
                uvs=bez_uv,
                faces=bez_f,
                is_screen=False,
            )

            # Compact the active screen mesh and normalize to exact display size at z = 0
            sv, _, _, sf = _compact_mesh(pos, nor, uv, main_faces)
            s_cx = 0.5 * (sv[:, 0].min() + sv[:, 0].max())
            s_cy = 0.5 * (sv[:, 1].min() + sv[:, 1].max())
            s_len = max(float(sv[:, 0].max() - sv[:, 0].min()), 1e-6)
            s_wid = max(float(sv[:, 1].max() - sv[:, 1].min()), 1e-6)
            sv[:, 0] = (sv[:, 0] - s_cx) * (display_length_m / s_len)
            sv[:, 1] = (sv[:, 1] - s_cy) * (display_width_m / s_wid)
            sv[:, 2] = 0.0

            sn = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(sv), 1))
            # Planar UV matching fip.phone3d.mesh:
            #   u = 0 at +y (viewer's left), u = 1 at -y (viewer's right)
            #   v = 1 at +x (top / Dynamic Island), v = 0 at -x (bottom)
            u = np.clip((0.5 * display_width_m - sv[:, 1]) / display_width_m, 0.0, 1.0)
            v = np.clip((sv[:, 0] + 0.5 * display_length_m) / display_length_m, 0.0, 1.0)
            suv = np.stack([u, v], axis=-1).astype(np.float32)

            screen_part = GlbPart(
                name=rp["name"],
                material_name=mat.name,
                material=mat,
                vertices=np.ascontiguousarray(sv, dtype=np.float32),
                normals=np.ascontiguousarray(sn, dtype=np.float32),
                uvs=np.ascontiguousarray(suv, dtype=np.float32),
                faces=np.ascontiguousarray(sf, dtype=np.uint32),
                is_screen=True,
            )
            continue

        # Slight z-offset for transparent front cover glass to avoid z-fighting with screen at z = 0
        if mat.alpha_mode == "BLEND" and mat.name == "glass.002":
            front_mask = pos[:, 2] > -0.0005
            pos[front_mask, 2] += 0.00008

        body_parts.append(
            GlbPart(
                name=rp["name"],
                material_name=mat.name,
                material=mat,
                vertices=np.ascontiguousarray(pos, dtype=np.float32),
                normals=np.ascontiguousarray(nor, dtype=np.float32),
                uvs=np.ascontiguousarray(uv, dtype=np.float32),
                faces=np.ascontiguousarray(faces, dtype=np.uint32),
                is_screen=False,
            )
        )

    assert screen_part is not None
    if bezel_backing is not None:
        body_parts.append(bezel_backing)

    return GlbPhoneModel(
        screen=screen_part,
        body_parts=body_parts,
        source_path=str(glb_path),
        raw_vertex_count=raw_vert_total,
    )


def render_glb_preview(
    glb_path: str | Path,
    out_path: str | Path,
    display_texture: np.ndarray | None = None,
    panel_size: tuple[int, int] = (480, 620),
) -> Path:
    """Render a fast front + back 3/4 software preview PNG of a normalized ``.glb`` model.

    Uses painter-sorted OpenCV rasterization for body triangles and perspective-correct
    z-buffered UV mapping for the ``screen.001`` display so orientation, normals, and UVs
    can be visually verified in seconds.
    """
    from .preview import _look_at, _make_background, make_test_display_texture

    model = load_glb(glb_path)
    if display_texture is None:
        display_texture = make_test_display_texture()

    tex_rgb = cv2.cvtColor(display_texture, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tex_h, tex_w = tex_rgb.shape[:2]

    pw, ph = panel_size
    center = np.array([0.0, 0.0, -BODY_THICKNESS_M * 0.5], dtype=np.float64)

    def _render_one(eye: tuple[float, float, float]) -> np.ndarray:
        eye_v = np.asarray(eye, dtype=np.float64)
        right, cam_up, fwd = _look_at(eye_v, center, np.array([1.0, 0.0, 0.0]))
        R_cam = np.stack([right, cam_up, fwd], axis=0)
        fy = 0.5 * ph / np.tan(np.radians(34.0) * 0.5)
        fx = fy
        cx, cy = pw * 0.5, ph * 0.5

        key_dir = 0.55 * right + 0.60 * cam_up - 0.58 * fwd
        key_dir /= np.linalg.norm(key_dir)
        fill_dir = -0.70 * right + 0.25 * cam_up - 0.67 * fwd
        fill_dir /= np.linalg.norm(fill_dir)

        canvas = (_make_background(pw, ph)[:, :, ::-1] * 255.0).astype(np.uint8)
        z_buf = np.full((ph, pw), np.inf, dtype=np.float32)

        # Collect all opaque body triangles for painter-sorted cv2.fillConvexPoly
        opaque_polys: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
        blend_polys: list[tuple[float, np.ndarray, tuple[int, int, int], float]] = []

        for part in model.body_parts:
            verts = part.vertices.astype(np.float64)
            faces = part.faces
            rel = verts - eye_v[None, :]
            p_cam = rel @ R_cam.T
            zc = p_cam[:, 2]
            inv_z = 1.0 / np.maximum(zc, 1e-5)
            sx = cx + fx * (p_cam[:, 0] * inv_z)
            sy = cy - fy * (p_cam[:, 1] * inv_z)

            v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            fn_unit = fn / np.maximum(fn_len, 1e-12)
            tri_c = (v0 + v1 + v2) / 3.0
            view_v = eye_v[None, :] - tri_c
            view_v /= np.maximum(np.linalg.norm(view_v, axis=1, keepdims=True), 1e-12)

            # Double-sided normal flip towards camera
            flip_n = np.einsum("ij,ij->i", fn_unit, view_v) < 0.0
            fn_unit[flip_n] = -fn_unit[flip_n]

            tri_z = (zc[faces[:, 0]] + zc[faces[:, 1]] + zc[faces[:, 2]]) / 3.0
            valid = (zc[faces[:, 0]] > 0.02) & (zc[faces[:, 1]] > 0.02) & (zc[faces[:, 2]] > 0.02)
            vis = np.nonzero(valid)[0]
            if vis.size == 0:
                continue

            r, g, b, a = part.material.base_color_srgb
            met = part.material.metallic
            rough = part.material.roughness
            base_rgb = np.array([r, g, b], dtype=np.float64)

            nd_k = np.maximum(fn_unit[vis] @ key_dir, 0.0)
            nd_f = np.maximum(fn_unit[vis] @ fill_dir, 0.0)
            h_k = key_dir[None, :] + view_v[vis]
            h_k /= np.maximum(np.linalg.norm(h_k, axis=1, keepdims=True), 1e-12)
            ns = np.clip(10.0 + 140.0 * (1.0 - rough) ** 2, 10.0, 160.0)
            spec = np.maximum(np.einsum("ij,ij->i", fn_unit[vis], h_k), 0.0) ** ns

            diff = base_rgb[None, :] * (0.18 + 0.72 * nd_k[:, None] + 0.30 * nd_f[:, None]) * (1.0 - 0.35 * met)
            spec_col = (1.0 - met + met * base_rgb)[None, :] * (0.65 * (1.0 - 0.6 * rough)) * spec[:, None]
            cols = np.clip(diff + spec_col, 0.0, 1.0)
            cols_u8 = (cols[:, ::-1] * 255.0).astype(np.uint8)  # BGR

            f_vis = faces[vis]
            pts = np.stack([sx[f_vis], sy[f_vis]], axis=-1).round().astype(np.int32)
            tz = tri_z[vis]

            if part.material.alpha_mode == "BLEND" and a < 0.95:
                # Only draw transparent glass on the camera-facing side in the painter preview
                cam_dist_center = float(np.linalg.norm(eye_v - center))
                for k in range(len(vis)):
                    if float(tz[k]) < cam_dist_center:
                        blend_polys.append((float(tz[k]), pts[k], tuple(int(c) for c in cols_u8[k]), a))
            else:
                for k in range(len(vis)):
                    opaque_polys.append((float(tz[k]), pts[k], tuple(int(c) for c in cols_u8[k])))

        opaque_polys.sort(key=lambda item: item[0], reverse=True)
        for _, poly, col in opaque_polys:
            cv2.fillConvexPoly(canvas, poly, col, lineType=cv2.LINE_AA)

        # Render the screen.001 display with perspective-correct UV mapping (only when facing camera)
        scr = model.screen
        s_verts = scr.vertices.astype(np.float64)
        s_uvs = scr.uvs.astype(np.float64)
        s_faces = scr.faces
        rel = s_verts - eye_v[None, :]
        p_cam = rel @ R_cam.T
        zc = p_cam[:, 2]
        inv_z = 1.0 / np.maximum(zc, 1e-5)
        sx = cx + fx * (p_cam[:, 0] * inv_z)
        sy = cy - fy * (p_cam[:, 1] * inv_z)

        v0, v1, v2 = s_verts[s_faces[:, 0]], s_verts[s_faces[:, 1]], s_verts[s_faces[:, 2]]
        f_norm = np.cross(v1 - v0, v2 - v0)
        view_vec = eye_v[None, :] - v0
        front = (np.einsum("ij,ij->i", f_norm, view_vec) > 0.0) & (zc[s_faces[:, 0]] > 0.02)

        for fi in np.nonzero(front)[0]:
            i0, i1, i2 = s_faces[fi]
            x0, y0 = sx[i0], sy[i0]
            x1, y1 = sx[i1], sy[i1]
            x2, y2 = sx[i2], sy[i2]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-4:
                continue
            inv_area = 1.0 / area
            min_x = max(int(np.floor(min(x0, x1, x2))), 0)
            max_x = min(int(np.ceil(max(x0, x1, x2))), pw - 1)
            min_y = max(int(np.floor(min(y0, y1, y2))), 0)
            max_y = min(int(np.ceil(max(y0, y1, y2))), ph - 1)
            if min_x > max_x or min_y > max_y:
                continue
            xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
            px, py = np.meshgrid(xs, ys)
            w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_area
            w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_area
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            q0 = w0[inside] * inv_z[i0]
            q1 = w1[inside] * inv_z[i1]
            q2 = w2[inside] * inv_z[i2]
            q_sum = q0 + q1 + q2
            depth = (1.0 / q_sum).astype(np.float32)
            sub_z = z_buf[min_y : max_y + 1, min_x : max_x + 1]
            z_pass = depth < sub_z[inside]
            if not np.any(z_pass):
                continue
            iy, ix = np.nonzero(inside)
            iy, ix = iy[z_pass], ix[z_pass]
            sub_z[iy, ix] = depth[z_pass]
            b0 = (q0[z_pass] / q_sum[z_pass])[:, None]
            b1 = (q1[z_pass] / q_sum[z_pass])[:, None]
            b2 = (q2[z_pass] / q_sum[z_pass])[:, None]
            uv_p = b0 * s_uvs[i0] + b1 * s_uvs[i1] + b2 * s_uvs[i2]
            tu = np.clip(np.round(uv_p[:, 0] * (tex_w - 1)).astype(np.int32), 0, tex_w - 1)
            tv = np.clip(np.round((1.0 - uv_p[:, 1]) * (tex_h - 1)).astype(np.int32), 0, tex_h - 1)
            rgb = tex_rgb[tv, tu]
            sub_c = canvas[min_y : max_y + 1, min_x : max_x + 1]
            sub_c[iy, ix] = (np.clip(rgb[:, ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)

        # Subtle glass overlay
        if blend_polys:
            overlay = canvas.copy()
            blend_polys.sort(key=lambda item: item[0], reverse=True)
            for _, poly, col, _ in blend_polys:
                cv2.fillConvexPoly(overlay, poly, col, lineType=cv2.LINE_AA)
            canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0)

        return canvas

    front_img = _render_one((0.055, -0.145, 0.305))
    back_img = _render_one((0.055, -0.155, -0.310))

    header_h, footer_h, gap = 52, 34, 4
    total_w = pw * 2 + gap
    total_h = header_h + ph + footer_h
    out_canvas = np.full((total_h, total_w, 3), (24, 22, 20), dtype=np.uint8)
    out_canvas[header_h : header_h + ph, 0:pw] = front_img
    out_canvas[header_h : header_h + ph, pw + gap : total_w] = back_img

    cv2.putText(
        out_canvas,
        f"GLB Preview: {Path(glb_path).name}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 240, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out_canvas,
        f"{model.raw_vertex_count:,} raw verts | {model.face_count:,} tris | {len(model.parts)} parts",
        (total_w - 430, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (185, 200, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out_canvas,
        "Front 3/4 (+z screen.001, 158.4x72.9 mm)",
        (16, header_h + ph + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out_canvas,
        "Back 3/4 (-z camera plateau & lenses)",
        (pw + gap + 16, header_h + ph + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), out_canvas):
        raise RuntimeError(f"Failed to write GLB preview PNG to {out}")
    return out

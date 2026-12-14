"""Headless EGL/GLES3 Side-by-Side stereo 3D phone renderer (ctypes wrapper for ``libfip3d.so``).

Uses triple-buffered linear ABGR8888 GBM DMA-BUFs rendered directly on the Steam Frame GPU
(zero-copy via ``EGL_LINUX_DMA_BUF_EXT`` + ``glEGLImageTargetRenderbufferStorageOES``) and
displayed on a SteamVR overlay with ``VROverlayFlags_SideBySide_Parallel``.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .glb_loader import GlbPhoneModel, load_glb

FIP3D_NUM_SLOTS = 3
DEFAULT_QUAD_SIZE_M = 0.24   # m: billboard portal around the 0.163 m phone
DEFAULT_IPD_M = 0.064        # m: fallback IPD if OpenVR eye-to-head matrices are not provided
DRM_FORMAT_MOD_LINEAR = 0


def default_lib_path() -> Path:
    """Default location of ``frame/gl3d/libfip3d.so`` relative to the repository root."""
    return Path(__file__).resolve().parents[2] / "frame" / "gl3d" / "libfip3d.so"


def sbs_overlay_quad(
    phone_world: np.ndarray,
    left_eye_world: np.ndarray,
    right_eye_world: np.ndarray,
    world_up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute a billboard overlay quad centred at the phone facing the midpoint of both eyes.

    Returns ``(quad_world_4x4, right, up, normal)`` where ``quad_world_4x4`` is the OpenVR
    overlay transform (columns ``[right, up, normal, centre]``).
    """
    centre = np.asarray(phone_world[:3, 3], dtype=np.float64)
    eye_mid = 0.5 * (np.asarray(left_eye_world, dtype=np.float64) + np.asarray(right_eye_world, dtype=np.float64))
    vn = eye_mid - centre
    dist = float(np.linalg.norm(vn))
    if dist < 1e-5:
        vn = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        vn = vn / dist

    up_ref = np.asarray(world_up, dtype=np.float64)
    if abs(float(vn @ up_ref)) > 0.98:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    vr = np.cross(up_ref, vn)
    vr /= np.linalg.norm(vr)
    vu = np.cross(vn, vr)
    vu /= np.linalg.norm(vu)

    quad_world = np.eye(4, dtype=np.float64)
    quad_world[:3, 0] = vr
    quad_world[:3, 1] = vu
    quad_world[:3, 2] = vn
    quad_world[:3, 3] = centre
    return quad_world, vr, vu, vn


def off_axis_view_proj(
    eye_world: np.ndarray,
    quad_centre: np.ndarray,
    vr: np.ndarray,
    vu: np.ndarray,
    vn: np.ndarray,
    quad_w_m: float,
    quad_h_m: float,
    near_m: float = 0.02,
    far_m: float = 5.0,
    flip_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized off-axis perspective view & projection matrices (Kooima 2009) for one eye.

    Every 3D point rendered through this camera projects onto the exact pixel of the overlay
    quad where the ray from ``eye_world`` intersects the quad, yielding geometrically exact
    binocular parallax in ``VROverlayFlags_SideBySide_Parallel``.

    ``flip_y=True`` flips NDC Y so OpenGL memory row 0 corresponds to the top of the overlay
    (matching SteamVR DMA-BUF top-down layout and standard PNG row order).

    Returns ``(view_row_major_4x4, proj_row_major_4x4)`` as float32.
    """
    E = np.asarray(eye_world, dtype=np.float64)
    C = np.asarray(quad_centre, dtype=np.float64)
    hw = 0.5 * float(quad_w_m)
    hh = 0.5 * float(quad_h_m)

    pa = C - hw * vr - hh * vu  # bottom-left
    pb = C + hw * vr - hh * vu  # bottom-right
    pc = C - hw * vr + hh * vu  # top-left

    va = pa - E
    vb = pb - E
    vc = pc - E

    d = max(-float(va @ vn), 0.05)
    n = float(near_m)
    f = float(far_m)

    left = float(vr @ va) * n / d
    right = float(vr @ vb) * n / d
    bottom = float(vu @ va) * n / d
    top = float(vu @ vc) * n / d

    V = np.eye(4, dtype=np.float64)
    V[0, :3] = vr
    V[1, :3] = vu
    V[2, :3] = vn
    V[0, 3] = -float(vr @ E)
    V[1, 3] = -float(vu @ E)
    V[2, 3] = -float(vn @ E)

    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * n / (right - left)
    P[0, 2] = (right + left) / (right - left)
    P[1, 1] = 2.0 * n / (top - bottom)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[2, 2] = -(f + n) / (f - n)
    P[2, 3] = -2.0 * f * n / (f - n)
    P[3, 2] = -1.0

    if flip_y:
        P[1, :] = -P[1, :]

    return V.astype(np.float32), P.astype(np.float32)


def screen_rotation_code(
    phone_world: np.ndarray,
    landscape: bool,
    world_up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> int:
    """Return shader ``u_rot`` code (0=portrait, 1=landscape +y up, 2=landscape -y up)."""
    if not landscape:
        return 0
    y_axis = np.asarray(phone_world[:3, 1], dtype=np.float64)
    return 1 if float(y_axis @ np.asarray(world_up, dtype=np.float64)) >= 0.0 else 2


def eye_positions_from_head(
    head_world: np.ndarray,
    eye_to_head_left: np.ndarray | None = None,
    eye_to_head_right: np.ndarray | None = None,
    ipd_m: float = DEFAULT_IPD_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space left and right eye positions from the HMD pose."""
    H = np.asarray(head_world, dtype=np.float64)
    if eye_to_head_left is not None and eye_to_head_right is not None:
        el = H[:3, :3] @ np.asarray(eye_to_head_left[:3, 3], dtype=np.float64) + H[:3, 3]
        er = H[:3, :3] @ np.asarray(eye_to_head_right[:3, 3], dtype=np.float64) + H[:3, 3]
        return el, er
    right = H[:3, 0]
    c = H[:3, 3]
    half = 0.5 * float(ipd_m)
    return c - half * right, c + half * right


def _to_col_major_f32(mat4: np.ndarray) -> np.ndarray:
    """Convert row-major (4, 4) matrix to contiguous float32 column-major (16,) array."""
    return np.ascontiguousarray(np.asarray(mat4, dtype=np.float32).T.ravel())


class _Fip3dLib:
    """Typed ctypes binding to ``libfip3d.so``."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        path = Path(lib_path) if lib_path is not None else default_lib_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"libfip3d.so not found at {path}; compile it on Frame with frame/gl3d/build.sh"
            )
        lib = ctypes.CDLL(str(path))
        self._lib = lib

        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_int_p = ctypes.POINTER(ctypes.c_int)

        lib.fip3d_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        lib.fip3d_create.restype = ctypes.c_void_p

        lib.fip3d_destroy.argtypes = [ctypes.c_void_p]
        lib.fip3d_destroy.restype = None

        lib.fip3d_get_slot_dmabuf.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            c_int_p, c_u32_p, c_u32_p, c_u32_p, c_u32_p, c_u32_p,
        ]
        lib.fip3d_get_slot_dmabuf.restype = ctypes.c_int

        lib.fip3d_add_part.argtypes = [
            ctypes.c_void_p,
            c_f32_p, c_f32_p, c_f32_p, ctypes.c_int,
            c_u32_p, ctypes.c_int,
            c_f32_p, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int,
            c_u8_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.fip3d_add_part.restype = ctypes.c_int

        lib.fip3d_update_screen_texture.argtypes = [
            ctypes.c_void_p, c_u8_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.fip3d_update_screen_texture.restype = ctypes.c_int

        lib.fip3d_render_sbs.argtypes = [
            ctypes.c_void_p,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p, ctypes.c_int,
        ]
        lib.fip3d_render_sbs.restype = ctypes.c_int

        lib.fip3d_readback_slot.argtypes = [ctypes.c_void_p, ctypes.c_int, c_u8_p]
        lib.fip3d_readback_slot.restype = ctypes.c_int

        lib.fip3d_last_error.argtypes = []
        lib.fip3d_last_error.restype = ctypes.c_char_p

    def last_error(self) -> str:
        msg = self._lib.fip3d_last_error()
        return msg.decode("utf-8", errors="replace") if msg else ""


class GlSbsRenderer:
    """Headless GPU Side-by-Side stereo renderer for a ``GlbPhoneModel`` over GBM DMA-BUF."""

    def __init__(
        self,
        model: str | Path | GlbPhoneModel,
        eye_w: int = 768,
        eye_h: int = 768,
        quad_size_m: float = DEFAULT_QUAD_SIZE_M,
        render_node: str = "/dev/dri/renderD128",
        lib_path: str | Path | None = None,
    ) -> None:
        self.eye_w = int(eye_w)
        self.eye_h = int(eye_h)
        self.total_w = self.eye_w * 2
        self.total_h = self.eye_h
        self.quad_size_m = float(quad_size_m)
        self.model = model if isinstance(model, GlbPhoneModel) else load_glb(model)
        self._binding = _Fip3dLib(lib_path)
        self._lib = self._binding._lib

        self._ctx = self._lib.fip3d_create(self.eye_w, self.eye_h, render_node.encode("utf-8"))
        if not self._ctx:
            raise RuntimeError(f"fip3d_create failed: {self._binding.last_error()}")

        try:
            self._upload_model(self.model)
        except Exception:
            self.close()
            raise

    def _upload_model(self, model: GlbPhoneModel) -> None:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)

        for p in model.parts:
            verts = np.ascontiguousarray(p.vertices, dtype=np.float32)
            norms = np.ascontiguousarray(p.normals, dtype=np.float32)
            uvs = np.ascontiguousarray(p.uvs, dtype=np.float32)
            idx = np.ascontiguousarray(p.faces.ravel(), dtype=np.uint32)
            col = np.ascontiguousarray(p.material.base_color_srgb, dtype=np.float32)

            tex_ptr = ctypes.cast(0, c_u8_p)
            tw = th = 0
            tex_arr = None
            if p.material.texture_rgba is not None and not p.is_screen:
                tex_arr = np.ascontiguousarray(p.material.texture_rgba, dtype=np.uint8)
                th, tw = tex_arr.shape[:2]
                tex_ptr = tex_arr.ctypes.data_as(c_u8_p)

            rc = self._lib.fip3d_add_part(
                self._ctx,
                verts.ctypes.data_as(c_f32_p),
                norms.ctypes.data_as(c_f32_p),
                uvs.ctypes.data_as(c_f32_p),
                int(len(verts)),
                idx.ctypes.data_as(c_u32_p),
                int(len(idx)),
                col.ctypes.data_as(c_f32_p),
                float(p.material.metallic),
                float(p.material.roughness),
                1 if p.is_screen else 0,
                1 if p.material.alpha_mode == "BLEND" else 0,
                tex_ptr,
                int(tw),
                int(th),
            )
            if rc < 0:
                raise RuntimeError(f"fip3d_add_part({p.name}) failed: {self._binding.last_error()}")

    def update_screen(self, rgba: np.ndarray) -> None:
        """Upload a live AirPlay RGBA8 frame (H, W, 4) to the ``screen.001`` texture."""
        arr = np.ascontiguousarray(rgba, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"Expected RGBA uint8 (H, W, 4), got {arr.shape}")
        h, w = arr.shape[:2]
        rc = self._lib.fip3d_update_screen_texture(
            self._ctx,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(w),
            int(h),
        )
        if rc != 0:
            raise RuntimeError(f"fip3d_update_screen_texture failed: {self._binding.last_error()}")

    def get_slot_dmabuf(self, slot: int) -> dict[str, int]:
        """Return a duplicated DMA-BUF fd and plane metadata for ``slot`` (caller must close fd)."""
        fd = ctypes.c_int(-1)
        stride = ctypes.c_uint32(0)
        offset = ctypes.c_uint32(0)
        w = ctypes.c_uint32(0)
        h = ctypes.c_uint32(0)
        fmt = ctypes.c_uint32(0)
        rc = self._lib.fip3d_get_slot_dmabuf(
            self._ctx,
            int(slot),
            ctypes.byref(fd),
            ctypes.byref(stride),
            ctypes.byref(offset),
            ctypes.byref(w),
            ctypes.byref(h),
            ctypes.byref(fmt),
        )
        if rc != 0:
            raise RuntimeError(f"fip3d_get_slot_dmabuf({slot}) failed: {self._binding.last_error()}")
        return {
            "fd": int(fd.value),
            "stride": int(stride.value),
            "offset": int(offset.value),
            "width": int(w.value),
            "height": int(h.value),
            "format": int(fmt.value),
        }

    def render_sbs(
        self,
        phone_world: np.ndarray,
        left_eye_world: np.ndarray,
        right_eye_world: np.ndarray,
        landscape: bool = False,
        world_up: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> tuple[int, np.ndarray]:
        """Render one Side-by-Side stereo frame into the next DMA-BUF slot.

        Returns ``(slot_index, quad_world_4x4)``.
        """
        quad_world, vr, vu, vn = sbs_overlay_quad(
            phone_world, left_eye_world, right_eye_world, world_up=world_up
        )
        quad_c = quad_world[:3, 3]
        quad_h = self.quad_size_m * (self.eye_h / float(self.eye_w))

        l_view, l_proj = off_axis_view_proj(
            left_eye_world, quad_c, vr, vu, vn, self.quad_size_m, quad_h
        )
        r_view, r_proj = off_axis_view_proj(
            right_eye_world, quad_c, vr, vu, vn, self.quad_size_m, quad_h
        )

        m_col = _to_col_major_f32(phone_world)
        lv_col = _to_col_major_f32(l_view)
        lp_col = _to_col_major_f32(l_proj)
        rv_col = _to_col_major_f32(r_view)
        rp_col = _to_col_major_f32(r_proj)
        le_f32 = np.ascontiguousarray(left_eye_world, dtype=np.float32)
        re_f32 = np.ascontiguousarray(right_eye_world, dtype=np.float32)
        rot = screen_rotation_code(phone_world, landscape, world_up=world_up)

        c_f32_p = ctypes.POINTER(ctypes.c_float)
        slot = self._lib.fip3d_render_sbs(
            self._ctx,
            m_col.ctypes.data_as(c_f32_p),
            lv_col.ctypes.data_as(c_f32_p),
            lp_col.ctypes.data_as(c_f32_p),
            rv_col.ctypes.data_as(c_f32_p),
            rp_col.ctypes.data_as(c_f32_p),
            le_f32.ctypes.data_as(c_f32_p),
            re_f32.ctypes.data_as(c_f32_p),
            int(rot),
        )
        if slot < 0:
            raise RuntimeError(f"fip3d_render_sbs failed: {self._binding.last_error()}")
        return int(slot), quad_world

    def readback_slot(self, slot: int) -> np.ndarray:
        """Read back rendered SBS RGBA8 image ``(eye_h, 2*eye_w, 4)`` via ``gbm_bo_map``."""
        out = np.empty((self.total_h, self.total_w, 4), dtype=np.uint8)
        rc = self._lib.fip3d_readback_slot(
            self._ctx, int(slot), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        if rc != 0:
            raise RuntimeError(f"fip3d_readback_slot({slot}) failed: {self._binding.last_error()}")
        return out

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.fip3d_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()


class SteamVRSbsOverlay:
    """Zero-copy SteamVR Side-by-Side 3D phone overlay backed by ``GlSbsRenderer``."""

    def __init__(
        self,
        overlay,
        handle,
        glb_path: str | Path,
        eye_w: int = 768,
        eye_h: int = 768,
        quad_size_m: float = DEFAULT_QUAD_SIZE_M,
        lib_path: str | Path | None = None,
    ) -> None:
        import openvr
        from ..sharedtex import ipc

        self.openvr = openvr
        self.ov = overlay
        self.handle = handle
        self.renderer = GlSbsRenderer(
            glb_path, eye_w=eye_w, eye_h=eye_h, quad_size_m=quad_size_m, lib_path=lib_path
        )

        # Enable parallel Side-by-Side stereo on the SteamVR overlay
        self.ov.setOverlayFlag(self.handle, openvr.VROverlayFlags_SideBySide_Parallel, True)

        # Import each of the 3 DMA-BUF slots into SteamVR once (zero-copy)
        self._handles: list = []
        ipc_tbl = ipc()
        for slot in range(FIP3D_NUM_SLOTS):
            info = self.renderer.get_slot_dmabuf(slot)
            fd = info["fd"]
            try:
                a = openvr.DmabufAttributes_t()
                a.unWidth = info["width"]
                a.unHeight = info["height"]
                a.unDepth = a.unMipLevels = a.unArrayLayers = a.unSampleCount = 1
                a.unFormat = info["format"]
                a.ulModifier = DRM_FORMAT_MOD_LINEAR
                a.unPlaneCount = 1
                a.plane[0].unOffset = info["offset"]
                a.plane[0].unStride = info["stride"]
                a.plane[0].nFd = fd
                sh = openvr.SharedTextureHandle_t()
                ok = ipc_tbl.importDmabuf(
                    openvr.VRApplication_Overlay, ctypes.byref(a), ctypes.byref(sh)
                )
            finally:
                os.close(fd)
            if not ok or not sh.value:
                self.close()
                raise RuntimeError(f"SteamVR importDmabuf failed for slot {slot}")
            self._handles.append(sh)

    def update_screen(self, rgba: np.ndarray) -> None:
        self.renderer.update_screen(rgba)

    def submit(
        self,
        phone_world: np.ndarray,
        head_world: np.ndarray,
        eye_to_head_left: np.ndarray | None = None,
        eye_to_head_right: np.ndarray | None = None,
        landscape: bool = False,
    ) -> np.ndarray:
        """Render SBS stereo frame for ``phone_world`` and submit to SteamVR overlay."""
        openvr = self.openvr
        le, re = eye_positions_from_head(head_world, eye_to_head_left, eye_to_head_right)
        slot, quad_world = self.renderer.render_sbs(phone_world, le, re, landscape=landscape)

        tex = openvr.Texture_t()
        tex.handle = ctypes.addressof(self._handles[slot])
        tex.eType = openvr.TextureType_SharedTextureHandle
        tex.eColorSpace = openvr.ColorSpace_Gamma
        self.ov.setOverlayTexture(self.handle, tex)
        self.ov.setOverlayWidthInMeters(self.handle, self.renderer.quad_size_m)

        m = openvr.HmdMatrix34_t()
        for r in range(3):
            for c in range(4):
                m.m[r][c] = float(quad_world[r, c])
        self.ov.setOverlayTransformAbsolute(self.handle, openvr.TrackingUniverseStanding, m)
        return quad_world

    def close(self) -> None:
        self.renderer.close()

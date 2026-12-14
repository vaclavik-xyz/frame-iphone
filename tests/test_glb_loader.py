"""Unit tests for ``fip.phone3d.glb_loader`` (glTF 2.0 binary loader for iPhone 17 Pro Max)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from fip.display import SCREEN_M
from fip.phone3d import (
    BODY_LENGTH_M,
    BODY_THICKNESS_M,
    BODY_WIDTH_M,
    DISPLAY_LENGTH_M,
    DISPLAY_WIDTH_M,
    load_glb,
    render_glb_preview,
)

GLB_PATH = Path(__file__).resolve().parent.parent / "assets" / "iphone_17_pro_max.glb"


@pytest.fixture(scope="module")
def glb_model():
    if not GLB_PATH.is_file():   # gitignored, deployed by hand (assets/README.md)
        pytest.skip(f"missing asset: {GLB_PATH}")
    return load_glb(GLB_PATH)


def test_glb_loads_all_parts_and_separates_screen(glb_model):
    # Raw GLB has 32,743 vertices across 12 meshes (1 screen + 11 body parts)
    assert glb_model.raw_vertex_count == 32743
    assert glb_model.screen.is_screen is True
    assert glb_model.screen.material_name == "screen.001"
    assert all(not p.is_screen for p in glb_model.body_parts)
    # 11 original GLB body meshes + 1 black bezel backing behind the shrunk active display
    assert len(glb_model.body_parts) == 12
    body_mats = {p.material_name for p in glb_model.body_parts}
    for expected in ("basecolor.001", "metalframe.002", "black.002", "glass.002", "lensinglass", "backpanel.001"):
        assert expected in body_mats


def test_glb_body_alignment_and_dimensions(glb_model):
    body = glb_model.part("basecolor.001")
    lo = body.vertices.min(axis=0)
    hi = body.vertices.max(axis=0)
    span = hi - lo

    # Exact physical iPhone 17 Pro Max body length & width
    assert np.isclose(span[0], BODY_LENGTH_M, atol=1e-4)
    assert np.isclose(span[1], BODY_WIDTH_M, atol=1e-4)

    # Back panel sits at z = -BODY_THICKNESS_M (-8.25 mm)
    back = glb_model.part("Material.005")
    back_z = float(np.median(back.vertices[:, 2]))
    assert np.isclose(back_z, -BODY_THICKNESS_M, atol=2e-4)

    # Centred in X and Y around (0, 0)
    assert np.isclose(0.5 * (lo[0] + hi[0]), 0.0, atol=5e-4)
    assert np.isclose(0.5 * (lo[1] + hi[1]), 0.0, atol=5e-4)

    # Rear camera plateau & lenses sit on the back (-z) and upper half (+x)
    lenses = glb_model.part("lensinglass")
    assert lenses.vertices[:, 2].min() < -BODY_THICKNESS_M - 0.002
    assert lenses.vertices[:, 0].mean() > 0.03

    # Rear flash (Material.007) has an embedded static baseColorTexture
    flash = glb_model.part("Material.007")
    assert flash.material.texture_rgba is not None
    assert flash.material.texture_rgba.ndim == 3
    assert flash.material.texture_rgba.shape[2] == 4


def test_glb_screen_orientation_dimensions_and_uvs(glb_model):
    scr = glb_model.screen
    assert scr.face_count > 10
    assert scr.vertex_count > 10

    # Active display matches fip.display.SCREEN_M (158.4 x 72.9 mm) at z = 0
    lo = scr.vertices.min(axis=0)
    hi = scr.vertices.max(axis=0)
    assert np.isclose(hi[0] - lo[0], DISPLAY_LENGTH_M, atol=1e-4)
    assert np.isclose(hi[1] - lo[1], DISPLAY_WIDTH_M, atol=1e-4)
    assert np.isclose(DISPLAY_LENGTH_M, SCREEN_M[0], atol=1e-6)
    assert np.isclose(DISPLAY_WIDTH_M, SCREEN_M[1], atol=1e-6)
    assert np.allclose(scr.vertices[:, 2], 0.0, atol=1e-5)
    assert np.isclose(0.5 * (lo[0] + hi[0]), 0.0, atol=1e-5)
    assert np.isclose(0.5 * (lo[1] + hi[1]), 0.0, atol=1e-5)

    # Every screen vertex normal AND triangle face normal points strictly towards +z
    assert np.allclose(scr.normals, [0.0, 0.0, 1.0], atol=1e-5)
    v0 = scr.vertices[scr.faces[:, 0]]
    v1 = scr.vertices[scr.faces[:, 1]]
    v2 = scr.vertices[scr.faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    assert np.all(fn[:, 2] > 0.0)

    # UVs span [0, 1]^2 with u=0 at +y (viewer's left), u=1 at -y (viewer's right),
    # v=1 at +x (top / Dynamic Island), v=0 at -x (bottom)
    assert scr.uvs.min() >= -1e-6
    assert scr.uvs.max() <= 1.0 + 1e-6
    assert np.isclose(scr.uvs[:, 0].min(), 0.0, atol=1e-3)
    assert np.isclose(scr.uvs[:, 0].max(), 1.0, atol=1e-3)
    assert np.isclose(scr.uvs[:, 1].min(), 0.0, atol=1e-3)
    assert np.isclose(scr.uvs[:, 1].max(), 1.0, atol=1e-3)

    top_idx = int(np.argmax(scr.vertices[:, 0]))
    bot_idx = int(np.argmin(scr.vertices[:, 0]))
    left_idx = int(np.argmax(scr.vertices[:, 1]))
    right_idx = int(np.argmin(scr.vertices[:, 1]))
    assert scr.uvs[top_idx, 1] > 0.99
    assert scr.uvs[bot_idx, 1] < 0.01
    assert scr.uvs[left_idx, 0] < 0.01
    assert scr.uvs[right_idx, 0] > 0.99


def test_glb_validity_and_preview_render(glb_model, tmp_path):
    for p in glb_model.parts:
        assert np.all(np.isfinite(p.vertices))
        assert np.all(np.isfinite(p.normals))
        assert np.all(np.isfinite(p.uvs))
        assert p.faces.min() >= 0
        assert p.faces.max() < p.vertex_count

    pm = glb_model.to_phone_mesh()
    assert pm.group("display").face_count == glb_model.screen.face_count

    out = render_glb_preview(GLB_PATH, tmp_path / "glb_preview.png", panel_size=(240, 310))
    assert out.is_file()
    img = cv2.imread(str(out))
    assert img is not None
    assert img.shape[0] > 310 and img.shape[1] > 480


def test_off_axis_stereo_projection_hits_quad_corners():
    from fip.phone3d.gl_sbs import off_axis_view_proj, sbs_overlay_quad, screen_rotation_code

    phone = np.eye(4, dtype=np.float64)
    phone[:3, 3] = [0.05, -0.02, -0.45]
    el = np.array([-0.032, 0.0, 0.0])
    er = np.array([+0.032, 0.0, 0.0])
    quad_w, vr, vu, vn = sbs_overlay_quad(phone, el, er)
    W, H = 0.24, 0.24
    C = quad_w[:3, 3]

    # Top-left and bottom-right corners of the overlay quad must map to exact NDC corners
    tl = C - 0.5 * W * vr + 0.5 * H * vu
    br = C + 0.5 * W * vr - 0.5 * H * vu
    for eye in (el, er):
        V, P = off_axis_view_proj(eye, C, vr, vu, vn, W, H, flip_y=True)
        for pt, exp_ndc in ((tl, (-1.0, -1.0)), (br, (1.0, 1.0))):
            clip = P @ (V @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float32))
            ndc = clip[:2] / clip[3]
            assert np.allclose(ndc, exp_ndc, atol=1e-4)

    # Screen rotation codes for portrait and landscape
    assert screen_rotation_code(phone, landscape=False) == 0
    assert screen_rotation_code(phone, landscape=True) == 1
    phone_cw = phone.copy()
    phone_cw[:3, 1] = -phone_cw[:3, 1]
    assert screen_rotation_code(phone_cw, landscape=True) == 2

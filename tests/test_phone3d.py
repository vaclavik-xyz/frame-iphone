"""Unit tests for fip.phone3d (procedural iPhone 17 Pro Max mesh, OBJ exporter, preview)."""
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
    DISPLAY_Z_M,
    build_iphone17_promax,
    export_obj,
    make_test_display_texture,
    render_preview,
    render_view,
)


@pytest.fixture(scope="module")
def phone_mesh():
    return build_iphone17_promax()


def test_body_dimensions_and_frame(phone_mesh):
    frame = phone_mesh.group("frame")
    lo = frame.vertices.min(axis=0)
    hi = frame.vertices.max(axis=0)
    span = hi - lo

    assert np.isclose(span[0], BODY_LENGTH_M, atol=1e-4)
    assert np.isclose(span[1], BODY_WIDTH_M, atol=1e-4)
    assert np.isclose(span[2], BODY_THICKNESS_M, atol=1e-4)

    # Front glass sits at z = 0, back glass sits at z = -BODY_THICKNESS_M
    assert np.isclose(hi[2], 0.0, atol=1e-5)
    assert np.isclose(lo[2], -BODY_THICKNESS_M, atol=1e-5)
    # Centred in X and Y
    assert np.isclose(0.5 * (lo[0] + hi[0]), 0.0, atol=1e-5)
    assert np.isclose(0.5 * (lo[1] + hi[1]), 0.0, atol=1e-5)


def test_display_group_dimensions_and_uvs(phone_mesh):
    disp = phone_mesh.group("display")
    assert disp.material == "display"

    # Matches fip.display.SCREEN_M
    assert np.isclose(DISPLAY_LENGTH_M, SCREEN_M[0], atol=1e-6)
    assert np.isclose(DISPLAY_WIDTH_M, SCREEN_M[1], atol=1e-6)

    lo = disp.vertices.min(axis=0)
    hi = disp.vertices.max(axis=0)
    assert np.isclose(hi[0] - lo[0], DISPLAY_LENGTH_M, atol=1e-4)
    assert np.isclose(hi[1] - lo[1], DISPLAY_WIDTH_M, atol=1e-4)
    assert np.allclose(disp.vertices[:, 2], DISPLAY_Z_M, atol=1e-6)
    assert np.allclose(disp.normals, [0.0, 0.0, 1.0], atol=1e-6)

    # UVs span [0, 1] x [0, 1] with u=0 at +y (left) and v=1 at +x (top)
    assert disp.uvs.min() >= -1e-6
    assert disp.uvs.max() <= 1.0 + 1e-6
    assert np.isclose(disp.uvs[:, 0].min(), 0.0, atol=1e-3)
    assert np.isclose(disp.uvs[:, 0].max(), 1.0, atol=1e-3)
    assert np.isclose(disp.uvs[:, 1].min(), 0.0, atol=1e-3)
    assert np.isclose(disp.uvs[:, 1].max(), 1.0, atol=1e-3)

    # Verify orientation: top (+x) -> v near 1, left (+y) -> u near 0
    top_idx = int(np.argmax(disp.vertices[:, 0]))
    left_idx = int(np.argmax(disp.vertices[:, 1]))
    right_idx = int(np.argmin(disp.vertices[:, 1]))
    assert disp.uvs[top_idx, 1] > 0.99
    assert disp.uvs[left_idx, 0] < 0.01
    assert disp.uvs[right_idx, 0] > 0.99


def test_buttons_and_camera_module_present(phone_mesh):
    names = {g.name for g in phone_mesh.groups}
    for required in (
        "frame",
        "front_glass",
        "back_glass",
        "display",
        "buttons",
        "camera_plateau",
        "camera_rings",
        "camera_lenses",
    ):
        assert required in names

    # Buttons protrude past both +y and -y edges of the body
    btns = phone_mesh.group("buttons")
    assert btns.vertices[:, 1].max() > BODY_WIDTH_M * 0.5 + 0.0005
    assert btns.vertices[:, 1].min() < -BODY_WIDTH_M * 0.5 - 0.0005

    # Camera rings protrude behind the back glass (-z) in the upper half (+x)
    rings = phone_mesh.group("camera_rings")
    assert rings.vertices[:, 2].min() < -BODY_THICKNESS_M - 0.003
    assert rings.vertices[:, 0].min() > 0.02


def test_mesh_validity_winding_and_openvr_budget(phone_mesh):
    assert 500 < phone_mesh.vertex_count < 65535
    assert phone_mesh.face_count > 500

    for grp in phone_mesh.groups:
        assert np.all(np.isfinite(grp.vertices))
        assert np.all(np.isfinite(grp.normals))
        assert np.all(np.isfinite(grp.uvs))

        # Unit normals
        norms_len = np.linalg.norm(grp.normals, axis=1)
        assert np.allclose(norms_len, 1.0, atol=1e-4), f"non-unit normals in {grp.name}"

        # Valid face indices
        assert grp.faces.min() >= 0
        assert grp.faces.max() < grp.vertex_count

        # Consistent outward CCW winding
        v0 = grp.vertices[grp.faces[:, 0]]
        v1 = grp.vertices[grp.faces[:, 1]]
        v2 = grp.vertices[grp.faces[:, 2]]
        f_cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.linalg.norm(f_cross, axis=1)
        assert np.all(area2 > 1e-12), f"degenerate triangle in {grp.name}"

        avg_n = grp.normals[grp.faces[:, 0]] + grp.normals[grp.faces[:, 1]] + grp.normals[grp.faces[:, 2]]
        dots = np.einsum("ij,ij->i", f_cross, avg_n)
        assert np.all(dots > 0.0), f"inverted winding in {grp.name}"


def test_export_obj_and_mtl(tmp_path: Path, phone_mesh):
    obj_path, mtl_path = export_obj(tmp_path, mesh=phone_mesh, display_texture="screen.png")
    assert obj_path.is_file()
    assert mtl_path.is_file()

    mtl_text = mtl_path.read_text(encoding="utf-8")
    assert "newmtl display" in mtl_text
    assert "newmtl frame" in mtl_text
    assert "map_Kd screen.png" in mtl_text

    obj_lines = obj_path.read_text(encoding="utf-8").splitlines()
    assert f"mtllib {mtl_path.name}" in obj_lines
    v_count = sum(1 for ln in obj_lines if ln.startswith("v "))
    vt_count = sum(1 for ln in obj_lines if ln.startswith("vt "))
    vn_count = sum(1 for ln in obj_lines if ln.startswith("vn "))
    f_count = sum(1 for ln in obj_lines if ln.startswith("f "))

    assert v_count == phone_mesh.vertex_count
    assert vt_count == phone_mesh.vertex_count
    assert vn_count == phone_mesh.vertex_count
    assert f_count == phone_mesh.face_count
    assert "usemtl display" in obj_lines


def test_preview_renderer_outputs_valid_png(tmp_path: Path, phone_mesh):
    tex = make_test_display_texture(width=120, height=260)
    assert tex.shape == (260, 120, 3)
    assert tex.dtype == np.uint8

    # Single view sanity
    img = render_view(phone_mesh, eye=(0.04, -0.14, 0.30), width=160, height=200, display_texture=tex)
    assert img.shape == (200, 160, 3)
    assert img.dtype == np.uint8
    assert int(img.max()) - int(img.min()) > 40

    # Composite preview PNG
    out_png = render_preview(tmp_path / "preview.png", mesh=phone_mesh, display_texture=tex, panel_size=(180, 220))
    assert out_png.is_file()
    loaded = cv2.imread(str(out_png))
    assert loaded is not None
    assert loaded.shape[1] == 180 * 2 + 4
    assert loaded.shape[0] > 220

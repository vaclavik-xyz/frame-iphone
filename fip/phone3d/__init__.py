"""Procedural 3D model of iPhone 17 Pro Max in the ``fip.pose`` coordinate frame.

Coordinate system (``fip.pose``):
  - ``+x``: up along the long side towards the Dynamic Island
  - ``+y``: short side (viewer's left when facing the screen; Action/Volume buttons)
  - ``+z``: out of the front display towards the viewer (front glass at ``z = 0``)
"""
from __future__ import annotations

from .gl_sbs import (
    DEFAULT_QUAD_SIZE_M,
    GlSbsRenderer,
    SteamVRSbsOverlay,
    eye_positions_from_head,
    off_axis_view_proj,
    sbs_overlay_quad,
    screen_rotation_code,
)
from .glb_loader import (
    GlbMaterial,
    GlbPart,
    GlbPhoneModel,
    load_glb,
    render_glb_preview,
)
from .mesh import (
    BODY_CORNER_R_M,
    BODY_LENGTH_M,
    BODY_THICKNESS_M,
    BODY_WIDTH_M,
    DISPLAY_CORNER_R_M,
    DISPLAY_LENGTH_M,
    DISPLAY_WIDTH_M,
    DISPLAY_Z_M,
    Material,
    MeshGroup,
    PhoneMesh,
    build_iphone17_promax,
    export_obj,
)
from .preview import make_test_display_texture, render_preview, render_view

__all__ = [
    "BODY_CORNER_R_M",
    "BODY_LENGTH_M",
    "BODY_THICKNESS_M",
    "BODY_WIDTH_M",
    "DISPLAY_CORNER_R_M",
    "DISPLAY_LENGTH_M",
    "DISPLAY_WIDTH_M",
    "DISPLAY_Z_M",
    "DEFAULT_QUAD_SIZE_M",
    "GlSbsRenderer",
    "GlbMaterial",
    "GlbPart",
    "GlbPhoneModel",
    "Material",
    "MeshGroup",
    "PhoneMesh",
    "SteamVRSbsOverlay",
    "build_iphone17_promax",
    "export_obj",
    "eye_positions_from_head",
    "load_glb",
    "make_test_display_texture",
    "off_axis_view_proj",
    "render_glb_preview",
    "render_preview",
    "render_view",
    "sbs_overlay_quad",
    "screen_rotation_code",
]

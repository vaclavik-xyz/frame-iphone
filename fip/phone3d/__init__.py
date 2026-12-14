"""Procedural 3D model of iPhone 17 Pro Max in the ``fip.pose`` coordinate frame.

Coordinate system (``fip.pose``):
  - ``+x``: up along the long side towards the Dynamic Island
  - ``+y``: short side (viewer's left when facing the screen; Action/Volume buttons)
  - ``+z``: out of the front display towards the viewer (front glass at ``z = 0``)
"""
from __future__ import annotations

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
    "Material",
    "MeshGroup",
    "PhoneMesh",
    "build_iphone17_promax",
    "export_obj",
    "make_test_display_texture",
    "render_preview",
    "render_view",
]

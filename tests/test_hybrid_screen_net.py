from __future__ import annotations

import types

import numpy as np

from fip.corner_net import HybridScreenNet


def test_corners_when_unlit_asks_cornernet_for_a_candidate_without_edges():
    """A segmentation candidate on a flat (unlit) patch has no findable edges, so
    corners_when_unlit asks CornerNet for its corners; when CornerNet finds nothing the
    candidate is kept as it was. Runs without torch, so it also runs on the Frame (the
    2026-12-16 Frame bench hit a NameError here after a merge dropped an import)."""
    hyb = HybridScreenNet.__new__(HybridScreenNet)
    hyb.corners_when_unlit = True
    asked = []
    hyb.corners = types.SimpleNamespace(
        predict_in_box=lambda img, x0, y0, x1, y1, **k: asked.append((x0, y0, x1, y1)) or (None, 0.0))
    img = np.full((400, 400), 20, np.uint8)
    cand = types.SimpleNamespace(corners=np.array([[130, 165], [230, 165], [230, 205], [130, 205]], float))
    out = hyb._sharpen([cand], img, None)
    assert out == [cand]
    assert asked == [(130.0, 165.0, 230.0, 205.0)]

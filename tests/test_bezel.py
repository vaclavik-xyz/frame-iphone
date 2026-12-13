from __future__ import annotations

import numpy as np
import pytest

from fip.bezel import BEZEL_M, PhoneBezel
from fip.display import SCREEN_M


def test_bezel_preserves_inner_display_size_portrait_and_landscape():
    bz = PhoneBezel()
    for h, w, expected_inner_w in ((717, 330, SCREEN_M[1]), (330, 717, SCREEN_M[0])):
        img = np.full((h, w, 4), 255, dtype=np.uint8)
        img[..., :3] = (30, 120, 210)
        out, width_m = bz.apply(img)
        assert out.shape[2] == 4
        assert out.shape[0] > h and out.shape[1] > w
        # Outer corners must be fully transparent (rounded body)
        assert out[0, 0, 3] == 0
        assert out[0, -1, 3] == 0
        assert out[-1, 0, 3] == 0
        assert out[-1, -1, 3] == 0
        # Center pixel matches input display color and is opaque
        cy, cx = out.shape[0] // 2, out.shape[1] // 2
        assert tuple(out[cy, cx]) == (30, 120, 210, 255)
        # Physical inner display width stays equal to expected_inner_w
        inner_w_m = width_m * (w / out.shape[1])
        assert inner_w_m == pytest.approx(expected_inner_w, rel=1e-6)
        assert width_m == pytest.approx(expected_inner_w + 2 * BEZEL_M, abs=0.0005)


def test_bezel_caches_template_across_frames():
    bz = PhoneBezel()
    img = np.full((400, 200, 4), 255, dtype=np.uint8)
    out1, w1 = bz.apply(img)
    out2, w2 = bz.apply(img)
    assert len(bz._cache) == 1
    assert w1 == w2
    assert np.array_equal(out1, out2)
    # Mutating returned image must not corrupt cached template
    out1[:] = 0
    out3, _ = bz.apply(img)
    assert out3[out3.shape[0] // 2, out3.shape[1] // 2, 3] == 255

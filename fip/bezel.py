"""iPhone 17 Pro Max bezel and rounded-corner compositor for the SteamVR overlay.

Wraps each AirPlay RGBA frame in a thin dark-glass bezel with a subtle metallic rim and
transparent rounded outer corners, keeping the inner display at its exact physical size
(SCREEN_M = 158.4 x 72.9 mm). Templates are cached per input (H, W) so per-frame
compositing is a fast slice copy plus corner blending.
"""
from __future__ import annotations

import numpy as np

from .display import SCREEN_M

# Physical dimensions of iPhone 17 Pro Max (m).
BEZEL_M = 0.0023          # 2.3 mm bezel around the display (body ~163.0 x 77.5 mm)
RIM_M = 0.0007            # 0.7 mm subtle titanium/aluminum outer rim
SCREEN_RADIUS_M = 0.0095  # inner display corner radius (~9.5 mm)
BODY_RADIUS_M = 0.0118    # outer body corner radius (~11.8 mm)


def _rounded_rect_sdf(h: int, w: int, radius_px: float) -> np.ndarray:
    """Signed distance (px) to a rounded rectangle of size (h, w); negative inside."""
    r = max(1.0, min(float(radius_px), 0.49 * min(h, w)))
    yy, xx = np.ogrid[:h, :w]
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    qy = np.abs(yy - cy) - (cy - r)
    qx = np.abs(xx - cx) - (cx - r)
    out_d = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    in_d = np.minimum(np.maximum(qx, qy), 0.0)
    return out_d + in_d - r


def _aa_mask(sdf: np.ndarray) -> np.ndarray:
    """Anti-aliased coverage in [0, 1] for sdf <= 0."""
    return np.clip(0.5 - sdf, 0.0, 1.0).astype(np.float32)


class PhoneBezel:
    """Composites AirPlay RGBA frames into a physical-scale iPhone frame with alpha corners."""

    def __init__(
        self,
        bezel_m: float = BEZEL_M,
        rim_m: float = RIM_M,
        screen_radius_m: float = SCREEN_RADIUS_M,
        body_radius_m: float = BODY_RADIUS_M,
    ):
        self.bezel_m = float(bezel_m)
        self.rim_m = float(rim_m)
        self.screen_radius_m = float(screen_radius_m)
        self.body_radius_m = float(body_radius_m)
        self._cache: dict[tuple[int, int], tuple[np.ndarray, int, int, np.ndarray, float]] = {}

    def _template(self, h: int, w: int) -> tuple[np.ndarray, int, int, np.ndarray, float]:
        cached = self._cache.get((h, w))
        if cached is not None:
            return cached

        landscape = w > h
        width_m = SCREEN_M[0] if landscape else SCREEN_M[1]
        px_per_m = w / width_m
        pad = max(2, int(round(self.bezel_m * px_per_m)))
        rim_px = max(1.0, self.rim_m * px_per_m)
        r_scr = self.screen_radius_m * px_per_m
        r_body = self.body_radius_m * px_per_m

        H, W = h + 2 * pad, w + 2 * pad
        body_sdf = _rounded_rect_sdf(H, W, r_body)
        body_cov = _aa_mask(body_sdf)
        # Subtle metallic outer rim fading into deep black glass bezel
        inner_bezel_cov = _aa_mask(body_sdf + rim_px)
        rim_cov = np.clip(body_cov - inner_bezel_cov, 0.0, 1.0)

        # Premultiplied-friendly RGBA: dark bezel (12, 12, 14) + titanium rim (96, 98, 104)
        base = np.zeros((H, W, 4), dtype=np.uint8)
        r_ch = inner_bezel_cov * 12.0 + rim_cov * 96.0
        g_ch = inner_bezel_cov * 12.0 + rim_cov * 98.0
        b_ch = inner_bezel_cov * 14.0 + rim_cov * 104.0
        # Un-premultiply over body_cov for straight RGBA
        safe = np.maximum(body_cov, 1e-4)
        base[..., 0] = np.clip(r_ch / safe, 0, 255).astype(np.uint8)
        base[..., 1] = np.clip(g_ch / safe, 0, 255).astype(np.uint8)
        base[..., 2] = np.clip(b_ch / safe, 0, 255).astype(np.uint8)
        base[..., 3] = np.clip(np.round(body_cov * 255.0), 0, 255).astype(np.uint8)

        scr_cov = _aa_mask(_rounded_rect_sdf(h, w, r_scr))
        # Precompute only the 4 small corner boxes where scr_cov < 1 (avoids full-frame boolean indexing)
        c_sz = min(h // 2, w // 2, int(np.ceil(r_scr)) + 2)
        corners = []
        for ys, xs in (
            (slice(0, c_sz), slice(0, c_sz)),
            (slice(0, c_sz), slice(w - c_sz, w)),
            (slice(h - c_sz, h), slice(0, c_sz)),
            (slice(h - c_sz, h), slice(w - c_sz, w)),
        ):
            a = scr_cov[ys, xs, None]
            base_patch = base[pad + ys.start:pad + ys.stop, pad + xs.start:pad + xs.stop]
            bg = base_patch[..., :3].astype(np.float32) * (1.0 - a)
            alpha = base_patch[..., 3].copy()
            corners.append((ys, xs, a, bg, alpha))
        # Exact physical width of the padded overlay so inner display stays SCREEN_M
        total_width_m = width_m * (W / float(w))

        entry = (base, pad, pad, corners, total_width_m)
        self._cache[(h, w)] = entry
        return entry

    def inner_origin(self, h: int, w: int) -> tuple[int, int]:
        """(row, column) where an h x w display picture starts inside its framed image."""
        _, py, px, _, _ = self._template(h, w)
        return py, px

    def width_m(self, img: np.ndarray) -> float:
        """Physical overlay width (m) for this input image so the inner display matches SCREEN_M."""
        h, w = img.shape[:2]
        return self._template(h, w)[4]

    def apply(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (framed_rgba, overlay_width_m) for an H x W x 4 RGBA display image."""
        h, w = img.shape[:2]
        base, py, px, corners, total_width_m = self._template(h, w)
        out = base.copy()
        roi = out[py:py + h, px:px + w]
        roi[:] = img
        roi[..., 3] = 255
        for ys, xs, a, bg, alpha in corners:
            blended = img[ys, xs, :3].astype(np.float32) * a + bg
            roi[ys, xs, :3] = np.clip(blended, 0, 255).astype(np.uint8)
            roi[ys, xs, 3] = alpha
        return out, total_width_m

"""Pure NumPy + OpenCV software 3D preview renderer for ``PhoneMesh``.

No extra dependencies required (only ``numpy`` and ``cv2``). Supports z-buffered
Blinn-Phong shading, perspective-correct UV texture mapping for the ``display`` group,
and multi-angle composite preview PNG export.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .mesh import BODY_THICKNESS_M, Material, PhoneMesh, build_iphone17_promax


def make_test_display_texture(width: int = 440, height: int = 956) -> np.ndarray:
    """Create a synthetic iOS-style BGR test screen texture (uint8, HxWx3).

    Includes a gradient wallpaper, Dynamic Island pill at the top, clock, status indicators,
    and subtle grid/corner ticks so UV alignment and orientation are immediately verifiable.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / max(width - 1, 1)
    v = yy / max(height - 1, 1)

    # Smooth twilight gradient wallpaper (BGR)
    r = np.clip(0.10 + 0.55 * (1.0 - v) ** 1.3 + 0.25 * np.sin(u * np.pi), 0.0, 1.0)
    g = np.clip(0.14 + 0.35 * np.sin(v * np.pi) + 0.15 * u, 0.0, 1.0)
    b = np.clip(0.28 + 0.62 * v + 0.18 * (1.0 - u), 0.0, 1.0)

    # Soft glowing orb in center
    d2 = ((u - 0.52) * 1.4) ** 2 + ((v - 0.56) * 2.2) ** 2
    glow = np.exp(-d2 * 4.5)
    r = np.clip(r + 0.38 * glow, 0.0, 1.0)
    g = np.clip(g + 0.22 * glow, 0.0, 1.0)
    b = np.clip(b + 0.10 * glow, 0.0, 1.0)

    img = np.stack([b, g, r], axis=-1)
    img = (img * 255.0).astype(np.uint8)

    # Subtle alignment grid
    for frac in (0.25, 0.5, 0.75):
        gx = int(round(frac * width))
        gy = int(round(frac * height))
        cv2.line(img, (gx, 0), (gx, height - 1), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(img, (0, gy), (width - 1, gy), (255, 255, 255), 1, cv2.LINE_AA)
    # Blend grid lightly
    base = np.stack([b, g, r], axis=-1)
    img = cv2.addWeighted(img, 0.14, (base * 255.0).astype(np.uint8), 0.86, 0.0)

    # Dynamic Island pill at top centre
    di_w = int(width * 0.29)
    di_h = int(height * 0.036)
    di_y = int(height * 0.034)
    di_x0 = (width - di_w) // 2
    di_x1 = di_x0 + di_w
    rad = di_h // 2
    cv2.rectangle(img, (di_x0 + rad, di_y), (di_x1 - rad, di_y + di_h), (12, 12, 14), -1)
    cv2.circle(img, (di_x0 + rad, di_y + rad), rad, (12, 12, 14), -1, cv2.LINE_AA)
    cv2.circle(img, (di_x1 - rad, di_y + rad), rad, (12, 12, 14), -1, cv2.LINE_AA)
    # Tiny front camera lens glint inside Dynamic Island
    cv2.circle(img, (di_x1 - rad - 4, di_y + rad), max(rad // 3, 2), (48, 38, 30), -1, cv2.LINE_AA)

    # Status bar text
    cv2.putText(img, "9:41", (int(width * 0.08), di_y + di_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(img, "5G", (int(width * 0.77), di_y + di_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 250), 2, cv2.LINE_AA)

    # Lock screen date & large time
    cv2.putText(img, "Sunday, Dec 14", (int(width * 0.24), int(height * 0.145)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 242, 248), 2, cv2.LINE_AA)
    cv2.putText(img, "09:41", (int(width * 0.16), int(height * 0.245)),
                cv2.FONT_HERSHEY_DUPLEX, 3.0, (255, 255, 255), 6, cv2.LINE_AA)

    # AirPlay / Frame badge card
    card_x0, card_y0 = int(width * 0.10), int(height * 0.62)
    card_x1, card_y1 = int(width * 0.90), int(height * 0.78)
    overlay = img.copy()
    cv2.rectangle(overlay, (card_x0, card_y0), (card_x1, card_y1), (32, 28, 36), -1)
    img = cv2.addWeighted(overlay, 0.62, img, 0.38, 0.0)
    cv2.rectangle(img, (card_x0, card_y0), (card_x1, card_y1), (200, 210, 230), 1, cv2.LINE_AA)
    cv2.putText(img, "Steam Frame AirPlay", (card_x0 + 22, card_y0 + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (250, 250, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "iPhone 17 Pro Max  158.4 x 72.9 mm", (card_x0 + 22, card_y0 + 96),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (195, 215, 240), 1, cv2.LINE_AA)
    cv2.putText(img, "UV [0..1] x [0..1]  +x UP  -y RIGHT", (card_x0 + 22, card_y0 + 128),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 230, 185), 1, cv2.LINE_AA)

    # Home indicator bar at bottom
    hi_w = int(width * 0.36)
    hi_y = int(height * 0.968)
    cv2.line(img, ((width - hi_w) // 2, hi_y), ((width + hi_w) // 2, hi_y),
             (245, 245, 250), 6, cv2.LINE_AA)

    return img


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return camera basis (right, cam_up, forward) where forward points from eye to target."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    return right, cam_up, fwd


def _make_background(width: int, height: int) -> np.ndarray:
    """Clean dark studio gradient background (RGB float32 in [0, 1])."""
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    vignette = np.clip(1.0 - 0.32 * (xx ** 2 + (yy - 0.45) ** 2), 0.55, 1.0)
    r = (0.09 + 0.05 * (1.0 - yy)) * vignette
    g = (0.10 + 0.05 * (1.0 - yy)) * vignette
    b = (0.13 + 0.07 * (1.0 - yy)) * vignette
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def render_view(
    mesh: PhoneMesh,
    eye: tuple[float, float, float],
    target: tuple[float, float, float] = (0.0, 0.0, -BODY_THICKNESS_M * 0.5),
    up: tuple[float, float, float] = (1.0, 0.0, 0.0),
    width: int = 640,
    height: int = 800,
    fov_y_deg: float = 34.0,
    display_texture: np.ndarray | None = None,
    ssaa: int = 1,
) -> np.ndarray:
    """Render a single perspective view of ``mesh`` into a BGR uint8 image (H, W, 3)."""
    rw = width * ssaa
    rh = height * ssaa

    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)
    right, cam_up, fwd = _look_at(eye_v, tgt_v, up_v)

    fy = 0.5 * rh / np.tan(np.radians(fov_y_deg) * 0.5)
    fx = fy
    cx = rw * 0.5
    cy = rh * 0.5

    # Studio 3-point lighting relative to the camera so both front and back views look well-lit
    key_dir = (0.55 * right + 0.60 * cam_up - 0.58 * fwd)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = (-0.70 * right + 0.25 * cam_up - 0.67 * fwd)
    fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = (0.10 * right + 0.75 * cam_up + 0.65 * fwd)
    rim_dir /= np.linalg.norm(rim_dir)

    color_buf = _make_background(rw, rh)
    z_buf = np.full((rh, rw), np.inf, dtype=np.float32)

    tex_rgb = None
    tex_h = tex_w = 0
    if display_texture is not None:
        tex_rgb = cv2.cvtColor(display_texture, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tex_h, tex_w = tex_rgb.shape[:2]

    R_cam = np.stack([right, cam_up, fwd], axis=0)  # (3, 3)

    for grp in mesh.groups:
        mat: Material = mesh.materials[grp.material]
        verts = grp.vertices.astype(np.float64)
        norms = grp.normals.astype(np.float64)
        uvs = grp.uvs.astype(np.float64)
        faces = grp.faces

        # Transform vertices to camera space
        rel = verts - eye_v[None, :]
        p_cam = rel @ R_cam.T  # (N, 3)
        zc = p_cam[:, 2]
        inv_z = 1.0 / np.maximum(zc, 1e-5)
        sx = cx + fx * (p_cam[:, 0] * inv_z)
        sy = cy - fy * (p_cam[:, 1] * inv_z)

        # Per-triangle culling
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        f_norm = np.cross(v1 - v0, v2 - v0)
        view_vec = eye_v[None, :] - v0
        visible = (
            (np.einsum("ij,ij->i", f_norm, view_vec) > 0.0)
            & (zc[faces[:, 0]] > 0.02)
            & (zc[faces[:, 1]] > 0.02)
            & (zc[faces[:, 2]] > 0.02)
        )
        vis_idx = np.nonzero(visible)[0]
        if vis_idx.size == 0:
            continue

        kd = np.asarray(mat.kd, dtype=np.float32)
        ka = np.asarray(mat.ka, dtype=np.float32)
        ks = np.asarray(mat.ks, dtype=np.float32)
        ke = np.asarray(mat.ke, dtype=np.float32)
        ns = float(mat.ns)
        is_display = (grp.material == "display" and tex_rgb is not None)

        for fi in vis_idx:
            i0, i1, i2 = faces[fi]
            x0, y0 = sx[i0], sy[i0]
            x1, y1 = sx[i1], sy[i1]
            x2, y2 = sx[i2], sy[i2]

            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-4:
                continue
            inv_area = 1.0 / area

            min_x = max(int(np.floor(min(x0, x1, x2))), 0)
            max_x = min(int(np.ceil(max(x0, x1, x2))), rw - 1)
            min_y = max(int(np.floor(min(y0, y1, y2))), 0)
            max_y = min(int(np.ceil(max(y0, y1, y2))), rh - 1)
            if min_x > max_x or min_y > max_y:
                continue

            xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
            px, py = np.meshgrid(xs, ys)

            w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * inv_area
            w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * inv_area
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            if not np.any(inside):
                continue

            # Perspective-correct interpolation weights
            q0 = w0[inside] * inv_z[i0]
            q1 = w1[inside] * inv_z[i1]
            q2 = w2[inside] * inv_z[i2]
            q_sum = q0 + q1 + q2
            depth = (1.0 / q_sum).astype(np.float32)

            sub_z = z_buf[min_y:max_y + 1, min_x:max_x + 1]
            z_pass = depth < sub_z[inside]
            if not np.any(z_pass):
                continue

            # Refine indices to pixels that pass both inside and depth test
            iy, ix = np.nonzero(inside)
            iy = iy[z_pass]
            ix = ix[z_pass]
            depth = depth[z_pass]
            b0 = (q0[z_pass] / q_sum[z_pass])[:, None]
            b1 = (q1[z_pass] / q_sum[z_pass])[:, None]
            b2 = (q2[z_pass] / q_sum[z_pass])[:, None]

            sub_z[iy, ix] = depth

            # Interpolate world normal & position
            n = b0 * norms[i0] + b1 * norms[i1] + b2 * norms[i2]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)

            pos = b0 * verts[i0] + b1 * verts[i1] + b2 * verts[i2]
            v_dir = eye_v[None, :] - pos
            v_dir /= np.maximum(np.linalg.norm(v_dir, axis=1, keepdims=True), 1e-8)

            # Blinn-Phong lighting
            nd_key = np.maximum(n @ key_dir, 0.0)[:, None]
            nd_fill = np.maximum(n @ fill_dir, 0.0)[:, None]
            nd_rim = np.maximum(n @ rim_dir, 0.0)[:, None]

            h_key = key_dir[None, :] + v_dir
            h_key /= np.maximum(np.linalg.norm(h_key, axis=1, keepdims=True), 1e-8)
            spec_key = (np.maximum(np.einsum("ij,ij->i", n, h_key), 0.0) ** ns)[:, None]

            h_fill = fill_dir[None, :] + v_dir
            h_fill /= np.maximum(np.linalg.norm(h_fill, axis=1, keepdims=True), 1e-8)
            spec_fill = (np.maximum(np.einsum("ij,ij->i", n, h_fill), 0.0) ** (ns * 0.6))[:, None]

            if is_display:
                uv_p = b0 * uvs[i0] + b1 * uvs[i1] + b2 * uvs[i2]
                tu = np.clip(np.round(uv_p[:, 0] * (tex_w - 1)).astype(np.int32), 0, tex_w - 1)
                tv = np.clip(np.round((1.0 - uv_p[:, 1]) * (tex_h - 1)).astype(np.int32), 0, tex_h - 1)
                albedo = tex_rgb[tv, tu]
                # OLED display is self-lit with a subtle glossy glass specular
                col = albedo * (0.86 + 0.14 * nd_key) + ks * (0.28 * spec_key)
            else:
                diffuse = kd * (0.90 * nd_key + 0.40 * nd_fill + 0.22 * nd_rim)
                specular = ks * (0.75 * spec_key + 0.25 * spec_fill)
                col = ka + ke + diffuse + specular

            sub_c = color_buf[min_y:max_y + 1, min_x:max_x + 1]
            sub_c[iy, ix] = np.clip(col, 0.0, 1.0).astype(np.float32)

    # Gamma correction (subtle sRGB lift) and convert RGB -> BGR uint8
    img_rgb = np.clip(color_buf, 0.0, 1.0)
    img_bgr = (img_rgb[:, :, ::-1] * 255.0).astype(np.uint8)
    if ssaa > 1:
        img_bgr = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
    return img_bgr


def render_preview(
    out_path: str | Path,
    mesh: PhoneMesh | None = None,
    display_texture: np.ndarray | None = None,
    panel_size: tuple[int, int] = (540, 680),
    ssaa: int = 1,
) -> Path:
    """Render a multi-angle preview composite (front oblique + back oblique) to a PNG file."""
    if mesh is None:
        mesh = build_iphone17_promax()
    if display_texture is None:
        display_texture = make_test_display_texture()

    pw, ph = panel_size
    center = (0.0, 0.0, -BODY_THICKNESS_M * 0.5)

    # Front oblique view: camera in +z, slightly to -y (right) and +x (top) to show buttons & bezel
    front_img = render_view(
        mesh,
        eye=(0.055, -0.145, 0.305),
        target=center,
        up=(1.0, 0.0, 0.0),
        width=pw,
        height=ph,
        fov_y_deg=34.0,
        display_texture=display_texture,
        ssaa=ssaa,
    )

    # Back oblique view: camera in -z, showing full-width camera plateau, 3 lenses, flash/LiDAR & buttons
    back_img = render_view(
        mesh,
        eye=(0.055, -0.155, -0.310),
        target=center,
        up=(1.0, 0.0, 0.0),
        width=pw,
        height=ph,
        fov_y_deg=34.0,
        display_texture=display_texture,
        ssaa=ssaa,
    )

    # Composite with header & footer annotations
    header_h = 54
    footer_h = 36
    gap = 4
    total_w = pw * 2 + gap
    total_h = header_h + ph + footer_h

    canvas = np.full((total_h, total_w, 3), (24, 22, 20), dtype=np.uint8)
    canvas[header_h:header_h + ph, 0:pw] = front_img
    canvas[header_h:header_h + ph, pw + gap:total_w] = back_img

    cv2.putText(
        canvas,
        "iPhone 17 Pro Max 3D Model (fip.phone3d)",
        (18, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (240, 240, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{mesh.vertex_count:,} verts | {mesh.face_count:,} tris | 163.0 x 77.6 x 8.25 mm",
        (total_w - 495, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (180, 195, 215),
        1,
        cv2.LINE_AA,
    )

    # Panel subtitles in footer
    cv2.putText(
        canvas,
        "Front 3/4 (+z display, 158.4 x 72.9 mm, UV [0,1]^2)",
        (18, header_h + ph + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Back 3/4 (-z camera plateau, 3 lenses, flash & LiDAR)",
        (pw + gap + 18, header_h + ph + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), canvas):
        raise RuntimeError(f"Failed to write preview PNG to {out}")
    return out

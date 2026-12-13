"""Headset HUD panel for guided collect sessions.

Renders the session ``/state`` JSON into an RGBA uint8 texture with Czech diacritics
(using Pillow) and displays it as a head-following OpenVR overlay via
``fip.sharedtex.SharedTexture``.

``openvr`` and ``fip.sharedtex`` are imported lazily inside ``run_panel`` so
``render_panel`` and the placement math can be imported and tested on machines
without OpenVR or Linux DRM/GBM.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL_WIDTH_M = 0.45
PANEL_DIST_M = 0.60
PANEL_DROP_M = 0.15
YAW_TAU_S = 1.0
POLL_PERIOD_S = 0.2
FRAME_PERIOD_S = 1.0 / 60.0

BG_RGBA = (14, 18, 26, 224)
DIVIDER_RGBA = (52, 62, 78, 224)
FG_PRIMARY = (245, 248, 252, 255)
FG_MUTED = (176, 188, 208, 255)
FG_ACCENT = (145, 205, 255, 255)
FG_COUNTDOWN = (255, 206, 72, 255)
FG_RED = (245, 65, 70, 255)
FG_GREEN = (72, 224, 130, 255)

_REGULAR_FONT_CANDIDATES = (
    # SteamOS / Linux DejaVuSans (preferred, full Czech glyph coverage)
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "DejaVuSans.ttf",
    # Other Czech-capable system sans-serif fallbacks (Linux & macOS)
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/SFNS.ttf",
)

_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/SFNS.ttf",
)

_font_path_cache: dict[bool, str | None] = {}
_warned_default_font = False


def _find_font_path(bold: bool) -> str | None:
    if bold in _font_path_cache:
        return _font_path_cache[bold]
    candidates = _BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES
    for path in candidates:
        if os.path.isabs(path) and not os.path.exists(path):
            continue
        try:
            ImageFont.truetype(path, 24)
            _font_path_cache[bold] = path
            return path
        except OSError:
            continue
    _font_path_cache[bold] = None
    return None


def _load_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    global _warned_default_font
    size_px = max(10, int(round(size_px)))
    path = _find_font_path(bold)
    if path is None and bold:
        path = _find_font_path(False)
    if path is not None:
        return ImageFont.truetype(path, size_px)
    if not _warned_default_font:
        warnings.warn(
            "DejaVuSans / Czech-capable system font not found; falling back to Pillow default font",
            RuntimeWarning,
            stacklevel=2,
        )
        _warned_default_font = True
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    return float(draw.textlength(text, font=font))


def _line_height(font) -> int:
    try:
        ascent, descent = font.getmetrics()
        return max(1, int(ascent + descent))
    except AttributeError:
        bbox = font.getbbox("Ág")
        return max(1, int(bbox[3] - bbox[1]))


def _truncate_line(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> str:
    if _text_width(draw, text, font) <= max_w:
        return text
    ellipsis = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _text_width(draw, text[:mid].rstrip() + ellipsis, font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ellipsis


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> list[str]:
    lines: list[str] = []
    for raw_para in text.splitlines() or [""]:
        words = raw_para.split()
        if not words:
            if lines:
                lines.append("")
            continue
        cur = ""
        for word in words:
            candidate = word if not cur else f"{cur} {word}"
            if _text_width(draw, candidate, font) <= max_w:
                cur = candidate
                continue
            if cur:
                lines.append(cur)
                cur = ""
            if _text_width(draw, word, font) <= max_w:
                cur = word
            else:
                # Break an overly long token character-by-character so it never exceeds max_w.
                chunk = ""
                for ch in word:
                    if chunk and _text_width(draw, chunk + ch, font) > max_w:
                        lines.append(chunk)
                        chunk = ch
                    else:
                        chunk += ch
                cur = chunk
        if cur:
            lines.append(cur)
    return lines


def _fit_wrapped_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: float,
    max_h: float,
    sizes: tuple[int, ...],
    bold: bool = False,
    line_spacing: float = 1.24,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int]:
    """Choose the largest font in ``sizes`` whose wrapped text fits in (max_w, max_h)."""
    chosen_font = _load_font(sizes[-1], bold=bold)
    chosen_lines: list[str] = []
    chosen_step = 1
    for sz in sizes:
        font = _load_font(sz, bold=bold)
        lines = _wrap_text(draw, text, font, max_w)
        lh = _line_height(font)
        step = max(lh + 2, int(round(lh * line_spacing)))
        total_h = lh + max(0, len(lines) - 1) * step if lines else 0
        chosen_font, chosen_lines, chosen_step = font, lines, step
        if total_h <= max_h:
            return font, lines, step

    # Clamp to the lines that fit vertically at the smallest size.
    lh = _line_height(chosen_font)
    max_lines = max(1, int((max_h - lh) // chosen_step) + 1)
    if len(chosen_lines) > max_lines:
        clamped = chosen_lines[:max_lines]
        clamped[-1] = _truncate_line(draw, clamped[-1] + " …", chosen_font, max_w)
        chosen_lines = clamped
    return chosen_font, chosen_lines, chosen_step


def _format_mmss(seconds: float) -> str:
    total = max(0, int(math.ceil(seconds)))
    return f"{total // 60}:{total % 60:02d}"


def render_panel(state: dict, size: tuple[int, int] = (1024, 512)) -> np.ndarray:
    """Render a collect session ``/state`` dict into an RGBA uint8 array (H, W, 4)."""
    w, h = int(size[0]), int(size[1])
    scale = h / 512.0
    mx = max(12, int(round(w * 0.045)))
    max_w = float(w - 2 * mx)

    img = Image.new("RGBA", (w, h), BG_RGBA)
    draw = ImageDraw.Draw(img)

    header_bottom = int(round(h * 0.19))
    body_top = int(round(h * 0.23))
    body_bottom = int(round(h * 0.72))
    footer_div_y = int(round(h * 0.75))
    footer_top = int(round(h * 0.77))
    footer_bottom = int(round(h * 0.96))

    # Subtle horizontal dividers kept strictly inside the horizontal text margins.
    draw.line([(mx, header_bottom), (w - mx, header_bottom)], fill=DIVIDER_RGBA, width=max(1, int(round(2 * scale))))
    draw.line([(mx, footer_div_y), (w - mx, footer_div_y)], fill=DIVIDER_RGBA, width=max(1, int(round(2 * scale))))

    phase = str(state.get("phase") or "ready")
    step = state.get("step") if isinstance(state.get("step"), dict) else None

    # ---- Line 1: header
    header_font = _load_font(int(round(30 * scale)), bold=True)
    if phase == "done":
        scenario = state.get("scenario")
        header_text = str(scenario) if scenario else "Sběr dat"
    else:
        idx = int(state.get("step_index") or 0) + 1
        total = int(state.get("steps_total") or 1)
        step_id = step.get("id") if step else None
        header_text = f"Krok {idx} / {total}" + (f" · {step_id}" if step_id else "")
    header_text = _truncate_line(draw, header_text, header_font, max_w)
    header_y = (header_bottom - _line_height(header_font)) // 2
    draw.text((mx, header_y), header_text, font=header_font, fill=FG_MUTED)

    # ---- Middle: instruction (wrapped)
    body_max_h = float(body_bottom - body_top)
    if phase == "done":
        body_text = "Sezení skončilo"
        body_sizes = tuple(max(12, int(round(s * scale))) for s in (56, 48, 40, 32))
        body_bold = True
    else:
        body_text = str((step or {}).get("instruction") or "")
        body_sizes = tuple(max(12, int(round(s * scale))) for s in (44, 38, 32, 27, 23, 19))
        body_bold = False

    if body_text:
        bfont, blines, bstep = _fit_wrapped_lines(
            draw, body_text, max_w, body_max_h, body_sizes, bold=body_bold
        )
        blh = _line_height(bfont)
        block_h = blh + max(0, len(blines) - 1) * bstep
        y = body_top + max(0, int((body_max_h - block_h) // 2))
        for line in blines:
            draw.text((mx, y), line, font=bfont, fill=FG_PRIMARY)
            y += bstep

    # ---- Bottom: phase status / countdown / REC / review
    footer_h = float(footer_bottom - footer_top)
    footer_mid_y = (footer_top + footer_bottom) // 2

    if phase == "countdown":
        cd = state.get("countdown")
        num_str = str(max(1, int(math.ceil(cd)))) if isinstance(cd, (int, float)) else ""
        cfont = _load_font(int(round(64 * scale)), bold=True)
        cy = footer_mid_y - _line_height(cfont) // 2
        draw.text((mx, cy), num_str, font=cfont, fill=FG_COUNTDOWN)

    elif phase == "recording":
        sec_left = state.get("seconds_left")
        rec_label = f"REC {_format_mmss(sec_left)}" if isinstance(sec_left, (int, float)) else "REC"
        rfont = _load_font(int(round(46 * scale)), bold=True)
        dot_r = max(6, int(round(14 * scale)))
        dot_cx = mx + dot_r
        draw.ellipse(
            (dot_cx - dot_r, footer_mid_y - dot_r, dot_cx + dot_r, footer_mid_y + dot_r),
            fill=FG_RED,
        )
        text_x = dot_cx + dot_r + int(round(16 * scale))
        draw.text(
            (text_x, footer_mid_y),
            _truncate_line(draw, rec_label, rfont, max_w - (text_x - mx)),
            font=rfont,
            fill=FG_RED,
            anchor="lm",
        )

    elif phase == "review":
        rev = state.get("review") if isinstance(state.get("review"), dict) else {}
        if rev.get("ok"):
            sets = rev.get("sets")
            msg = f"Uloženo: {sets} snímků" if sets is not None else "Uloženo"
            color = FG_GREEN
        else:
            msg = str(rev.get("message") or "Nahrávání selhalo")
            color = FG_RED
        rsizes = tuple(max(12, int(round(s * scale))) for s in (40, 34, 28, 24, 20))
        rfont, rlines, rstep = _fit_wrapped_lines(draw, msg, max_w, footer_h, rsizes, bold=True, line_spacing=1.15)
        rlh = _line_height(rfont)
        rblock_h = rlh + max(0, len(rlines) - 1) * rstep
        ry = footer_top + max(0, int((footer_h - rblock_h) // 2))
        for line in rlines:
            draw.text((mx, ry), line, font=rfont, fill=color)
            ry += rstep

    elif phase == "done":
        dfont = _load_font(int(round(38 * scale)), bold=True)
        dy = footer_mid_y - _line_height(dfont) // 2
        draw.text((mx, dy), "Hotovo", font=dfont, fill=FG_GREEN)

    else:
        # ready (and fallback)
        is_record = True if step is None else step.get("record", True) is not False
        hint = "Ťukni na telefonu Start" if is_record else "Ťukni na telefonu Další"
        hfont = _load_font(int(round(38 * scale)), bold=True)
        hy = footer_mid_y - _line_height(hfont) // 2
        draw.text((mx, hy), _truncate_line(draw, hint, hfont, max_w), font=hfont, fill=FG_ACCENT)

    return np.asarray(img, dtype=np.uint8)


# ---- OpenVR pose math (pure numpy, testable without openvr)


def head_yaw(head_pose: np.ndarray) -> float | None:
    """Horizontal yaw angle (rad) of an OpenVR HMD pose (looks along -Z). None near zenith/nadir."""
    fwd = -head_pose[:3, 2]
    if math.hypot(float(fwd[0]), float(fwd[2])) < 1e-3:
        return None
    return math.atan2(float(fwd[0]), float(-fwd[2]))


def smooth_yaw(current: float, target: float, dt: float, tau: float = YAW_TAU_S) -> float:
    """Exponentially smooth an angle toward ``target`` along the shortest arc."""
    if dt <= 0.0 or tau <= 0.0:
        return target
    diff = (target - current + math.pi) % (2.0 * math.pi) - math.pi
    alpha = 1.0 - math.exp(-dt / tau)
    return current + alpha * diff


def panel_transform(
    head_pose: np.ndarray,
    yaw: float,
    dist_m: float = PANEL_DIST_M,
    drop_m: float = PANEL_DROP_M,
) -> np.ndarray:
    """4x4 OpenVR overlay transform placed ``dist_m`` ahead at ``yaw`` and ``drop_m`` below the eyes.

    Tilts gently upward to face the head position while keeping the panel's top edge horizontal.
    """
    h_pos = np.asarray(head_pose[:3, 3], dtype=float)
    horiz_fwd = np.array([math.sin(yaw), 0.0, -math.cos(yaw)], dtype=float)
    pos = h_pos + dist_m * horiz_fwd + np.array([0.0, -drop_m, 0.0], dtype=float)

    to_head = h_pos - pos
    z_axis = to_head / np.linalg.norm(to_head)
    world_up = np.array([0.0, 1.0, 0.0], dtype=float)
    x_axis = np.cross(world_up, z_axis)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        x_axis = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=float)
    else:
        x_axis = x_axis / x_norm
    y_axis = np.cross(z_axis, x_axis)

    M = np.eye(4, dtype=float)
    M[:3, 0] = x_axis
    M[:3, 1] = y_axis
    M[:3, 2] = z_axis
    M[:3, 3] = pos
    return M


def _render_key(state: dict) -> tuple:
    """Key capturing only the fields that affect the rendered panel image."""
    phase = state.get("phase")
    step = state.get("step") if isinstance(state.get("step"), dict) else None
    step_key = (
        None
        if step is None
        else (step.get("id"), step.get("instruction"), step.get("record"))
    )
    cd = state.get("countdown")
    cd_key = max(1, int(math.ceil(cd))) if isinstance(cd, (int, float)) else None
    sl = state.get("seconds_left")
    sl_key = max(0, int(math.ceil(sl))) if isinstance(sl, (int, float)) else None
    rev = state.get("review") if isinstance(state.get("review"), dict) else None
    rev_key = None if rev is None else (rev.get("ok"), rev.get("sets"), rev.get("message"))
    return (
        state.get("scenario"),
        state.get("step_index"),
        state.get("steps_total"),
        phase,
        step_key,
        cd_key,
        sl_key,
        rev_key,
    )


def _fetch_state(state_url: str, timeout: float = 0.5) -> dict | None:
    try:
        with urllib.request.urlopen(state_url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError):
        return None


def _from34(m) -> np.ndarray:
    M = np.eye(4, dtype=float)
    for r in range(3):
        for c in range(4):
            M[r, c] = m.m[r][c]
    return M


def _mat34(openvr, M: np.ndarray):
    m = openvr.HmdMatrix34_t()
    for r in range(3):
        for c in range(4):
            m.m[r][c] = float(M[r, c])
    return m


def run_panel(state_url: str, stop: threading.Event) -> None:
    """Display the collect HUD overlay in SteamVR until ``stop`` is set or SteamVR quits."""
    import openvr
    from fip.sharedtex import SharedTexture

    openvr.init(openvr.VRApplication_Overlay)
    vr_sys = openvr.VRSystem()
    ov = openvr.IVROverlay()
    handle = ov.createOverlay("frame-iphone.collect", "Collect")
    ov.setOverlayWidthInMeters(handle, PANEL_WIDTH_M)
    ov.setOverlaySortOrder(handle, 10)
    tex = SharedTexture(ov, handle)

    poses = (openvr.TrackedDevicePose_t * 1)()
    ev = openvr.VREvent_t()

    shown = False
    last_key: tuple | None = None
    last_poll = 0.0
    last_t = time.monotonic()
    yaw: float | None = None

    try:
        while not stop.is_set():
            now = time.monotonic()
            dt = max(0.0, min(0.5, now - last_t))
            last_t = now

            # Update overlay transform from HMD pose with 1 s yaw smoothing.
            vr_sys.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0, poses)
            if poses[0].bPoseIsValid:
                H = _from34(poses[0].mDeviceToAbsoluteTracking)
                target_yaw = head_yaw(H)
                if target_yaw is not None:
                    yaw = target_yaw if yaw is None else smooth_yaw(yaw, target_yaw, dt, tau=YAW_TAU_S)
                if yaw is not None:
                    M = panel_transform(H, yaw, dist_m=PANEL_DIST_M, drop_m=PANEL_DROP_M)
                    ov.setOverlayTransformAbsolute(handle, openvr.TrackingUniverseStanding, _mat34(openvr, M))

            # Poll /state at 5 Hz and re-render only when visible content changes.
            if now - last_poll >= POLL_PERIOD_S:
                last_poll = now
                state = _fetch_state(state_url)
                if state is not None:
                    key = _render_key(state)
                    if key != last_key:
                        img = render_panel(state)
                        try:
                            ok = tex.show(img)
                        except RuntimeError as e:
                            ok = False
                            print(f"collect panel texture not shown: {e}", file=sys.stderr)
                        if ok is False:
                            # SharedTexture.show signals a failed buffer write by returning
                            # False: keep last_key so the next poll draws it again
                            print("collect panel texture not shown; retrying", file=sys.stderr)
                        else:
                            last_key = key
                            if not shown:
                                ov.showOverlay(handle)
                                shown = True

            while vr_sys.pollNextEvent(ev):
                if ev.eventType == openvr.VREvent_Quit:
                    return

            stop.wait(FRAME_PERIOD_S)
    finally:
        try:
            ov.hideOverlay(handle)
            ov.destroyOverlay(handle)
        finally:
            openvr.shutdown()

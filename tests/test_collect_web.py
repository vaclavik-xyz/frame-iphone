"""Tests for the self-contained phone web page (frame/collect/web/index.html)."""
from __future__ import annotations

import re
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "frame" / "collect" / "web" / "index.html"


def test_page_has_all_phases_and_modes():
    html = PAGE.read_text(encoding="utf-8")

    # All five session phases handled
    for phase in ("ready", "countdown", "recording", "review", "done"):
        assert re.search(rf"""['"]{re.escape(phase)}['"]""", html), f"missing phase handler for {phase!r}"

    # All five phone modes handled
    for mode in ("white", "flash", "flash-dark", "free", "none"):
        assert re.search(rf"""['"]{re.escape(mode)}['"]""", html), f"missing phone mode {mode!r}"

    # Czech wearer-facing labels and messages
    for label in ("Krok", "Start", "Další", "Opakovat", "Konec", "Hotovo:", "Sezení skončilo"):
        assert label in html, f"missing Czech label {label!r}"

    assert (
        "Teď přepni do svých aplikací. Zpět sem po zvuku/vibraci není potřeba — krok skončí sám."
        in html
    )


def test_page_is_self_contained_and_fullscreen_capable():
    html = PAGE.read_text(encoding="utf-8")

    # Self-contained: no external scripts or stylesheets
    assert not re.search(r"<script[^>]+src=", html, re.IGNORECASE)
    assert not re.search(r"<link[^>]+rel=['\"]stylesheet['\"]", html, re.IGNORECASE)

    # Full-screen home-screen meta tags (matching frame/flash/index.html)
    assert 'name="apple-mobile-web-app-capable"' in html
    assert 'name="mobile-web-app-capable"' in html
    assert 'name="apple-mobile-web-app-status-bar-style"' in html
    assert "viewport-fit=cover" in html

    # Talks to the three server endpoints
    assert "/state" in html
    assert "/action" in html
    assert "/phone-log" in html

import cv2
import numpy as np

from fip.detect import clockwise, find_candidates


def rounded_rect(img, centre, size, angle_deg, radius, value):
    """Draw a filled rounded rectangle; return its tangent rectangle's corners."""
    w, h = size
    big = np.zeros((img.shape[0] * 4, img.shape[1] * 4), np.uint8)       # 4x supersampled
    c = np.array(centre) * 4
    R = np.array([[np.cos(np.radians(angle_deg)), -np.sin(np.radians(angle_deg))],
                  [np.sin(np.radians(angle_deg)), np.cos(np.radians(angle_deg))]])
    r4 = radius * 4
    pts = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        cc = np.array([sx * (w * 2 - r4), sy * (h * 2 - r4)])
        for a in np.radians(np.arange(a0, a0 + 91, 5)):
            pts.append(cc + r4 * np.array([np.cos(a), np.sin(a)]))
    pts = (np.array(pts) @ R.T + c).astype(np.int32)
    cv2.fillPoly(big, [pts], value)
    small = cv2.resize(big, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    np.maximum(img, small, out=img)
    tangent = np.array([[w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2], [w / 2, -h / 2]]) @ R.T + centre
    return clockwise(tangent - 0.375)        # INTER_AREA shifts pixel centres by 3/8 px at 4x


def test_saturated_screen_corners():
    img = np.full((400, 500), 60, np.uint8)
    truth = rounded_rect(img, (250, 200), (150, 70), 23, 8, 255)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    cs = find_candidates(img)
    assert len(cs) == 1
    d = np.linalg.norm(cs[0].corners[:, None] - truth[None], axis=2).min(axis=1)
    assert d.max() < 1.0, d


def test_textured_screen_with_icons_is_one_candidate():
    img = np.full((400, 500), 50, np.uint8)
    truth = rounded_rect(img, (240, 210), (110, 52), -40, 6, 170)
    rng = np.random.default_rng(3)
    for _ in range(12):                                       # dark icons on the screen
        p = truth.mean(axis=0) + rng.uniform(-18, 18, 2)
        cv2.circle(img, tuple(int(v) for v in p), 3, 80, -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    cs = find_candidates(img)
    assert len(cs) == 1
    d = np.linalg.norm(cs[0].corners[:, None] - truth[None], axis=2).min(axis=1)
    assert d.max() < 1.5, d


def test_non_quads_rejected():
    img = np.full((300, 300), 40, np.uint8)
    cv2.circle(img, (150, 150), 40, 255, -1)                 # a lamp
    cv2.fillPoly(img, [np.array([[20, 20], [90, 20], [55, 80]])], 255)   # a triangle
    assert find_candidates(img) == []


def test_edges_do_not_depend_on_the_threshold():
    # a screen whose brightness falls off towards its edge: thresholds at 140 and 220 see
    # different outlines; after refine_edges both land on the half-level crossing
    img = np.full((400, 500), 40, np.uint8)
    truth = rounded_rect(img, (250, 200), (160, 76), 15, 8, 255)
    img = cv2.GaussianBlur(img, (0, 0), 3.0)                 # a wide, soft edge
    a = find_candidates(img, levels=(140,))
    b = find_candidates(img, levels=(220,))
    assert len(a) == 1 and len(b) == 1
    d = np.linalg.norm(a[0].corners[:, None] - b[0].corners[None], axis=2).min(axis=1)
    assert d.max() < 1.0, d
    e = np.linalg.norm(a[0].corners[:, None] - truth[None], axis=2).min(axis=1)
    assert e.max() < 1.5, e


def test_half_size_search_lands_on_the_full_size_edges():
    img = np.full((800, 900), 50, np.uint8)
    truth = rounded_rect(img, (430, 380), (170, 80), 31, 8, 250)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    cs = find_candidates(img, downscale=2)
    assert len(cs) == 1
    d = np.linalg.norm(cs[0].corners[:, None] - truth[None], axis=2).min(axis=1)
    assert d.max() < 1.0, d


def test_half_size_search_keeps_the_full_size_area_limits():
    from fip.detect import MAX_AREA
    img = np.full((1000, 1000), 40, np.uint8)
    w = int(np.sqrt(MAX_AREA * 3))               # a 2:1 bright rectangle, 1.5x the full-size limit
    cv2.rectangle(img, (100, 100), (100 + w, 100 + w // 2), 250, -1)
    assert find_candidates(img) == []
    assert find_candidates(img, downscale=2) == []


def test_a_thumb_notch_still_gives_the_screen_and_its_corners():
    img = np.full((400, 500), 50, np.uint8)
    truth = rounded_rect(img, (250, 200), (170, 80), 12, 8, 250)
    # a thumb: a dark finger shape entering from below, across a long side
    # (solidity about 0.84: the old 0.88 threshold refused it)
    cv2.ellipse(img, (215, 240), (22, 60), 15, 0, 360, 70, -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    cs = find_candidates(img)
    assert len(cs) == 1 and 0.8 <= cs[0].solidity < 0.88, [c.solidity for c in cs]
    d = np.sort(np.linalg.norm(cs[0].corners[:, None] - truth[None], axis=2).min(axis=1))
    # the corner next to the thumb moves (its side line loses points near it): 2.5 px here,
    # about 3-4 mm at 0.4 m; the other corners stay put
    assert d[:3].max() < 1.0 and d[3] < 3.0, d


def test_a_shapeless_bright_blob_is_still_refused():
    img = np.full((400, 500), 50, np.uint8)
    cv2.fillPoly(img, [np.array([[100, 100], [300, 100], [300, 140], [160, 140], [160, 300], [100, 300]])], 250)
    assert find_candidates(img) == []                     # an L: solidity about 0.55


def test_saturated_screen_held_in_a_bright_hand():
    # close to the cameras the IR-lit hand around the phone is nearly as bright as the screen
    # (about 200-235 against 255 in the 2026-12-13 in-hand take): only a level above the hand
    # separates the screen from it
    img = np.full((400, 500), 60, np.uint8)
    cv2.ellipse(img, (205, 230), (95, 60), 23, 0, 360, 235, -1)          # the hand, under one end
    truth = rounded_rect(img, (250, 200), (150, 70), 23, 8, 255)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    cs = [c for c in find_candidates(img) if np.linalg.norm(c.centre - truth.mean(axis=0)) < 20]
    assert cs
    d = np.linalg.norm(cs[0].corners[:, None] - truth[None], axis=2).min(axis=1)
    assert d.max() < 2.0, d

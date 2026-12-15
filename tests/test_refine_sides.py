"""refine_sides: each side of a network's quad onto the screen's edge where that side shows one.

Synthetic side-camera views: background, the phone's body (lighter, IR-lit), a dark bezel and
the display (the tangent rectangle is the truth), with the network's corners as the truth plus
noise (corner networks are 1.1-1.6 px off, docs/network.md).
"""
import cv2
import numpy as np

from fip.detect import clockwise, find_edges, refine_sides

SS = 4    # supersampling


def _rect(centre, size, angle_deg):
    w, h = size
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.array([[w / 2, h / 2], [-w / 2, h / 2], [-w / 2, -h / 2], [w / 2, -h / 2]]) @ R.T + centre


def _fill(big, poly, value):
    cv2.fillPoly(big, [np.round(poly * SS + (SS - 1) / 2).astype(np.int32)], value)


def phone(content=None, centre=(250, 200), size=(150, 70), angle=17, shape=(400, 500)):
    """(big supersampled canvas, truth corners in the small image, to_small(big))."""
    big = np.full((shape[0] * SS, shape[1] * SS), 90, np.uint8)
    _fill(big, _rect(centre, (size[0] + 18, size[1] + 18), angle), 150)     # body
    _fill(big, _rect(centre, (size[0] + 8, size[1] + 8), angle), 20)        # bezel
    _fill(big, _rect(centre, size, angle), 235)                              # display
    truth = clockwise(_rect(centre, size, angle))
    if content is not None:
        content(big, centre, size, angle)
    return big, truth


def small(big):
    img = cv2.resize(big, (big.shape[1] // SS, big.shape[0] // SS), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def err(q, truth):
    return float(np.linalg.norm(clockwise(q) - truth, axis=1).mean())


def noisy(truth, rng, sigma=1.3):
    return truth + rng.normal(0, sigma, truth.shape)


def _along(centre, size, angle, t0, t1, v0, v1):
    """The part of the display between fractions t0..t1 of its long axis and v0..v1 of its short."""
    w, h = size
    a = np.radians(angle)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array(centre)
    return np.array([c + (t * w - w / 2) * u + (s * h - h / 2) * v
                     for t, s in ((t0, v0), (t1, v0), (t1, v1), (t0, v1))])


def test_all_four_sides_give_find_edges_result_unchanged():
    big, truth = phone()
    img = small(big)
    q = noisy(truth, np.random.default_rng(1))
    fit = refine_sides(img, q)
    old = find_edges(img, q, half=6.0, min_points=10, min_step=40.0)
    assert fit.path == 'all4' and old is not None
    assert np.array_equal(fit.corners, old)


def _gain(content, seeds=40, **kw):
    big, truth = phone(content)
    img = small(big)
    raw, new, olds, paths = [], [], [], []
    for s in range(seeds):
        q = noisy(truth, np.random.default_rng(s))
        fit = refine_sides(img, q, **kw)
        raw.append(err(q, truth))
        new.append(err(fit.corners, truth))
        olds.append(find_edges(img, q, half=6.0, min_points=10, min_step=40.0) is not None)
        paths.append((fit.path, sum(fit.sides)))
    return np.array(raw), np.array(new), olds, paths, img, truth


def test_dark_ui_end_refines_the_three_lit_sides():
    # a dark app UI over the last 30% of the display: that short side has no bright-to-dark
    # step, the others do; the old rule (all four sides) refines nothing
    def dark_end(big, centre, size, angle):
        _fill(big, _along(centre, size, angle, 0.7, 1.0, 0.0, 1.0), 30)
    raw, new, olds, paths, _, _ = _gain(dark_end)
    assert not any(olds)
    assert all(p[0] == 'partial' and p[1] >= 2 for p in paths), paths
    assert sum(p[1] == 3 for p in paths) >= 0.85 * len(paths)
    assert np.median(new) < 0.65 * np.median(raw), (np.median(new), np.median(raw))
    assert np.mean(new < raw) > 0.9


def test_finger_across_a_side_leaves_the_others_refined():
    # a finger (IR-lit skin, darker than the saturated screen) across a long side
    def finger(big, centre, size, angle):
        p = _along(centre, size, angle, 0.38, 0.58, -0.6, 0.3)
        _fill(big, p, 175)
        tip = (_along(centre, size, angle, 0.38, 0.58, 0.3, 0.3)[:2].mean(axis=0) * SS).astype(int)
        cv2.circle(big, tuple(int(v) for v in tip), int(0.1 * size[0] * SS), 175, -1)
    raw, new, olds, paths, _, _ = _gain(finger)
    assert np.median(new) < 0.6 * np.median(raw)
    assert np.mean(new < raw) > 0.9
    assert all(p[1] >= 2 for p in paths) and sum(p[1] >= 3 for p in paths) >= 0.9 * len(paths)


def test_glare_beyond_a_side_is_not_an_edge():
    # glare: a saturated bloom spilling out over one short side; that side has no step
    def glare(big, centre, size, angle):
        p = _along(centre, size, angle, 0.92, 1.25, -0.3, 1.3)
        _fill(big, p, 250)
    raw, new, olds, paths, _, _ = _gain(glare)
    assert not any(olds)
    assert all(p[0] == 'partial' and p[1] >= 2 for p in paths), paths
    assert sum(p[1] == 3 for p in paths) >= 0.85 * len(paths)
    assert np.median(new) < 0.65 * np.median(raw)
    assert np.mean(new < raw) > 0.9


def _side_offset(q, truth, k):
    """Mean signed outward offset of q's side k from the truth's side k (px)."""
    c = truth.mean(axis=0)
    a, b = truth[k], truth[(k + 1) % 4]
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([u[1], -u[0]])
    if (c - a) @ n > 0:
        n = -n
    q = clockwise(q)
    return float(np.mean([(q[k] - a) @ n, (q[(k + 1) % 4] - a) @ n]))


def test_a_finger_along_a_side_is_never_taken_beyond_the_guard():
    # a finger lying along a long side, its edge d px inside the display over the whole side:
    # a clean, straight bright-to-dark step that cannot be told from the screen's edge. With
    # a dark UI end (so the old all-four rule does not apply) refine_sides may take it within
    # max_shift of the network's side, never beyond
    max_shift = 4.0
    centre, size, angle = (250, 200), (150, 70), 17
    edge_mid = _along(centre, size, angle, 0, 1, 0, 0)[:2].mean(axis=0)      # the finger's side
    for d in (1.0, 2.5, 4.0, 5.0, 6.0):
        def content(big, c, s, a, d=d):
            _fill(big, _along(c, s, a, 0.7, 1.0, 0.0, 1.0), 30)
            _fill(big, _along(c, s, a, -0.1, 1.1, -0.5, d / s[1]), 175)
        big, truth = phone(content, centre, size, angle)
        img = small(big)
        k = int(np.argmin([np.linalg.norm((truth[j] + truth[(j + 1) % 4]) / 2 - edge_mid) for j in range(4)]))
        for s in range(20):
            q = noisy(truth, np.random.default_rng(100 + s), 0.6)
            fit = refine_sides(img, q, max_shift=max_shift)
            assert fit.path != 'all4'
            moved = _side_offset(fit.corners, truth, k) - _side_offset(q, truth, k)
            assert abs(moved) <= max_shift + 0.5, (d, s, moved)
            if d >= max_shift + 1.0:
                assert not fit.sides[k], (d, s)
                assert abs(_side_offset(fit.corners, truth, k)) < 2.0, (d, s)


def test_no_edge_anywhere_keeps_the_corners():
    big, truth = phone(lambda b, c, s, a: _fill(b, _rect(c, s, a), 22))      # a black screen
    img = small(big)
    q = noisy(truth, np.random.default_rng(3))
    fit = refine_sides(img, q)
    assert fit.path == 'none' and np.allclose(fit.corners, clockwise(q))


def test_the_nets_keep_the_all_four_rule_by_default():
    # partial refinement scored worse on the overlay benchmark (docs/detection.md): opt-in only
    from fip.corner_net import HybridScreenNet
    from fip.screen_net import ScreenNet, refine_quad
    import inspect
    assert inspect.signature(ScreenNet.__init__).parameters['edges'].default == 'all4'
    assert inspect.signature(HybridScreenNet.__init__).parameters['edges'].default == 'all4'
    big, truth = phone(lambda b, c, s, a: _fill(b, _along(c, s, a, 0.7, 1.0, 0.0, 1.0), 30))
    img = small(big)
    q = noisy(truth, np.random.default_rng(5))
    assert np.array_equal(refine_quad(img, q), q)            # old rule: no side refined
    assert not np.array_equal(refine_quad(img, q, 'partial'), q)

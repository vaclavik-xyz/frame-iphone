import cv2
import numpy as np

from fip.camera import Camera
from fip.geom import angle_deg, rodrigues
from fip.pose import Pose, mono_poses
from fip.source import CameraFrame, FrameSet
from fip.detect import find_candidates
from fip.tracker import PhoneTracker
from test_pose import head_cams, observe


def _poly(cam, pose, corners_phone):
    c = corners_phone @ pose.R.T + pose.t
    pts = np.concatenate([c[k] + np.linspace(0, 1, 40)[:, None] * (c[(k + 1) % 4] - c[k]) for k in range(4)])
    uv, _ = cam.project(pts)
    return np.round(uv * 4).astype(np.int32)


def render(cam, pose, size=(0.162, 0.078), island=True):
    """A lit screen (densely sampled edges, so the fisheye bends them) with the Dynamic
    Island: a dark bar 6 mm inside the model's +x end, 16 x 4 mm."""
    img = np.full((cam.height, cam.width), 40, np.uint8)
    if pose is not None:
        L, S = size
        rect = np.array([[-L / 2, S / 2, 0], [L / 2, S / 2, 0], [L / 2, -S / 2, 0], [-L / 2, -S / 2, 0]])
        cv2.fillPoly(img, [_poly(cam, pose, rect)], 250, shift=2)
        if island:
            x0, x1 = L / 2 - 0.008, L / 2 - 0.004
            pill = np.array([[x0, 0.008, 0], [x1, 0.008, 0], [x1, -0.008, 0], [x0, -0.008, 0]])
            cv2.fillPoly(img, [_poly(cam, pose, pill)], 30, shift=2)
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def frameset(cams, pose, head, t):
    frames = {}
    for cam in cams:
        frames[cam.name] = CameraFrame(cam.name, render(cam, pose), t, cam, head)
    return FrameSet(t, frames)


def test_tracker_follows_a_moving_phone_and_keeps_its_orientation():
    cams = head_cams()
    tr = PhoneTracker({c.name: c for c in cams}, full_every=1000)
    head = np.eye(4)
    head[:3, 3] = [0.1, 1.6, 0.2]                       # the head somewhere in the room
    results = []
    for i in range(6):
        R = rodrigues([0.25, -0.4 + 0.05 * i, 0.1])
        truth = Pose(R, np.array([0.03 + 0.01 * i, -0.12, -0.42]))
        results.append((truth, tr.step(frameset(cams, truth, head, i * 33_000_000))))
    for truth, r in results:
        assert r.kind == 'stereo'
        assert np.linalg.norm(r.pose.t - truth.t) < 0.006
        assert r.world is not None and np.allclose(r.world[:3, 3], head[:3, :3] @ r.pose.t + head[:3, 3])
    # the island's end is +x: the true orientation every time, never the 180-degree twin
    for truth, r in results:
        assert angle_deg(r.pose.R, truth.R) < 3.0
        assert r.island > 0
    r = tr.step(frameset(cams, None, head, 7 * 33_000_000))
    assert r.kind == 'none' and r.pose is None


def test_mono_poses_returns_both_tilts_once():
    cam = head_cams()[0]
    truth = Pose(rodrigues([0.05, 0.05, 0.3]), np.array([0.0, -0.05, -0.45]))   # near front-on
    ps = mono_poses(cam, observe(cam, truth, np.random.default_rng(4), noise=0.3))
    normals = [p.R[:, 2] for p in ps]
    for i in range(len(normals)):
        for j in range(i):
            assert normals[i] @ normals[j] < np.cos(np.radians(2.0))   # no flip twins
    assert any(p.R[:, 2] @ truth.R[:, 2] > np.cos(np.radians(5)) for p in ps[:2])


def _primed(cams, head):
    tr = PhoneTracker({c.name: c for c in cams}, full_every=1000)
    R = rodrigues([0.1, -0.2, 0.0])          # nearly facing the head
    for i in range(3):
        truth = Pose(R, np.array([0.02, -0.1, -0.42 + 0.002 * i]))
        assert tr.step(frameset(cams, truth, head, i * 33_000_000)).kind == 'stereo'
    return tr, R


def one_camera_set(cams, pose, head, t):
    fs = frameset(cams, pose, head, t)
    blank = render(cams[1], None)
    fs.frames['slam_right'] = CameraFrame('slam_right', blank, t, cams[1], head)
    return fs


def test_one_camera_follows_the_prediction():
    cams = head_cams()
    head = np.eye(4)
    tr, R = _primed(cams, head)
    truth = Pose(R, np.array([0.025, -0.1, -0.414]))
    r = tr.step(one_camera_set(cams, truth, head, 3 * 33_000_000))
    assert r.kind == 'mono'
    assert np.linalg.norm(r.pose.t - truth.t) < 0.02
    assert r.pose.R[:, 2] @ truth.R[:, 2] > np.cos(np.radians(5))


def test_one_camera_pose_turned_away_from_the_prediction_is_refused():
    cams = head_cams()
    head = np.eye(4)
    tr, R = _primed(cams, head)
    turned = Pose(rodrigues([np.radians(45), 0, 0]) @ R, np.array([0.02, -0.1, -0.414]))
    r = tr.step(one_camera_set(cams, turned, head, 3 * 33_000_000))
    assert r.kind == 'none'


def test_mono_poses_gives_two_distinct_tilts_for_a_tilted_screen():
    cam = head_cams()[0]
    truth = Pose(rodrigues([0.5, -0.3, 0.2]), np.array([0.0, -0.05, -0.45]))
    ps = mono_poses(cam, observe(cam, truth, np.random.default_rng(5), noise=0.1))
    assert len(ps) == 2
    assert ps[0].R[:, 2] @ ps[1].R[:, 2] < np.cos(np.radians(2.0))
    assert any(p.R[:, 2] @ truth.R[:, 2] > np.cos(np.radians(3)) for p in ps)


def _cross_set(cams, truth, head, right_image):
    fs = frameset(cams, truth, head, 0)
    fs.frames['slam_right'] = CameraFrame('slam_right', right_image, 0, cams[1], head)
    return fs


def test_cross_camera_stereo_when_one_view_is_broken_up():
    cams = head_cams()
    head = np.eye(4)
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    right = render(cams[1], truth)
    uv, _ = cams[1].project(truth.corners())
    c = uv.mean(axis=0).astype(int)
    # a dark widget band across the screen's width: the bright patch falls in two halves
    # (no whole candidate), the four sides keep most of their length
    band = right[:, c[0] - 6:c[0] + 6]
    right[:, c[0] - 6:c[0] + 6] = np.where(band > 100, 60, band)
    assert not any(abs(k.sides.max() - np.linalg.norm(uv[1] - uv[0])) < 10
                   for k in find_candidates(right, cams[1].lens_mask(85)))
    tr = PhoneTracker({k.name: k for k in cams})
    tr.scales = [1.0]
    r = tr.step(_cross_set(cams, truth, head, right))
    assert r.kind == 'stereo'
    assert np.linalg.norm(r.pose.t - truth.t) < 0.01


def test_cross_camera_refuses_when_the_other_view_has_no_screen():
    cams = head_cams()
    head = np.eye(4)
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    tr = PhoneTracker({k.name: k for k in cams})
    r = tr.step(_cross_set(cams, truth, head, render(cams[1], None)))
    assert r.kind != 'stereo' and r.pose is None
    flat = np.full((cams[1].height, cams[1].width), 200, np.uint8)     # bright, but no edges
    r = tr.step(_cross_set(cams, truth, head, flat))
    assert r.pose is None


def test_find_edges_needs_all_four_sides():
    from fip.detect import find_edges
    img = np.full((300, 400), 40, np.uint8)
    q = np.array([[120, 100], [280, 100], [280, 180], [120, 180]], float)
    cv2.fillConvexPoly(img, q.astype(np.int32), 230)
    assert find_edges(img, q + 3) is not None
    img[90:190, 270:300] = 230                     # the right side merges into a bright area
    assert find_edges(img, q + 3) is None


def test_acquiring_needs_the_island():
    cams = head_cams()
    head = np.eye(4)
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    fs = frameset(cams, truth, head, 0)
    for c in cams:                               # the same quad without the island: a lamp-like blob
        fs.frames[c.name] = CameraFrame(c.name, render(c, truth, island=False), 0, c, head)
    assert PhoneTracker({c.name: c for c in cams}).step(fs).pose is None
    assert PhoneTracker({c.name: c for c in cams}, require_island=False).step(fs).pose is not None


# the real screen's detected outline: 0.92 of the model's size in every take (148 x 72 mm,
# docs/detection.md); steady acquisition only takes poses of about that size
REAL_OUTLINE = (0.149, 0.0718)


def _islandless(cams, truth, head, t, size=REAL_OUTLINE):
    fs = frameset(cams, truth, head, t)
    for c in cams:
        fs.frames[c.name] = CameraFrame(c.name, render(c, truth, size=size, island=False), t, c, head)
    return fs


def test_a_still_screen_without_the_island_is_acquired_once_steady():
    # a saturated screen at arm's length or on the desk hides the island (2026-12-13); it is
    # taken once it has stayed put in the world for steady_n sets, while the head moves
    cams = head_cams()
    tr = PhoneTracker({c.name: c for c in cams})
    world = np.eye(4)
    world[:3, :3] = rodrigues([0.2, -0.3, 0.1])
    world[:3, 3] = [0.02, 1.5, -0.42]
    kinds = []
    for i in range(tr.steady_n):
        head = np.eye(4)
        head[:3, :3] = rodrigues([0.0, 0.03 * i, 0.0])          # the head turns, the phone stays
        head[:3, 3] = [0.0, 1.6, 0.0]
        rel = np.linalg.inv(head) @ world
        r = tr.step(_islandless(cams, Pose(rel[:3, :3], rel[:3, 3]), head, i * 50_000_000))
        kinds.append(r.kind)
    assert kinds[:-1] == ['none'] * (tr.steady_n - 1)
    assert kinds[-1] == 'stereo' and r.steady
    assert np.linalg.norm(r.world[:3, 3] - world[:3, 3]) < 0.006


def test_a_moving_or_wrongly_sized_quad_without_the_island_is_not_acquired():
    cams = head_cams()
    head = np.eye(4)
    R = rodrigues([0.2, -0.3, 0.1])
    tr = PhoneTracker({c.name: c for c in cams})
    for i in range(3 * tr.steady_n):                             # moving 3 cm a set
        truth = Pose(R, np.array([-0.15 + 0.03 * (i % 10), -0.1, -0.42]))
        assert tr.step(_islandless(cams, truth, head, i * 50_000_000)).pose is None
    tr = PhoneTracker({c.name: c for c in cams})
    truth = Pose(R, np.array([0.02, -0.1, -0.42]))
    for i in range(3 * tr.steady_n):                             # still, but 15% too big
        assert tr.step(_islandless(cams, truth, head, i * 50_000_000, size=(0.172, 0.083))).pose is None


def test_island_sets_the_top_even_when_turned_over():
    cams = head_cams()
    head = np.eye(4)
    # the phone upside down in the world: its +x (island) end points down
    truth = Pose(rodrigues([0.0, 0.0, np.pi]) @ rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    r = PhoneTracker({c.name: c for c in cams}).step(frameset(cams, truth, head, 0))
    assert r.pose is not None and angle_deg(r.pose.R, truth.R) < 3.0


def test_island_turning_the_continuity_choice_is_reported():
    cams = head_cams()
    head = np.eye(4)
    tr = PhoneTracker({c.name: c for c in cams})
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    assert not tr.step(frameset(cams, truth, head, 0)).island_turned
    # the phone turned 180 degrees about its normal between two sets: continuity alone would
    # keep the old top; the island says otherwise
    turned = Pose(truth.R @ np.diag([-1.0, -1.0, 1.0]), truth.t)
    for k in range(1, tr.turn_sets):
        # fewer sets than turn_sets in a row: one misread island must not flip the overlay
        r = tr.step(frameset(cams, turned, head, k * 33_000_000))
        assert not r.island_turned and angle_deg(r.pose.R, truth.R) < 3.0
    r = tr.step(frameset(cams, turned, head, tr.turn_sets * 33_000_000))
    assert r.island_turned and angle_deg(r.pose.R, turned.R) < 3.0


def test_a_single_contrary_island_reading_does_not_flip_the_pose():
    cams = head_cams()
    head = np.eye(4)
    tr = PhoneTracker({c.name: c for c in cams})
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    turned = Pose(truth.R @ np.diag([-1.0, -1.0, 1.0]), truth.t)
    t = 0
    for phone in (truth, truth, turned, truth, turned, truth):
        r = tr.step(frameset(cams, phone, head, t))
        t += 33_000_000
        assert r.pose is not None and angle_deg(r.pose.R, truth.R) < 3.0


def test_island_position_is_measured_from_the_top_edge():
    from fip.identity import island_from_edge
    cams = head_cams()
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    img = render(cams[0], truth)                  # island centre 6 mm inside the +x end
    d = island_from_edge(img, cams[0], truth, (0.162, 0.078))
    assert d is not None and abs(d - 6.0) < 0.8, d


def test_a_hint_is_searched_while_lost(monkeypatch):
    import fip.tracker as T
    cams = head_cams()
    head = np.eye(4)
    calls = []
    real = T.find_candidates

    def spy(img, mask=None, roi=None, **kw):
        calls.append(roi)
        return real(img, mask, roi=roi, **kw)

    monkeypatch.setattr(T, 'find_candidates', spy)
    empty = frameset(cams, None, head, 0)
    PhoneTracker({c.name: c for c in cams}).step(empty)
    assert all(r is None for r in calls)                  # no hint: whole-image searches only
    calls.clear()
    hint = np.array([0.0, -0.12, -0.40])
    PhoneTracker({c.name: c for c in cams}, parallel=False).step(empty, hints=[hint])
    rois = [r for r in calls if r is not None]
    assert len(rois) == 2                                 # one window per camera, around the hint
    for cam, (x0, y0, x1, y1) in zip(cams, rois):
        u, v = cam.project(hint[None])[0][0]
        assert x0 < u < x1 and y0 < v < y1


def test_the_periodic_whole_image_search_keeps_the_window(monkeypatch):
    # every full_every-th set also searches the whole image at half size; a phone that only the
    # window search finds (fingers across it break it up at half size) must not be lost then
    import fip.tracker as T
    cams = head_cams()
    head = np.eye(4)
    tr, R = _primed(cams, head)
    tr.full_every = 1                                      # this set is a whole-image turn
    real = T.find_candidates

    def half_size_blind(img, mask=None, roi=None, **kw):
        return [] if kw.get('downscale', 1) > 1 else real(img, mask, roi=roi, **kw)

    monkeypatch.setattr(T, 'find_candidates', half_size_blind)
    truth = Pose(R, np.array([0.025, -0.1, -0.414]))
    r = tr.step(frameset(cams, truth, head, 3 * 33_000_000))
    assert r.kind == 'stereo'
    assert np.linalg.norm(r.pose.t - truth.t) < 0.006


def test_the_network_alone_searches_the_whole_image_when_its_window_is_empty():
    # PhoneTracker(net=..., lit=False): a window search that finds nothing (the phone left
    # it) must fall back to the whole image, as the lit-quad search does
    cams = head_cams()
    head = np.eye(4)
    calls = []

    class WindowBlind:
        def candidates(self, img, mask=None, roi=None):
            calls.append(roi)
            return [] if roi is not None else find_candidates(img, mask)

    tr = PhoneTracker({c.name: c for c in cams}, net=WindowBlind(), lit=False, full_every=1000)
    R = rodrigues([0.1, -0.2, 0.0])
    for i in range(2):
        r = tr.step(frameset(cams, Pose(R, np.array([0.02, -0.1, -0.42 + 0.002 * i])), head, i * 33_000_000))
        assert r.kind == 'stereo'
    assert any(roi is not None for roi in calls)            # the second set had a window
    assert np.linalg.norm(r.pose.t - np.array([0.02, -0.1, -0.418])) < 0.006


def test_a_network_pair_is_acquired_without_the_island():
    # both cameras' candidates from the network (level 0), the screen's size: taken at once,
    # where the lit-quad pair of the same screen without the island is not
    from fip.screen_net import NET_LEVEL
    cams = head_cams()
    head = np.eye(4)
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    fs = _islandless(cams, truth, head, 0)

    class AsNet:
        def candidates(self, img, mask=None, roi=None):
            cs = find_candidates(img, mask)
            for c in cs:
                c.level = NET_LEVEL
            return cs

    assert PhoneTracker({c.name: c for c in cams}).step(fs).pose is None
    r = PhoneTracker({c.name: c for c in cams}, net=AsNet(), lit=False).step(fs)
    assert r.pose is not None and r.by_net
    assert np.linalg.norm(r.pose.t - truth.t) < 0.006
    big = _islandless(cams, truth, head, 0, size=(0.172, 0.083))    # 15% too big: not taken
    assert PhoneTracker({c.name: c for c in cams}, net=AsNet(), lit=False).step(big).pose is None


def test_parallel_stereo_matches_serial_and_clones_net():
    from fip.screen_net import NET_LEVEL
    cams = head_cams()
    head = np.eye(4)
    truth = Pose(rodrigues([0.2, -0.3, 0.1]), np.array([0.02, -0.1, -0.42]))
    fs = frameset(cams, truth, head, 0)
    clones = []

    class CloneableNet:
        def __init__(self, idx=0):
            self.idx = idx
            self.used_by = 0

        def clone(self):
            c = CloneableNet(len(clones) + 1)
            clones.append(c)
            return c

        def candidates(self, img, mask=None, roi=None):
            self.used_by += 1
            cs = find_candidates(img, mask, roi=roi)
            for c in cs:
                c.level = NET_LEVEL
            return cs

    net = CloneableNet()
    tr_par = PhoneTracker({c.name: c for c in cams}, net=net, lit=False, parallel=True)
    tr_ser = PhoneTracker({c.name: c for c in cams}, net=CloneableNet(), lit=False, parallel=False)
    try:
        assert tr_par.parallel and len(clones) == 1
        r_par = tr_par.step(fs)
        r_ser = tr_ser.step(fs)
        assert r_par.kind == 'stereo' and r_ser.kind == 'stereo'
        assert net.used_by == 1 and clones[0].used_by == 1
        assert np.allclose(r_par.pose.t, r_ser.pose.t, atol=1e-6)
        assert angle_deg(r_par.pose.R, r_ser.pose.R) < 1e-4
    finally:
        tr_par.close()
        tr_ser.close()

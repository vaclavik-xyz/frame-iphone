"""The finger cut-out's geometry and mask math (fip/fingers.py), without the network."""
import cv2
import numpy as np

from fip.fingers import (GRID, Cut, FingerCutout, FingerMask, MaskParams, apply_alpha, fuse, grid_score, holes_to_alpha,
                         picture_alpha, plane_maps, plane_points, plane_score, pull, shadow_on_plane, up_plus_y)
from fip.pose import DEFAULT_SIZE, Pose
from fip.source import CameraFrame, FrameSet
from test_pose import head_cams, phone_truth

W, H = GRID


def _render_blob(cam, pose, at_m, r_m, size=DEFAULT_SIZE):
    """A camera image: screen-lit everywhere (score 1) except a disc of radius r_m around the
    phone-frame point at_m on the screen plane (score 0), drawn densely through the fisheye."""
    img = np.ones((cam.height, cam.width), np.float32)
    ang = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    for rr in np.linspace(0, r_m, 30):
        pts = np.stack([at_m[0] + rr * np.cos(ang), at_m[1] + rr * np.sin(ang), np.zeros_like(ang)], axis=1)
        uv, _ = cam.project(pts * [pose.scale, pose.scale, 1] @ pose.R.T + pose.t)
        q = np.round(uv).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < cam.width) & (q[:, 1] < cam.height)
        img[q[ok, 1], q[ok, 0]] = 0.0
    return img


def _cell_of(at_m, pose, size=DEFAULT_SIZE):
    L, S = size[0] * pose.scale, size[1] * pose.scale
    return int((S / 2 - at_m[1]) / S * H), int((at_m[0] + L / 2) / L * W)


def test_plane_maps_hit_the_projected_corners():
    cam = head_cams()[0]
    pose = phone_truth()
    mapx, mapy = plane_maps(cam, pose, DEFAULT_SIZE)
    uv, _ = cam.project(pose.corners(DEFAULT_SIZE))
    # model corner 0 is (-L/2, +S/2): the grid's top-left cell, half a cell inside
    assert np.linalg.norm([mapx[0, 0], mapy[0, 0]] - uv[0]) < 3.0
    assert np.linalg.norm([mapx[0, -1], mapy[0, -1]] - uv[1]) < 3.0
    assert np.linalg.norm([mapx[-1, -1], mapy[-1, -1]] - uv[2]) < 3.0
    assert np.linalg.norm([mapx[-1, 0], mapy[-1, 0]] - uv[3]) < 3.0
    assert plane_points(pose, DEFAULT_SIZE).shape == (W * H, 3)


def test_plane_maps_none_behind_the_camera():
    cam = head_cams()[0]
    p = phone_truth()
    behind = Pose(p.R, -p.t)
    assert plane_maps(cam, behind, DEFAULT_SIZE) is None


def test_pull_with_offset_and_scale():
    img = np.tile(np.arange(200, dtype=np.float32), (100, 1))       # value = x
    mapx = np.array([[50.0, 120.0]], np.float32)
    mapy = np.array([[40.0, 60.0]], np.float32)
    win = img[20:90, 30:180]
    v, ok = pull(win, mapx, mapy, 30, 20)
    assert ok.all() and np.allclose(v, [[50, 120]], atol=1e-3)
    half = cv2.resize(win, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    v, ok = pull(half, mapx, mapy, 30, 20, 0.5)
    assert ok.all() and np.allclose(v, [[50, 120]], atol=0.6)
    v, ok = pull(win, np.array([[10.0]], np.float32), np.array([[50.0]], np.float32), 30, 20)
    assert not ok.any()                                             # left of the window


def test_plane_score_finds_the_blob_at_its_cell_in_both_cameras():
    pose = phone_truth()
    at = (0.03, -0.01)
    i, j = _cell_of(at, pose)
    for cam in head_cams():
        img = _render_blob(cam, pose, at, 0.006)
        for max_side in (2000, 120):                                # full size, and a downscaled window
            got = plane_score(lambda w, s: w if s == 1.0 else cv2.resize(w, None, fx=s, fy=s,
                                                                           interpolation=cv2.INTER_AREA),
                              img, cam, pose, DEFAULT_SIZE, max_side=max_side)
            assert got is not None
            score, valid = got
            assert valid.all()
            assert score[i, j] < 0.3, (cam.name, max_side, score[i, j])
            assert score[5, 5] > 0.9 and score[H - 5, W - 5] > 0.9


def test_fuse_modes_and_missing_cameras():
    a = np.array([[0.2, 1.0, 0.5]], np.float32)
    b = np.array([[0.8, 0.0, 0.9]], np.float32)
    va = np.array([[True, True, False]])
    vb = np.array([[True, True, True]])
    m, v = fuse([(a, va), (b, vb)], 'mean')
    assert np.allclose(m, [[0.5, 0.5, 0.9]]) and v.all()
    m, _ = fuse([(a, va), (b, vb)], 'min')
    assert np.allclose(m, [[0.2, 0.0, 0.9]])
    m, _ = fuse([(a, va), (b, vb)], 'max')
    assert np.allclose(m, [[0.8, 1.0, 0.9]])
    m, v = fuse([(a, np.zeros_like(va))], 'mean')
    assert np.allclose(m, 1.0) and not v.any()                       # nothing seen: draw


RECT = (0.146, 0.070)                                                # m, about 0.7 mm a cell


def test_holes_cleanup_band_area_and_edge_thumb():
    p = MaskParams(band=4.0, min_area=40.0, grow=0.0, feather=0.0)
    holes = np.zeros((H, W), bool)
    holes[1:3, 50:120] = True                                        # a thin rim along the +y edge: band only
    holes[40:42, 100:102] = True                                     # a speck inside (< 40 mm^2)
    holes[60:96, 20:40] = True                                       # a thumb from the -y edge reaching inside
    a = holes_to_alpha(holes, RECT, p)
    assert (a[1:3, 50:120] == 1).all()
    assert (a[40:42, 100:102] == 1).all()
    assert (a[60:96, 20:40] == 0).all()                              # its band part kept too
    assert a[30, 150] == 1


def test_a_rim_touching_a_thumb_is_not_kept_along_the_whole_edge():
    p = MaskParams(band=4.0, min_area=40.0, grow=0.0, feather=0.0)
    holes = np.zeros((H, W), bool)
    holes[60:96, 20:40] = True                                       # thumb from the -y edge
    holes[92:96, 20:200] = True                                      # a false rim along that edge, touching it
    a = holes_to_alpha(holes, RECT, p)
    assert (a[60:90, 20:40] == 0).all() and (a[93:96, 25:35] == 0).all()
    assert (a[92:96, 80:200] == 1).all()


def test_holes_grow_and_feather():
    holes = np.zeros((H, W), bool)
    holes[40:56, 90:110] = True
    a = holes_to_alpha(holes, RECT, MaskParams(band=0.0, min_area=0.0, grow=2.0, feather=1.0))
    assert a[48, 100] < 0.05
    assert a[48, 88] < 0.5                                           # grown by about 3 cells
    assert a[48, 130] > 0.99 and 0.0 <= a.min() and a.max() <= 1.0


def test_finger_mask_smooths_and_resets():
    fm = FingerMask(MaskParams(band=0.0, min_area=0.0, grow=0.0, feather=0.0, ema=0.5, thresh=0.5))
    ok = np.ones((H, W), bool)
    clear = np.ones((H, W), np.float32)
    covered = clear.copy()
    covered[40:60, 90:120] = 0.0
    assert fm.update(0, clear, ok, RECT).min() == 1.0
    a = fm.update(33_000_000, covered, ok, RECT)
    assert a[50, 100] == 1.0                                         # 0.5 * 0 + 0.5 * 1 is not below 0.5
    a = fm.update(66_000_000, covered, ok, RECT)
    assert a[50, 100] == 0.0                                         # 0.25: covered now
    a = fm.update(1_000_000_000, clear, ok, RECT)                    # after a gap: starts afresh
    assert a.min() == 1.0
    a = fm.update(1_033_000_000, covered, np.zeros_like(ok), RECT)   # unseen cells draw
    assert a.min() == 1.0


def _grid_with_hole(rows, cols):
    a = np.ones((H, W), np.float32)
    a[rows, cols] = 0.0
    return a


def test_picture_alpha_orientation():
    top = _grid_with_hole(slice(40, 56), slice(W - 20, W))         # at the +x end (the island's)
    plus_y = _grid_with_hole(slice(0, 12), slice(94, 114))         # at the +y side, middle
    hw = (1040, 480)
    # portrait: picture up = +x, right = -y
    a = picture_alpha(top, RECT, hw, landscape=False)
    assert a[:60].min() < 0.5 and a[-300:].min() == 1.0
    a = picture_alpha(plus_y, RECT, hw, landscape=False)
    assert a[:, :40].min() < 0.5 and a[:, -200:].min() == 1.0
    # landscape, up = +y: right = +x
    hw_l = (480, 1040)
    a = picture_alpha(top, RECT, hw_l, landscape=True, up_plus_y=True)
    assert a[:, -60:].min() < 0.5 and a[:, :300].min() == 1.0
    a = picture_alpha(plus_y, RECT, hw_l, landscape=True, up_plus_y=True)
    assert a[:40].min() < 0.5 and a[-200:].min() == 1.0
    # landscape, up = -y: right = -x
    a = picture_alpha(top, RECT, hw_l, landscape=True, up_plus_y=False)
    assert a[:, :60].min() < 0.5 and a[:, -300:].min() == 1.0


def test_picture_alpha_offset_moves_the_hole():
    mid = _grid_with_hole(slice(40, 56), slice(96, 112))             # the centre
    hw = (1040, 480)
    rows0 = np.nonzero(picture_alpha(mid, RECT, hw, False).min(axis=1) < 0.5)[0]
    rows1 = np.nonzero(picture_alpha(mid, RECT, hw, False, offset_x_m=0.01).min(axis=1) < 0.5)[0]
    # the picture's centre moved 10 mm towards +x (up): the hole is drawn 10 mm lower in it
    px_per_m = hw[1] / 0.0729
    assert abs((rows1.mean() - rows0.mean()) - 0.01 * px_per_m) < 6


def test_up_plus_y_follows_the_world():
    M = np.eye(4)
    assert up_plus_y(M)
    M[:3, :3] = np.diag([1.0, -1.0, -1.0])
    assert not up_plus_y(M)


def test_apply_alpha_inside_the_bezel():
    rgba = np.full((20, 10, 4), 200, np.uint8)
    a = np.ones((16, 6), np.float32)
    a[5, 3] = 0.0
    out = apply_alpha(rgba, a, (2, 2))
    assert out[7, 5, 3] == 0 and out[0, 0, 3] == 200 and out[7, 5, 0] == 200
    assert rgba[7, 5, 3] == 200                                      # a copy


def test_shadow_on_plane():
    pose = Pose(np.eye(3), np.zeros(3))                              # screen in z = 0, normal +z
    above = np.array([0.0, 0.0, 0.3])
    s = shadow_on_plane(pose, 0.01, above)
    assert np.allclose(s, 0.0, atol=1e-9)                            # straight above: no shift
    s = shadow_on_plane(pose, 0.01, np.array([0.03, 0.0, 0.3]))
    assert np.isclose(s[0], -0.03 * 0.01 / 0.29) and abs(s[2]) < 1e-12
    assert shadow_on_plane(pose, 0.01, np.array([0.0, 0.0, -0.3])) is None


def test_finger_cutout_compute_and_thread():
    cams = {c.name: c for c in head_cams()}
    pose = phone_truth()
    at = (-0.02, 0.0)
    frames = {k: CameraFrame(k, (_render_blob(c, pose, at, 0.008) * 255).astype(np.uint8), 5, c, np.eye(4))
              for k, c in cams.items()}
    fs = FrameSet(5, frames)
    fns = {k: (lambda w, s: (w.astype(np.float32) / 255.0) if s == 1.0 else
               cv2.resize(w, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
           for k in cams}
    fc = FingerCutout(None, cams, MaskParams(band=1.0, min_area=10.0, grow=0.0, feather=0.0), prob_fns=fns,
                      max_side=4000, kind='window')
    cut = fc.compute(fs, pose, DEFAULT_SIZE)
    i, j = _cell_of(at, pose)
    assert cut is not None and cut.alpha[i, j] == 0.0 and cut.alpha[5, 5] == 1.0
    fc.start()
    try:
        fc.submit(fs, pose, DEFAULT_SIZE)
        for _ in range(200):
            if fc.latest() is not None and fc.version >= 1:
                break
            import time
            time.sleep(0.01)
        assert fc.latest() is not None and fc.latest().alpha[i, j] == 0.0
    finally:
        fc.close()


def test_cut_turns_with_the_drawn_pose():
    a = np.ones((H, W), np.float32)
    a[10, 20] = 0.0
    world = np.eye(4)
    cut = Cut(0, a, RECT, 1.0, world=world)
    assert cut.alpha_for(world)[10, 20] == 0.0
    turned = np.diag([-1.0, -1.0, 1.0, 1.0])                         # 180 degrees about the normal
    assert cut.alpha_for(turned)[H - 11, W - 21] == 0.0
    assert Cut(0, a, RECT, 1.0).alpha_for(turned)[10, 20] == 0.0     # no world: as it is


def test_finger_mask_drops_a_cut_out_too_large_for_fingers():
    fm = FingerMask(MaskParams(band=0.0, min_area=0.0, grow=0.0, feather=0.0, ema=1.0, max_hole=0.35))
    ok = np.ones((H, W), bool)
    s = np.ones((H, W), np.float32)
    s[:, :W // 2] = 0.0                                              # half the rectangle "covered"
    assert fm.update(0, s, ok, RECT).min() == 1.0
    s = np.ones((H, W), np.float32)
    s[:, :W // 4] = 0.0
    assert fm.update(1, s, ok, RECT)[:, :W // 4].max() == 0.0


def test_grid_score_warps_the_view_onto_the_grid():
    cam = head_cams()[1]
    pose = phone_truth()
    at = (0.02, 0.01)
    img = (_render_blob(cam, pose, at, 0.006) * 200).astype(np.uint8)
    got = grid_score(lambda crop: crop.astype(np.float32) / 200.0, img, cam, pose, DEFAULT_SIZE)
    assert got is not None
    score, valid = got
    i, j = _cell_of(at, pose)
    assert valid.all() and score.shape == (H, W)
    assert score[i, j] < 0.2 and score[5, 5] > 0.9


def test_finger_cutout_grid_kind():
    cams = {c.name: c for c in head_cams()}
    pose = phone_truth()
    at = (-0.03, -0.005)
    frames = {k: CameraFrame(k, (_render_blob(c, pose, at, 0.008) * 255).astype(np.uint8), 5, c, np.eye(4))
              for k, c in cams.items()}
    fns = {k: (lambda crop: crop.astype(np.float32) / 255.0) for k in cams}
    fc = FingerCutout(None, cams, MaskParams(band=1.0, min_area=10.0, grow=0.0, feather=0.0), prob_fns=fns,
                      kind='grid')
    cut = fc.compute(FrameSet(5, frames), pose, DEFAULT_SIZE)
    i, j = _cell_of(at, pose)
    assert cut is not None and cut.alpha[i, j] == 0.0 and cut.alpha[5, 5] == 1.0
    fc.close()


def test_plane_maps_on_a_lattice_match_the_exact_projection():
    for cam in head_cams():
        for pose in (phone_truth(), Pose(phone_truth().R, phone_truth().t * 0.6, scale=0.9)):
            ex = plane_maps(cam, pose, DEFAULT_SIZE, step=1)
            ap = plane_maps(cam, pose, DEFAULT_SIZE, step=8)
            err = np.hypot(ex[0] - ap[0], ex[1] - ap[1])
            assert err.max() < 0.05, err.max()                       # px


def test_strips_along_an_edge_are_dropped_fingers_kept():
    p = MaskParams(band=4.0, min_area=40.0, grow=0.0, feather=0.0)
    holes = np.zeros((H, W), bool)
    holes[0:15, 30:200] = True                                       # 9 mm deep, 110 mm long along the +y edge
    holes[50:96, 100:122] = True                                     # a finger from the -y edge, 30 mm deep
    holes[80:96, 10:30] = True                                       # a fingertip just in: 10 mm deep, 13 mm wide
    a = holes_to_alpha(holes, RECT, p)
    assert (a[0:15, 30:200] == 1).all()
    assert (a[50:96, 100:122] == 0).all()
    assert (a[85:96, 12:28] == 0).all()

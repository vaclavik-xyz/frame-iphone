import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from phone_stats import closest_point, sides_m  # noqa: E402
from screen_survey import patches  # noqa: E402

from fip.camera import Camera


def test_closest_point_meeting_skew_parallel_behind():
    X = np.array([0.1, 0.0, -0.5])
    o1, o2 = np.array([-0.03, 0, 0]), np.array([0.03, 0, 0])
    d1 = (X - o1) / np.linalg.norm(X - o1)
    d2 = (X - o2) / np.linalg.norm(X - o2)
    p, miss = closest_point(o1, d1, o2, d2)
    np.testing.assert_allclose(p, X, atol=1e-9)
    assert miss < 1e-9
    # lift the second ray 5 mm along y: they miss by 5 mm
    p, miss = closest_point(o1, d1, o2 + [0, 0.005, 0], d2)
    assert abs(miss - 0.005) < 1e-9
    assert closest_point(o1, d1, o2, d1)[0] is None                     # parallel
    assert closest_point(o1, -d1, o2, -d2)[0] is None                   # meet behind both


def test_sides_m_recovers_a_rectangle():
    w, h = 640, 480
    cam = Camera('c', w, h, 300.0, 300.0, 319.5, 239.5, [0, 0, 0, 0], np.eye(4))
    # a 160 x 80 mm rectangle facing the camera 0.5 m ahead (camera +z)
    c = np.array([[-0.08, -0.04, 0.5], [0.08, -0.04, 0.5], [0.08, 0.04, 0.5], [-0.08, 0.04, 0.5]])
    uv = cam.project_cam(c)
    img = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(img, np.round(uv).astype(np.int32), 250)
    ps, _ = patches(img, np.full_like(img, 255))
    assert len(ps) == 1
    long_m, short_m = sides_m(cam, ps[0], np.array([0.0, 0.0, 0.5]))
    assert abs(long_m - 0.16) < 0.004 and abs(short_m - 0.08) < 0.004

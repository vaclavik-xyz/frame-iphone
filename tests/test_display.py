import numpy as np

from fip.display import overlay_matrix, overlay_width
from fip.geom import rodrigues


def phone(R, p=(0.0, 1.2, -0.4)):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


def test_portrait_upright_phone_facing_the_viewer():
    # phone held upright in front of a viewer looking along -z: island up (+x = world up),
    # screen facing the viewer (+z = world +z)
    R = np.stack([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]], axis=1)   # columns x, y, z
    M = overlay_matrix(phone(R), landscape=False)
    np.testing.assert_allclose(M[:3, 1], [0, 1, 0], atol=1e-12)      # picture up = world up
    np.testing.assert_allclose(M[:3, 0], [1, 0, 0], atol=1e-12)      # picture right = viewer's right
    np.testing.assert_allclose(M[:3, 2], [0, 0, 1], atol=1e-12)
    assert abs(np.linalg.det(M[:3, :3]) - 1) < 1e-12
    np.testing.assert_allclose(M[:3, 3], [0, 1.2, -0.399], atol=1e-12)
    assert overlay_width(False) < overlay_width(True)


def test_landscape_picks_the_side_that_is_up():
    base = np.stack([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]], axis=1)
    for turn in (np.pi / 2, -np.pi / 2):          # phone turned on its side either way
        R = rodrigues([0, 0, turn]) @ base
        M = overlay_matrix(phone(R), landscape=True)
        assert M[1, 1] > 0.99                     # picture up is world up either way
        np.testing.assert_allclose(M[:3, 0], [1, 0, 0], atol=1e-9)
        assert abs(np.linalg.det(M[:3, :3]) - 1) < 1e-9


def test_anchored_offset():
    from fip.display import SCREEN_M, anchored_offset
    # detected 145 mm long, island 5.4 mm below its top, island 4.9 mm below the display's
    # top: the display's top is 0.5 mm inside the detected one, its centre 79.2 mm lower
    off = anchored_offset(0.145, 5.4, 4.9)
    assert abs(off - (0.0725 - 0.0005 - SCREEN_M[0] / 2)) < 1e-9
    assert abs(anchored_offset(0.145, None, 4.9) - (0.0725 - SCREEN_M[0] / 2)) < 1e-9

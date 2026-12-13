import json

import numpy as np

from fip.geom import rodrigues
from fip.overlay_error import Truth, corner_error_mm, top_correct
from fip.pose import DEFAULT_SIZE


def _world(p=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0)):
    M = np.eye(4)
    M[:3, :3] = rodrigues(w)
    M[:3, 3] = p
    return M


def _label(t_s, p=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), scale=1.0, vis=None):
    return {
        't_ns': int(round(t_s * 1e9)),
        'world': _world(p, w).tolist(),
        'scale': scale,
        'vis': {'slam_left': 'in', 'slam_right': 'in'} if vis is None else vis,
    }


def test_pose_interpolates_within_the_gap():
    truth = Truth([_label(0.0, (0.0, 0.0, 0.0)), _label(0.1, (0.01, 0.0, 0.0))])
    P = truth.pose(50_000_000)
    assert P is not None
    np.testing.assert_allclose(P[:3, 3], [0.005, 0.0, 0.0], atol=1e-9)
    # exact label time returns the label's own pose
    P0 = truth.pose(0)
    assert P0 is not None
    np.testing.assert_allclose(P0[:3, 3], [0.0, 0.0, 0.0], atol=1e-9)


def test_no_truth_across_a_long_gap():
    truth = Truth([_label(0.0), _label(0.3)])
    assert truth.pose(150_000_000) is None
    assert truth.in_view(150_000_000) is None
    assert truth.known_out(150_000_000) is False
    assert truth.speed(150_000_000) is None


def test_in_view_and_known_out():
    truth = Truth([
        _label(0.0, vis={'slam_left': 'in', 'slam_right': 'out'}),
        _label(1.0, vis={'slam_left': 'out', 'slam_right': 'out'}),
        _label(2.0, vis={'slam_left': 'partial', 'slam_right': 'out'}),
    ])
    assert truth.in_view(0) is True
    assert truth.known_out(0) is False

    assert truth.in_view(1_000_000_000) is False
    assert truth.known_out(1_000_000_000) is True

    assert truth.in_view(2_000_000_000) is False
    assert truth.known_out(2_000_000_000) is False


def test_corner_error_of_a_shift():
    T = _world((0.1, 1.2, -0.4), (0.1, -0.2, 0.3))
    D = T.copy()
    D[0, 3] += 0.003
    assert abs(corner_error_mm(D, T, DEFAULT_SIZE) - 3.0) < 1e-6


def test_corner_error_ignores_the_flip():
    T = _world((0.1, 1.2, -0.4), (0.2, 0.3, -0.1))
    D = T @ np.diag([-1.0, -1.0, 1.0, 1.0])
    assert corner_error_mm(D, T, DEFAULT_SIZE) < 1e-6
    assert top_correct(D, T) is False
    assert top_correct(T, T) is True


def test_speed():
    truth = Truth([_label(0.0, (0.0, 0.0, 0.0)), _label(0.1, (0.02, 0.0, 0.0))])
    v = truth.speed(50_000_000)
    assert v is not None
    assert abs(v - 0.2) < 1e-9


def test_from_jsonl_and_scale(tmp_path):
    p = tmp_path / 'labels.jsonl'
    rows = [_label(0.1, (0.02, 0.0, 0.0), scale=0.92), _label(0.0, (0.0, 0.0, 0.0), scale=0.88),
            _label(0.2, (0.04, 0.0, 0.0), scale=0.90)]
    p.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    truth = Truth.from_jsonl(str(p))
    assert abs(truth.scale - 0.90) < 1e-9
    assert np.allclose(truth.size, (DEFAULT_SIZE[0] * 0.90, DEFAULT_SIZE[1] * 0.90))
    # unsorted input is sorted by t_ns
    P = truth.pose(50_000_000)
    assert P is not None
    np.testing.assert_allclose(P[:3, 3], [0.01, 0.0, 0.0], atol=1e-9)

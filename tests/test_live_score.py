from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from live_score import score_live, truth_from_results  # noqa: E402

from fip.bench import BenchParams
from fip.live import _arg_parser, pose_log_line, render_log_line
from fip.pose import DEFAULT_SIZE


def _world(x: float = 0.0, y: float = 1.2, z: float = -0.4) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = [x, y, z]
    return M


def test_truth_from_results_skips_unposed():
    results = [
        {'t_ns': 0, 't_done_ns': 30_000_000, 'world': _world(0.0).tolist(), 'kind': 'stereo', 'step_ms': 20.0},
        {'t_ns': 50_000_000, 't_done_ns': 80_000_000, 'world': None, 'kind': 'none', 'step_ms': 15.0},
        {'t_ns': 100_000_000, 't_done_ns': 130_000_000, 'world': _world(0.02).tolist(), 'kind': 'stereo', 'step_ms': 20.0},
        {'t_ns': 250_000_000, 't_done_ns': 280_000_000, 'world': None, 'kind': 'none', 'step_ms': 15.0},
        {'t_ns': 400_000_000, 't_done_ns': 430_000_000, 'world': _world(0.08).tolist(), 'kind': 'stereo', 'step_ms': 20.0},
    ]
    truth = truth_from_results(results, truth_gap=0.15, scale=0.9)

    assert abs(truth.scale - 0.9) < 1e-9
    assert np.allclose(truth.size, (DEFAULT_SIZE[0] * 0.9, DEFAULT_SIZE[1] * 0.9))

    # Between 0 and 100 ms (gap 0.10 s <= 0.15 s): interpolated cleanly despite the unposed result at 50 ms.
    p_mid = truth.pose(50_000_000)
    assert p_mid is not None
    np.testing.assert_allclose(p_mid[:3, 3], [0.01, 1.2, -0.4], atol=1e-9)
    assert truth.in_view(50_000_000) is True
    assert truth.known_out(50_000_000) is False

    # Between 100 ms and 400 ms (gap 0.30 s > 0.15 s): no truth.
    assert truth.pose(250_000_000) is None
    assert truth.in_view(250_000_000) is None


def test_live_score_matches_a_known_lag():
    speed = 0.5                                    # m/s along x
    lag_s = 0.040                                  # 40 ms late -> 20 mm error

    # Posed tracker results every 40 ms from 0.0 s to 2.0 s.
    results = []
    for i in range(51):
        t_s = i * 0.04
        t_ns = int(round(t_s * 1e9))
        results.append({
            't_ns': t_ns,
            't_done_ns': t_ns + 35_000_000,
            'world': _world(speed * t_s).tolist(),
            'kind': 'stereo',
            'step_ms': 25.0,
        })

    # Render ticks at 90 Hz drawing the pose 40 ms late.
    renders = []
    k = 0
    while True:
        t_s = k / 90.0
        if t_s > 2.0:
            break
        t_ns = int(round(t_s * 1e9))
        drawn = _world(speed * (t_s - lag_s))
        renders.append({
            't_ns': t_ns,
            'shown': True,
            'drawn': drawn.tolist(),
            'overlay': drawn.tolist(),
        })
        k += 1

    params = BenchParams(display_ms=0.0, miss_mm=4.0)
    m = score_live(results, renders, params)

    assert m['ticks_in_view'] > 100
    assert m['known_out_ticks'] == 0
    assert m['false_ticks'] == 0
    assert abs(m['err_mm']['median'] - 20.0) < 0.5
    assert abs(m['err_moving_mm']['median'] - 20.0) < 0.5
    assert m['miss_rate'] == 100.0
    assert m['results'] == len(results)
    assert m['posed'] == len(results)
    assert abs(m['step_ms']['median'] - 25.0) < 1e-6
    assert abs(m['latency_ms']['median'] - 35.0) < 1e-6


def test_live_score_ignores_ticks_outside_truth():
    # Posed results only in [1.0, 1.5] s, none before 1.0 s.
    W = _world(0.1, 1.2, -0.4)
    results = [
        {'t_ns': int(round(t * 1e9)), 't_done_ns': int(round((t + 0.03) * 1e9)),
         'world': W.tolist(), 'kind': 'stereo', 'step_ms': 20.0}
        for t in [1.0 + i * 0.05 for i in range(11)]
    ]
    # Render ticks start at 0.8 s (hidden before 1.0 s, shown and exact on [1.0, 1.5] s).
    # Note 0.90 s is within truth_gap (0.15 s) of 1.0 s, but truth.pose(0.90 s) is None:
    # it must not count as a miss.
    renders = []
    for i in range(100):
        t_s = 0.8 + i * 0.01
        shown = 1.0 <= t_s <= 1.5
        renders.append({
            't_ns': int(round(t_s * 1e9)),
            'shown': shown,
            'drawn': W.tolist() if shown else None,
            'overlay': W.tolist() if shown else None,
        })

    m = score_live(results, renders, BenchParams(display_ms=0.0, miss_mm=4.0))
    assert m['ticks_in_view'] > 0
    assert m['misses'] == 0
    assert m['miss_rate'] == 0.0
    assert m['unshown_without_truth'] == 0


def test_live_log_format_and_cli_options():
    W = _world(0.1, 1.2, -0.4)
    O = _world(0.12, 1.2, -0.4)

    posed = json.loads(pose_log_line(100, 130, W, 'stereo', 22.5))
    assert set(posed.keys()) == {'t_ns', 't_done_ns', 'world', 'kind', 'step_ms'}
    assert posed['t_ns'] == 100
    assert posed['t_done_ns'] == 130
    assert posed['kind'] == 'stereo'
    assert posed['step_ms'] == 22.5
    np.testing.assert_allclose(posed['world'], W)

    unposed = json.loads(pose_log_line(200, 220, None, 'none', 14.0))
    assert unposed['world'] is None
    assert unposed['kind'] == 'none'

    shown = json.loads(render_log_line(150, True, W, O))
    assert set(shown.keys()) == {'t_ns', 'shown', 'drawn', 'overlay'}
    assert shown['t_ns'] == 150
    assert shown['shown'] is True
    np.testing.assert_allclose(shown['drawn'], W)
    np.testing.assert_allclose(shown['overlay'], O)

    hidden = json.loads(render_log_line(160, False, W, None))
    assert hidden['shown'] is False
    np.testing.assert_allclose(hidden['drawn'], W)
    assert hidden['overlay'] is None

    args = _arg_parser().parse_args(['--pose-log', 'p.jsonl', '--render-log', 'r.jsonl'])
    assert args.pose_log == 'p.jsonl'
    assert args.render_log == 'r.jsonl'


def test_live_score_cli_roundtrip(tmp_path):
    speed = 0.5
    lag_s = 0.04
    poses_path = tmp_path / 'poses.jsonl'
    render_path = tmp_path / 'render.jsonl'

    pose_lines = []
    for i in range(41):
        t_s = i * 0.04
        t_ns = int(round(t_s * 1e9))
        pose_lines.append(pose_log_line(t_ns, t_ns + 30_000_000, _world(speed * t_s), 'stereo', 20.0))
    poses_path.write_text('\n'.join(pose_lines) + '\n')

    render_lines = []
    for k in range(145):
        t_s = k / 90.0
        t_ns = int(round(t_s * 1e9))
        M = _world(speed * (t_s - lag_s))
        render_lines.append(render_log_line(t_ns, True, M, M))
    render_path.write_text('\n'.join(render_lines) + '\n')

    tool = os.path.join(os.path.dirname(__file__), '..', 'tools', 'live_score.py')
    proc = subprocess.run(
        [sys.executable, tool, str(poses_path), str(render_path), '--display-ms', '0', '--miss-mm', '4'],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.lower()
    assert 'latency' in out and 'detection' in out
    assert 'miss' in out
    assert '20.0' in out


def test_live_score_cli_empty_and_out_json(tmp_path):
    poses_path = tmp_path / 'poses.jsonl'
    render_path = tmp_path / 'render.jsonl'
    out_path = tmp_path / 'metrics.json'

    poses_path.write_text(pose_log_line(100, 120, None, 'none', 15.0) + '\n')
    render_path.write_text(render_log_line(110, False, None, None) + '\n')

    tool = os.path.join(os.path.dirname(__file__), '..', 'tools', 'live_score.py')
    proc = subprocess.run(
        [sys.executable, tool, str(poses_path), str(render_path), '--out', str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'n/a%' not in proc.stdout
    data = json.loads(out_path.read_text())
    assert data['ticks_in_view'] == 0
    assert data['miss_rate'] is None
    assert data['results'] == 1
    assert data['posed'] == 0


from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import bench as bench_cli  # noqa: E402
import bench_compare  # noqa: E402

from fip.bench import BenchParams  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _StubSource:
    def __init__(self, n: int, dt_ms: float = 50.0):
        self._times = [int(round(i * dt_ms * 1e6)) for i in range(n)]
        self.read_indices: list[int] = []

    def __len__(self) -> int:
        return len(self._times)

    def cameras(self) -> dict:
        return {}

    def read(self, i: int):
        self.read_indices.append(i)
        return SimpleNamespace(t_ns=self._times[i], frames={})


class _StubTracker:
    def __init__(self, world: np.ndarray | None = None):
        self.world = np.eye(4) if world is None else world
        self.seen_t: list[int] = []

    def step(self, fs):
        self.seen_t.append(fs.t_ns)
        return SimpleNamespace(t_ns=fs.t_ns, world=self.world.copy(), pose=None, kind='stereo')


def test_parse_overrides():
    got = bench_cli.parse_overrides([
        'tracker.max_rms=0.005',
        'live.lead=0.03',
        'lit=false',
        'net=models/x.onnx',
        'filter.beta=5',
    ])
    assert got == {
        'tracker': {'max_rms': 0.005},
        'live': {'lead': 0.03},
        'lit': False,
        'net': 'models/x.onnx',
        'filter': {'beta': 5},
    }

    got2 = bench_cli.parse_overrides([
        'net=null',
        'display_ms=25',
        'tracker.scale_range=[0.8, 1.2]',
    ])
    assert got2 == {
        'net': None,
        'display_ms': 25,
        'tracker': {'scale_range': [0.8, 1.2]},
    }

    with pytest.raises(ValueError):
        bench_cli.parse_overrides(['missing_equals'])

    with pytest.raises(ValueError):
        bench_cli.parse_overrides(['a.b.c=1'])


def test_build_config_maps_and_validates():
    ov = bench_cli.parse_overrides([
        'tracker.max_rms=0.005',
        'live.lead=0.03',
        'live.hold=0.5',
        'filter_class=oneeuro',
        'filter.beta=5',
        'display_ms=25',
        'step_ms=30',
        'lit=false',
        'net=models/screen.onnx',
    ])
    params, tracker_kw, net, lit, truth_gap = bench_cli.build_config(ov)
    assert params.lead == 0.03
    assert params.hold == 0.5
    assert params.display_ms == 25.0
    assert params.step_ms == 30.0
    assert params.filter == {'beta': 5}
    assert tracker_kw == {'max_rms': 0.005}
    assert net == 'models/screen.onnx'
    assert lit is False
    assert truth_gap == 0.15

    with pytest.raises(ValueError, match='unknown'):
        bench_cli.build_config({'bogus': 1})

    with pytest.raises(ValueError, match='unknown'):
        bench_cli.build_config({'live': {'bogus': 1}})

    with pytest.raises(ValueError, match='unknown'):
        bench_cli.build_config({'tracker': {'not_a_param': 1}})

    with pytest.raises(ValueError, match='unknown'):
        bench_cli.build_config({'filter': {'not_a_param': 1}})


def test_refuses_trained_take():
    manifest = {'trained_on': [{'take': 'a', 'to_set': 299}]}

    with pytest.raises(ValueError, match='a'):
        bench_cli.check_manifest([{'name': 'a', 'from_set': 200}], manifest)

    # Disjoint tail: allowed
    bench_cli.check_manifest([{'name': 'a', 'from_set': 300}], manifest)

    # Whole take trained on: any slice overlaps
    whole_manifest = {'trained_on': [{'take': 'b'}]}
    with pytest.raises(ValueError, match='b'):
        bench_cli.check_manifest([{'name': 'b', 'from_set': 500, 'to_set': 600}], whole_manifest)

    # Path basename also checked even if display name differs
    with pytest.raises(ValueError, match='a'):
        bench_cli.check_manifest(
            [{'name': 'alias', 'path': '/home/steamos/frame-iphone-rec/a', 'from_set': 100}],
            manifest,
        )

    # No manifest: allowed
    bench_cli.check_manifest([{'name': 'a', 'from_set': 0}], None)


def test_repo_takes_and_model_manifest():
    with open(os.path.join(REPO_ROOT, 'bench', 'takes.json')) as f:
        takes = json.load(f)['takes']
    with open(os.path.join(REPO_ROOT, 'models', 'screen.json')) as f:
        manifest = json.load(f)

    assert manifest['model'] == 'screen.onnx'
    assert manifest['version'] == 'v4'
    assert 'after the fact' in manifest['note'].lower()
    assert len(takes) >= 3

    # Benchmark takes must not overlap v4 training data
    bench_cli.check_manifest(takes, manifest)

    # Stepping 1 set into the trained prefix must be refused
    bad_inhand = [{'name': '20261213-161537-inhand-desk', 'from_set': 299}]
    with pytest.raises(ValueError, match='20261213-161537-inhand-desk'):
        bench_cli.check_manifest(bad_inhand, manifest)

    bad_flash = [{'name': '20261213-212306-flash', 'from_set': 1099}]
    with pytest.raises(ValueError, match='20261213-212306-flash'):
        bench_cli.check_manifest(bad_flash, manifest)


def test_set_range_limits_ticks():
    src = _StubSource(100, dt_ms=50.0)
    take = {'name': 'stub', 'from_set': 50, 'to_set': 59}
    params = BenchParams(arrival_ms=10.0, step_ms=20.0)
    tracker = _StubTracker()

    steps, ticks = bench_cli.run_take(src, take, params, lambda _cams: tracker)

    t_lo = 50 * 50_000_000
    t_hi = 59 * 50_000_000
    assert src.read_indices == list(range(50, 60))
    assert steps and all(t_lo <= s.t_capture_ns <= t_hi for s in steps)
    assert ticks[0].t_ns == t_lo
    assert ticks[-1].t_ns <= t_hi
    assert ticks[-1].t_ns >= t_hi - int(round(1e9 / params.render_hz))

    # Subsampling with every=2
    src2 = _StubSource(100, dt_ms=50.0)
    bench_cli.run_take(src2, take, params, lambda _cams: _StubTracker(), every=2)
    assert src2.read_indices == list(range(50, 60, 2))


def test_in_view_ranges_ns():
    src = _StubSource(20, dt_ms=50.0)
    ranges = bench_cli.in_view_ranges_ns(src, {'in_view': [[2, 5], [10, 15]]})
    assert ranges == [(2 * 50_000_000, 5 * 50_000_000), (10 * 50_000_000, 15 * 50_000_000)]


def test_compare_reports_difference(tmp_path):
    a = {
        'params': {'lead': 0.0, 'hold': 0.4},
        'git': '1111111',
        'takes': {
            'take1': {
                'ticks_in_view': 100,
                'shown_fraction': 0.85,
                'misses': 20,
                'miss_rate': 20.0,
                'unshown_without_truth': 3,
                'known_out_ticks': 50,
                'false_ticks': 1,
                'err_mm': {'median': 3.2, 'p90': 6.5, 'p99': 11.0},
                'err_moving_mm': {'median': 5.0, 'p90': 9.0, 'p99': 14.0},
                'top_correct': 1.0,
                'step_ms': {'median': 35.0, 'p90': 42.0},
                'latency_ms': {'median': 48.0, 'p90': 58.0},
                'results': 80,
                'posed': 70,
            }
        },
        'pooled': {
            'ticks_in_view': 100,
            'misses': 20,
            'miss_rate': 20.0,
            'unshown_without_truth': 3,
            'known_out_ticks': 50,
            'false_ticks': 1,
            'false_rate': 2.0,
            'results': 80,
            'posed': 70,
            'score': 40.0,
        },
    }
    b = {
        'params': {'lead': 0.03, 'hold': 0.4},
        'git': '2222222',
        'takes': {
            'take1': {
                'ticks_in_view': 100,
                'shown_fraction': 0.92,
                'misses': 10,
                'miss_rate': 10.0,
                'unshown_without_truth': 1,
                'known_out_ticks': 50,
                'false_ticks': 0,
                'err_mm': {'median': 2.1, 'p90': 4.4, 'p99': 8.0},
                'err_moving_mm': {'median': 3.0, 'p90': 6.0, 'p99': 9.5},
                'top_correct': 1.0,
                'step_ms': {'median': 36.0, 'p90': 43.0},
                'latency_ms': {'median': 49.0, 'p90': 59.0},
                'results': 80,
                'posed': 75,
            }
        },
        'pooled': {
            'ticks_in_view': 100,
            'misses': 10,
            'miss_rate': 10.0,
            'unshown_without_truth': 1,
            'known_out_ticks': 50,
            'false_ticks': 0,
            'false_rate': 0.0,
            'results': 80,
            'posed': 75,
            'score': 10.0,
        },
    }
    fa = tmp_path / 'a.json'
    fb = tmp_path / 'b.json'
    fa.write_text(json.dumps(a))
    fb.write_text(json.dumps(b))

    out = bench_compare.format_compare(a, b, str(fa), str(fb))
    assert 'POOLED' in out
    assert '-30.00' in out
    assert 'take1' in out
    assert '-10.00' in out

    # Also verify CLI invocation end-to-end
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, 'tools', 'bench_compare.py'), str(fa), str(fb)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '-30.00' in proc.stdout


def test_main_end_to_end_writes_json_and_handles_negative(tmp_path, monkeypatch):
    W = np.eye(4)
    W[:3, 3] = [0.0, 1.2, -0.4]

    pos_dir = tmp_path / 'pos_take'
    neg_dir = tmp_path / 'neg_take'
    pos_dir.mkdir()
    neg_dir.mkdir()
    with open(pos_dir / 'labels.jsonl', 'w') as f:
        for i in range(4, 20):
            f.write(json.dumps({
                'i': i,
                't_ns': i * 50_000_000,
                'scale': 1.0,
                'world': W.tolist(),
                'vis': {'slam_left': 'in', 'slam_right': 'in'},
            }) + '\n')

    takes_file = tmp_path / 'takes.json'
    takes_file.write_text(json.dumps({
        'takes': [
            {'name': 'pos_take', 'path': str(pos_dir), 'role': 'positive', 'top_reliable': False},
            {'name': 'neg_take', 'path': str(neg_dir), 'role': 'negative'},
        ]
    }))
    out_file = tmp_path / 'out' / 'results.json'

    monkeypatch.setattr(bench_cli, 'RecordingSource', lambda _path: _StubSource(20, dt_ms=50.0))
    monkeypatch.setattr(bench_cli, 'PhoneTracker', lambda cams, net=None, lit=True, **kw: _StubTracker(W))

    res = bench_cli.main([
        '--takes', str(takes_file),
        '--step-ms', '15',
        '--set', 'live.lead=0.02',
        '--out', str(out_file),
    ])

    assert out_file.exists()
    loaded = json.loads(out_file.read_text())
    assert set(loaded) >= {'params', 'takes', 'pooled', 'git', 'host', 'started'}
    assert loaded['params']['lead'] == 0.02
    assert loaded['params']['step_ms'] == 15.0
    assert loaded['takes']['pos_take']['top_correct'] is None
    assert loaded['takes']['pos_take']['misses'] == 0
    assert abs(loaded['takes']['pos_take']['set_hz'] - 20.0) < 1e-6
    # First 3 render ticks (t < 25 ms arrival+step) occur before the first tracker result finishes.
    assert loaded['takes']['neg_take']['known_out_ticks'] == 86
    assert loaded['takes']['neg_take']['false_ticks'] == 83
    assert loaded['pooled']['score'] == res['pooled']['score']


def test_main_refuses_overlapping_model_manifest(tmp_path):
    model = tmp_path / 'custom.onnx'
    model.write_bytes(b'')
    manifest = tmp_path / 'custom.json'
    manifest.write_text(json.dumps({
        'model': 'custom.onnx',
        'trained_on': [{'take': 'overlap_take', 'to_set': 100}],
    }))
    takes_file = tmp_path / 'takes.json'
    takes_file.write_text(json.dumps({
        'takes': [{'name': 'overlap_take', 'path': '/nonexistent/overlap_take', 'role': 'positive', 'from_set': 50}]
    }))

    with pytest.raises(ValueError, match='overlap_take'):
        bench_cli.main(['--takes', str(takes_file), '--set', f'net={model}'])



def test_filter_class_selects_the_filter_and_its_parameters():
    params, *_ = bench_cli.build_config(bench_cli.parse_overrides(['filter.gate_v=2']))
    assert params.filter_class == 'kalman' and params.filter == {'gate_v': 2}   # live's default
    params, *_ = bench_cli.build_config(bench_cli.parse_overrides(['filter_class=oneeuro', 'filter.beta=5']))
    assert params.filter_class == 'oneeuro'
    with pytest.raises(ValueError):          # a One Euro parameter on the Kalman filter
        bench_cli.build_config(bench_cli.parse_overrides(['filter.beta=5']))
    with pytest.raises(ValueError):
        bench_cli.build_config(bench_cli.parse_overrides(['filter_class=nope']))

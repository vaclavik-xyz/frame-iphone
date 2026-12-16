import json

import numpy as np

from fip.geom import rodrigues
from tools import filter_sim


def _noisy_still_phone(path, n=300, rot_noise_deg=2.0, seed=0):
    rng = np.random.default_rng(seed)
    with open(path, 'w') as f:
        for i in range(n):
            t = 10.0 + i / 30
            M = np.eye(4)
            M[:3, :3] = rodrigues(np.radians(rot_noise_deg) * rng.normal(size=3))
            M[:3, 3] = [0.0, 1.2, -0.4] + rng.normal(0, 0.001, 3)
            f.write(json.dumps({'t_ns': int(t * 1e9), 't_done_ns': int((t + 0.04) * 1e9),
                                'world': M.tolist(), 'kind': 'stereo', 'step_ms': 20}) + '\n')


def test_prediction_turns_pose_noise_into_shake(tmp_path):
    # A still phone: extrapolating with velocities estimated from noise moves the overlay.
    p = tmp_path / 'poses.jsonl'
    _noisy_still_phone(p)
    res = filter_sim.load(str(p))
    predicting = filter_sim.simulate(res, {})
    held = filter_sim.simulate(res, {'max_ahead': 0.0})
    assert held['ticks'] > 500
    assert held['shake_p90'] < 0.7 * predicting['shake_p90']
    assert held['err_med'] < predicting['err_med']


def test_live_filter_option_reaches_the_pose_filter():
    from fip.live import _arg_parser, _filter_kv
    a = _arg_parser().parse_args(['--filter', 'd_cutoff=0.7', '--filter', 'rot_beta=1'])
    assert dict(_filter_kv(kv) for kv in a.filter) == {'d_cutoff': 0.7, 'rot_beta': 1.0}


def test_kalman_class_gets_each_pose_with_its_kind(tmp_path, monkeypatch):
    from fip import filter as fil
    p = tmp_path / 'poses.jsonl'
    _noisy_still_phone(p, n=60)
    rows = [json.loads(line) for line in open(p)]
    for i, r in enumerate(rows):
        r['kind'] = 'mono' if i % 2 else 'stereo'
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    seen = []
    orig = fil.KalmanPoseFilter.update
    monkeypatch.setattr(fil.KalmanPoseFilter, 'update',
                        lambda self, t, M, kind='stereo': seen.append(kind) or orig(self, t, M, kind=kind))
    m = filter_sim.simulate(filter_sim.load(str(p)), {'gate_v': 2}, filter_class='kalman')
    assert m['ticks'] > 0
    assert seen == ['mono' if i % 2 else 'stereo' for i in range(len(seen))] and len(seen) >= 59


def test_kalman_on_a_still_phone_shakes_less_than_the_one_euro_default(tmp_path):
    p = tmp_path / 'poses.jsonl'
    _noisy_still_phone(p)
    res = filter_sim.load(str(p))
    assert (filter_sim.simulate(res, {}, filter_class='kalman')['shake_p90']
            < 0.5 * filter_sim.simulate(res, {})['shake_p90'])


def test_live_filter_class_option():
    from fip.live import _arg_parser
    assert _arg_parser().parse_args([]).filter_class == 'kalman'
    assert _arg_parser().parse_args(['--filter-class', 'kalman']).filter_class == 'kalman'


def test_live_hybrid_options_parse_as_json_values():
    """fip.live --hybrid passes HybridScreenNet options (dark mode) the way tools/bench.py does."""
    from fip.corner_net import HybridScreenNet
    from fip.live import _arg_parser, _hybrid_kv
    a = _arg_parser().parse_args(['--hybrid', 'blob_corners=true', '--hybrid', 'corners_when_unlit=true'])
    kw = dict(_hybrid_kv(kv) for kv in a.hybrid)
    assert kw == {'blob_corners': True, 'corners_when_unlit': True}
    import inspect
    assert set(kw) <= set(inspect.signature(HybridScreenNet).parameters)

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

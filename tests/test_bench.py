from types import SimpleNamespace

import numpy as np

from fip.bench import BenchParams, pool, score_take, simulate
from fip.overlay_error import Truth


def _world(x=0.0, y=1.2, z=-0.4):
    M = np.eye(4)
    M[:3, 3] = [x, y, z]
    return M


def _label(t_s, world, vis=None, scale=1.0):
    return {
        't_ns': int(round(t_s * 1e9)),
        'world': world.tolist(),
        'scale': scale,
        'vis': {'slam_left': 'in', 'slam_right': 'in'} if vis is None else vis,
    }


def _sets(times_s):
    return [SimpleNamespace(t_ns=int(round(t * 1e9))) for t in times_s]


class _StubTracker:
    def __init__(self, pose_fn):
        self._pose_fn = pose_fn

    def step(self, fs):
        w = self._pose_fn(fs.t_ns)
        return SimpleNamespace(t_ns=fs.t_ns, world=w, pose=None, kind='none' if w is None else 'stereo')


def test_newest_set_is_taken_when_the_tracker_is_slow():
    times = [i * 0.05 for i in range(20)]          # every 50 ms
    sets = _sets(times)
    params = BenchParams(arrival_ms=10.0, step_ms=120.0)
    tracker = _StubTracker(lambda t_ns: _world())
    steps, _ = simulate(sets, tracker, params)

    assert len(steps) < len(sets)
    arrival_ns = int(round(params.arrival_ms * 1e6))
    assert steps[0].t_capture_ns == sets[0].t_ns
    for prev, cur in zip(steps, steps[1:]):
        # At the start of cur (prev.t_done_ns, or the next set's arrival if later),
        # cur must be the newest set that had arrived and was newer than prev.
        avail = [s.t_ns for s in sets if prev.t_capture_ns < s.t_ns and s.t_ns + arrival_ns <= prev.t_done_ns]
        if avail:
            assert cur.t_capture_ns == max(avail)
        else:
            later = [s.t_ns for s in sets if s.t_ns > prev.t_capture_ns]
            assert cur.t_capture_ns == min(later)


def test_static_phone_scores_no_misses():
    times = [i * 0.05 for i in range(41)]          # 0.0 .. 2.0 s
    W = _world(0.1, 1.2, -0.4)
    # Labels start at 0.2 s so the very first tracker step (20 ms latency) has already finished.
    truth = Truth([_label(t, W) for t in times if t >= 0.2])
    params = BenchParams(display_ms=20.0, arrival_ms=10.0, step_ms=10.0)
    steps, ticks = simulate(_sets(times), _StubTracker(lambda _: W.copy()), params)
    m = score_take(steps, ticks, truth, params)

    assert m['ticks_in_view'] > 0
    assert m['misses'] == 0
    assert m['miss_rate'] == 0.0
    assert m['err_mm']['median'] < 0.01
    assert m['top_correct'] == 1.0
    assert m['results'] == len(steps)
    assert m['posed'] == len(steps)


def test_moving_phone_without_lead_lags():
    times = [i * 0.05 for i in range(61)]          # 0.0 .. 3.0 s
    speed = 0.5                                    # m/s along x
    pose_at = lambda t_ns: _world(speed * (t_ns / 1e9))
    truth = Truth([_label(t, pose_at(int(round(t * 1e9)))) for t in times if t >= 0.3])

    # Without forward prediction (max_ahead=0, lead=0) the pipeline latency lags > 10 mm.
    # (Default PoseFilter predicts from capture time to t even at lead=0, and its velocity
    # estimator overshoots steady speed, partially cancelling display_ms=20 ms to ~7.8 mm.)
    p_lag = BenchParams(
        lead=0.0,
        display_ms=20.0,
        arrival_ms=10.0,
        step_ms=30.0,
        filter={'max_ahead': 0.0},
        filter_class='oneeuro',
    )
    steps_lag, ticks_lag = simulate(_sets(times), _StubTracker(pose_at), p_lag)
    m_lag = score_take(steps_lag, ticks_lag, truth, p_lag)
    assert m_lag['err_mm']['median'] > 10.0
    assert m_lag['err_moving_mm']['median'] > 10.0

    # PoseFilter.predict(t + lead) extrapolates from capture time to t + lead, so lead = display_ms
    # compensates the remaining display latency once filter lag is removed.
    p_lead = BenchParams(
        lead=0.02,
        display_ms=20.0,
        arrival_ms=10.0,
        step_ms=30.0,
        filter={'min_cutoff': 1e3, 'beta': 0.0},
        filter_class='oneeuro',
    )
    steps_lead, ticks_lead = simulate(_sets(times), _StubTracker(pose_at), p_lead)
    m_lead = score_take(steps_lead, ticks_lead, truth, p_lead)
    assert m_lead['err_mm']['median'] < 0.5 * m_lag['err_mm']['median']


def test_overlay_hides_after_hold():
    times = [i * 0.05 for i in range(61)]          # 0.0 .. 3.0 s
    W = _world()
    params = BenchParams(hold=0.4, arrival_ms=10.0, step_ms=10.0)
    tracker = _StubTracker(lambda t_ns: W.copy() if t_ns <= 1_000_000_000 else None)
    _, ticks = simulate(_sets(times), tracker, params)

    # Shown before hold expires
    mid = [tk for tk in ticks if 200_000_000 <= tk.t_ns <= 1_350_000_000]
    assert mid and all(tk.shown for tk in mid)

    # Not shown after 1.0 + hold + latency (in fact hidden at 1.0 + hold)
    cutoff_ns = int(round((1.0 + params.hold + (params.arrival_ms + params.step_ms) / 1000.0) * 1e9))
    after = [tk for tk in ticks if tk.t_ns > cutoff_ns]
    assert after and all(not tk.shown for tk in after)


def test_unshown_tick_without_truth_in_in_view_range_is_a_miss():
    times = [i * 0.05 for i in range(41)]          # 0.0 .. 2.0 s
    W = _world()
    # Labels only up to 1.0 s; tracker also stops posing after 0.5 s so overlay is hidden in 1..2 s.
    truth = Truth([_label(t, W) for t in times if t <= 1.0])
    params = BenchParams(hold=0.4, display_ms=20.0, arrival_ms=10.0, step_ms=10.0)
    tracker = _StubTracker(lambda t_ns: W.copy() if t_ns <= 500_000_000 else None)
    steps, ticks = simulate(_sets(times), tracker, params)

    m = score_take(steps, ticks, truth, params, in_view_ranges=[(1_000_000_000, 2_000_000_000)])
    assert m['unshown_without_truth'] > 0
    assert m['misses'] >= m['unshown_without_truth']


def test_false_ticks_counted_when_known_out():
    times = [i * 0.05 for i in range(41)]          # 0.0 .. 2.0 s
    W = _world()
    vis_out = {'slam_left': 'out', 'slam_right': 'out'}
    truth = Truth([_label(t, W, vis=vis_out) for t in times if t >= 0.2])
    params = BenchParams(display_ms=20.0, arrival_ms=10.0, step_ms=10.0)
    steps, ticks = simulate(_sets(times), _StubTracker(lambda _: W.copy()), params)

    m = score_take(steps, ticks, truth, params)
    assert m['known_out_ticks'] > 0
    assert m['false_ticks'] == m['known_out_ticks']
    assert m['ticks_in_view'] == 0


def test_pool_score():
    per_take = {
        'pos': {'ticks_in_view': 200, 'misses': 10, 'known_out_ticks': 0, 'false_ticks': 0,
                'unshown_without_truth': 2, 'results': 40, 'posed': 35},
        'mix': {'ticks_in_view': 300, 'misses': 15, 'known_out_ticks': 100, 'false_ticks': 2,
                'unshown_without_truth': 3, 'results': 60, 'posed': 55},
    }
    p = pool(per_take)
    # pooled: 25 misses / 500 in-view = 5.0%; 2 false / 100 known-out = 2.0% -> 5 + 10 * 2 = 25.0
    assert p['ticks_in_view'] == 500
    assert p['misses'] == 25
    assert p['known_out_ticks'] == 100
    assert p['false_ticks'] == 2
    assert abs(p['score'] - (100.0 * 25 / 500 + 1000.0 * 2 / 100)) < 1e-9

    # no known-out ticks: false term is 0, no division by zero
    p_pos = pool({'pos': per_take['pos']})
    assert abs(p_pos['score'] - (100.0 * 10 / 200)) < 1e-9


def test_shake_and_flips_need_no_truth():
    from fip.bench import Tick, _shake_and_flips
    from fip.pose import DEFAULT_SIZE
    ticks, t = [], 0
    for i in range(30):                      # smooth glide: no shake
        M = _world(x=0.001 * i)
        ticks.append(Tick(t_ns=t, shown=True, drawn=M))
        t += 11_111_111
    shakes, flips = _shake_and_flips(ticks, DEFAULT_SIZE)
    assert len(shakes) == 28 and max(shakes) < 1e-6 and flips == 0
    turned = _world()
    turned[:3, :3] = turned[:3, :3] @ np.diag([-1.0, -1.0, 1.0])   # 180 deg about the normal
    ticks.append(Tick(t_ns=t, shown=True, drawn=turned))
    shakes, flips = _shake_and_flips(ticks, DEFAULT_SIZE)
    assert flips == 1 and shakes[-1] > 50.0

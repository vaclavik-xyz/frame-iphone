"""Simulated live loop and miss-rate scoring for the overlay benchmark.

Mirrors fip.live's two loops on recorded frame sets: a tracker thread on a virtual clock
that always jumps to the newest arrived set, and a 90 Hz render loop that filters completed
poses and predicts ahead. Ticks are scored against Truth at display time (t + display_ms).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .filter import make_filter
from .overlay_error import Truth, corner_error_mm, top_correct
from .pose import model_corners
from .source import FrameSet

FALSE_WEIGHT = 10.0


@dataclass
class BenchParams:
    """Timing, threshold and filter settings for a simulated run.

    Defaults match the benchmark spec; display_ms, arrival_ms and miss_mm are unverified.
    """

    lead: float = 0.0
    hold: float = 0.4
    display_ms: float = 20.0
    arrival_ms: float = 10.0
    step_scale: float = 1.0
    step_ms: float | None = None
    render_hz: float = 90.0
    miss_mm: float = 4.0
    moving_mps: float = 0.15
    filter: dict = field(default_factory=dict)
    filter_class: str = 'kalman'           # a fip.filter.FILTERS key, as fip.live's default


@dataclass
class Step:
    """One completed tracker.step call on the virtual clock."""

    t_capture_ns: int
    t_done_ns: int
    world: np.ndarray | None
    ms: float
    kind: str = 'stereo'


@dataclass
class Tick:
    """One render-loop tick: whether the overlay is shown and the filter-predicted pose."""

    t_ns: int
    shown: bool
    drawn: np.ndarray | None


def simulate(
    sets: Sequence[FrameSet],
    tracker,
    params: BenchParams | None = None,
) -> tuple[list[Step], list[Tick]]:
    """Replay sets through tracker and the pose filter under live's timing rules."""
    if params is None:
        params = BenchParams()
    n = len(sets)
    if n == 0:
        return [], []

    arrival_ns = int(round(params.arrival_ms * 1e6))
    clock = int(sets[0].t_ns) + arrival_ns
    last_idx = -1
    steps: list[Step] = []

    while last_idx + 1 < n:
        pick = -1
        for j in range(last_idx + 1, n):
            if int(sets[j].t_ns) + arrival_ns <= clock:
                pick = j
            else:
                break
        if pick == -1:
            pick = last_idx + 1
            clock = int(sets[pick].t_ns) + arrival_ns

        fs = sets[pick]
        t0 = time.perf_counter()
        res = tracker.step(fs)
        measured_ms = (time.perf_counter() - t0) * 1000.0
        base_ms = measured_ms if params.step_ms is None else float(params.step_ms)
        dur_ms = base_ms * params.step_scale
        clock += int(round(dur_ms * 1e6))
        world = None if res.world is None else np.asarray(res.world, dtype=float).copy()
        steps.append(Step(t_capture_ns=int(fs.t_ns), t_done_ns=clock, world=world, ms=dur_ms,
                          kind=getattr(res, 'kind', 'stereo')))
        last_idx = pick

    filt = make_filter(params.filter_class, **params.filter)
    hold_ns = params.hold * 1e9
    t_start = int(sets[0].t_ns)
    t_end = int(sets[-1].t_ns)
    period_ns = 1e9 / params.render_hz

    seen_ns: int | None = None
    si = 0
    ticks: list[Tick] = []
    k = 0
    while True:
        t = t_start + int(round(k * period_ns))
        if t > t_end:
            break
        while si < len(steps) and steps[si].t_done_ns <= t:
            st = steps[si]
            if st.world is not None:
                filt.update(st.t_capture_ns / 1e9, st.world, kind=st.kind)
                seen_ns = st.t_capture_ns
            si += 1
        drawn = filt.predict(t / 1e9 + params.lead)
        shown = drawn is not None and seen_ns is not None and (t - seen_ns) < hold_ns
        ticks.append(Tick(t_ns=t, shown=shown, drawn=drawn))
        k += 1

    return steps, ticks


def _percentiles(values: list[float], keys: tuple[tuple[str, float], ...]) -> dict[str, float | None]:
    if not values:
        return {name: None for name, _ in keys}
    arr = np.asarray(values, dtype=float)
    return {name: float(np.percentile(arr, q)) for name, q in keys}


def _shake_and_flips(ticks: Sequence[Tick], size) -> tuple[list[float], int]:
    """Shake: the drawn corners' second difference over three consecutive shown ticks (mm),
    the part of the overlay's motion that is not smooth; it needs no truth. Flips: shown
    ticks whose drawn pose turned more than 90 degrees from the tick before (a phone does
    not turn over in 11 ms; the top-end choice did)."""
    pts = model_corners(size)
    shakes: list[float] = []
    flips = 0
    prev: list[tuple[int, np.ndarray, np.ndarray]] = []
    gap_ns = 25_000_000
    for tick in ticks:
        if not (tick.shown and tick.drawn is not None):
            prev = []
            continue
        c = pts @ tick.drawn[:3, :3].T + tick.drawn[:3, 3]
        if prev and tick.t_ns - prev[-1][0] > gap_ns:
            prev = []
        if prev:
            if float(np.dot(prev[-1][2][:3, 0], tick.drawn[:3, 0])) < 0.0:
                flips += 1
        if len(prev) >= 2:
            shakes.append(float(np.linalg.norm(c - 2 * prev[-1][1] + prev[-2][1], axis=1).mean() * 1000.0))
        prev = (prev + [(tick.t_ns, c, tick.drawn)])[-2:]
    return shakes, flips


def score_take(
    steps: Sequence[Step],
    ticks: Sequence[Tick],
    truth: Truth,
    params: BenchParams | None = None,
    in_view_ranges: Sequence[tuple[int, int]] = (),
) -> dict:
    """Score simulated (or logged) ticks against Truth at display time (t + display_ms)."""
    if params is None:
        params = BenchParams()
    display_ns = int(round(params.display_ms * 1e6))

    ticks_in_view = 0
    shown_in_view = 0
    misses = 0
    unshown_without_truth = 0
    known_out_ticks = 0
    false_ticks = 0
    errs: list[float] = []
    errs_moving: list[float] = []
    tops: list[bool] = []
    shakes, flips = _shake_and_flips(ticks, truth.size)

    for tick in ticks:
        t_disp = tick.t_ns + display_ns
        in_range = any(lo <= t_disp <= hi for lo, hi in in_view_ranges)
        t_in_view = truth.in_view(t_disp)
        in_view = True if in_range else (t_in_view is True)
        is_known_out = False if in_range else truth.known_out(t_disp)
        T = truth.pose(t_disp)

        err: float | None = None
        if tick.shown and tick.drawn is not None and T is not None and not is_known_out:
            err = corner_error_mm(tick.drawn, T, truth.size)
            errs.append(err)
            spd = truth.speed(t_disp)
            if spd is not None and spd > params.moving_mps:
                errs_moving.append(err)
            tops.append(top_correct(tick.drawn, T))

        if in_view:
            ticks_in_view += 1
            if tick.shown:
                shown_in_view += 1
                if err is not None and err > params.miss_mm:
                    misses += 1
            else:
                misses += 1
                if T is None:
                    unshown_without_truth += 1

        if is_known_out:
            known_out_ticks += 1
            if tick.shown:
                false_ticks += 1

    step_times = [float(s.ms) for s in steps]
    latencies = [(s.t_done_ns - s.t_capture_ns) / 1e6 for s in steps if s.world is not None]

    return {
        'ticks_in_view': ticks_in_view,
        'shown_fraction': (shown_in_view / ticks_in_view) if ticks_in_view else None,
        'misses': misses,
        'miss_rate': (100.0 * misses / ticks_in_view) if ticks_in_view else None,
        'unshown_without_truth': unshown_without_truth,
        'known_out_ticks': known_out_ticks,
        'false_ticks': false_ticks,
        'err_mm': _percentiles(errs, (('median', 50), ('p90', 90), ('p99', 99))),
        'err_moving_mm': _percentiles(errs_moving, (('median', 50), ('p90', 90), ('p99', 99))),
        'top_correct': (sum(tops) / len(tops)) if tops else None,
        'shake_mm': _percentiles(shakes, (('median', 50), ('p90', 90), ('p99', 99))),
        'shake_n': len(shakes),
        'flips': flips,
        'step_ms': _percentiles(step_times, (('median', 50), ('p90', 90))),
        'latency_ms': _percentiles(latencies, (('median', 50), ('p90', 90))),
        'results': len(steps),
        'posed': sum(1 for s in steps if s.world is not None),
    }


def pool(per_take: dict[str, dict]) -> dict:
    """Pool counts across takes and compute the headline benchmark score (lower is better)."""
    ticks_in_view = sum(int(m.get('ticks_in_view', 0)) for m in per_take.values())
    misses = sum(int(m.get('misses', 0)) for m in per_take.values())
    unshown_without_truth = sum(int(m.get('unshown_without_truth', 0)) for m in per_take.values())
    known_out_ticks = sum(int(m.get('known_out_ticks', 0)) for m in per_take.values())
    false_ticks = sum(int(m.get('false_ticks', 0)) for m in per_take.values())
    results = sum(int(m.get('results', 0)) for m in per_take.values())
    posed = sum(int(m.get('posed', 0)) for m in per_take.values())

    shake_n = sum(int(m.get('shake_n') or 0) for m in per_take.values())
    shake_p90 = (sum(float(m['shake_mm']['p90']) * int(m['shake_n']) for m in per_take.values()
                     if m.get('shake_n')) / shake_n) if shake_n else None
    flips = sum(int(m.get('flips') or 0) for m in per_take.values())

    miss_rate = (100.0 * misses / ticks_in_view) if ticks_in_view else None
    false_rate = (100.0 * false_ticks / known_out_ticks) if known_out_ticks else None

    if ticks_in_view == 0 and known_out_ticks == 0:
        score = None
    else:
        score = (miss_rate or 0.0) + FALSE_WEIGHT * (false_rate or 0.0)

    return {
        'ticks_in_view': ticks_in_view,
        'misses': misses,
        'miss_rate': miss_rate,
        'unshown_without_truth': unshown_without_truth,
        'known_out_ticks': known_out_ticks,
        'false_ticks': false_ticks,
        'false_rate': false_rate,
        'results': results,
        'posed': posed,
        'score': score,
        'shake_p90_mm': shake_p90,      # per-take p90s weighted by their ticks; not in score
        'flips': flips,
    }

"""Score a live session's render ticks against its own tracker results (benchmark part B).

``fip.live --pose-log POSES.jsonl --render-log RENDER.jsonl`` logs every tracker result
(with capture time, ready time and 4x4 world pose) and every 90 Hz render tick (shown flag,
filter-predicted pose and overlay matrix). This builds time-continuous truth by
interpolating non-causally between posed results within ``truth_gap``, then runs the same
``score_take`` metrics as the offline benchmark over ticks where that truth exists.

Because truth comes from the session's own tracker poses, this measures latency,
prediction and filter behaviour, not detection errors.

usage: python tools/live_score.py POSES.jsonl RENDER.jsonl [--display-ms 20] [--miss-mm 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fip.bench import BenchParams, Step, Tick, score_take  # noqa: E402
from fip.overlay_error import Truth  # noqa: E402


def load_jsonl(path: str) -> list[dict]:
    """Read non-empty JSON lines from path."""
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def truth_from_results(
    results: Iterable[dict],
    truth_gap: float = 0.15,
    scale: float = 1.0,
) -> Truth:
    """Build Truth from a live session's posed tracker results (interpolated on both sides)."""
    labels = [
        {
            't_ns': int(r['t_ns']),
            'world': r['world'],
            'scale': float(scale),
            'vis': {'slam_left': 'in'},
        }
        for r in results
        if r.get('world') is not None
    ]
    return Truth(labels, truth_gap=truth_gap)


def steps_from_results(results: Iterable[dict]) -> list[Step]:
    """Convert --pose-log dicts into bench Step records."""
    steps: list[Step] = []
    for r in results:
        world = None if r.get('world') is None else np.asarray(r['world'], dtype=float)
        t_ns = int(r['t_ns'])
        steps.append(Step(
            t_capture_ns=t_ns,
            t_done_ns=int(r.get('t_done_ns', t_ns)),
            world=world,
            ms=float(r.get('step_ms', 0.0)),
        ))
    return steps


def ticks_from_renders(renders: Iterable[dict]) -> list[Tick]:
    """Convert --render-log dicts into bench Tick records (using the filter-predicted pose)."""
    ticks: list[Tick] = []
    for r in renders:
        drawn = None if r.get('drawn') is None else np.asarray(r['drawn'], dtype=float)
        ticks.append(Tick(
            t_ns=int(r['t_ns']),
            shown=bool(r['shown']),
            drawn=drawn,
        ))
    return ticks


def score_live(
    results: Sequence[dict],
    renders: Sequence[dict],
    params: BenchParams | None = None,
    truth_gap: float = 0.15,
    scale: float = 1.0,
) -> dict:
    """Score logged render ticks against non-causal truth built from the session's posed results."""
    if params is None:
        params = BenchParams()
    truth = truth_from_results(results, truth_gap=truth_gap, scale=scale)
    steps = steps_from_results(results)
    ticks = ticks_from_renders(renders)
    display_ns = int(round(params.display_ms * 1e6))
    # Restrict to ticks where the session's own truth exists so segment boundaries (within
    # truth_gap of a single posed result, where Truth.pose is None) are not scored.
    scored_ticks = [tk for tk in ticks if truth.pose(tk.t_ns + display_ns) is not None]
    return score_take(steps, scored_ticks, truth, params)


def _fmt(v: float | None, fmt: str = '%.2f') -> str:
    return 'n/a' if v is None else fmt % v


def _fmt_pct(v: float | None) -> str:
    return 'n/a' if v is None else '%.1f%%' % (100.0 * v)


def _fmt_rate(v: float | None) -> str:
    return 'n/a' if v is None else '%.2f%%' % v


def format_report(m: dict, params: BenchParams) -> str:
    """Format score_take metrics for a live session with the self-truth caveat."""
    err = m['err_mm']
    mov = m['err_moving_mm']
    step = m['step_ms']
    lat = m['latency_ms']
    lines = [
        "note: truth is interpolated from this session's own tracker results; "
        'this sees latency, prediction and filter, not detection errors.',
        'params:        display_ms %.1f (unverified)  miss_mm %.1f (unverified)'
        % (params.display_ms, params.miss_mm),
        'ticks:         %d with truth  shown %s  misses %d  miss_rate %s'
        % (m['ticks_in_view'], _fmt_pct(m['shown_fraction']), m['misses'], _fmt_rate(m['miss_rate'])),
        'err_mm:        median %s  p90 %s  p99 %s'
        % (_fmt(err['median']), _fmt(err['p90']), _fmt(err['p99'])),
        'err_moving_mm: median %s  p90 %s  p99 %s  (speed > %.2f m/s)'
        % (_fmt(mov['median']), _fmt(mov['p90']), _fmt(mov['p99']), params.moving_mps),
        'top_correct:   %s' % _fmt_pct(m['top_correct']),
        'step_ms:       median %s  p90 %s' % (_fmt(step['median'], '%.1f'), _fmt(step['p90'], '%.1f')),
        'latency_ms:    median %s  p90 %s' % (_fmt(lat['median'], '%.1f'), _fmt(lat['p90'], '%.1f')),
        'results:       %d  posed %d' % (m['results'], m['posed']),
    ]
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Score a live session's --render-log against its own --pose-log.",
    )
    ap.add_argument('poses', help='JSONL file from fip.live --pose-log')
    ap.add_argument('render', help='JSONL file from fip.live --render-log')
    ap.add_argument('--display-ms', type=float, default=20.0,
                    help='compositor latency from tick to display, ms (unverified default: 20)')
    ap.add_argument('--miss-mm', type=float, default=4.0,
                    help='corner error threshold for a miss, mm (unverified default: 4)')
    ap.add_argument('--truth-gap', type=float, default=0.15,
                    help='max gap between posed results to interpolate truth across, s (default: 0.15)')
    ap.add_argument('--scale', type=float, default=1.0,
                    help='outline scale relative to DEFAULT_SIZE (default: 1.0)')
    ap.add_argument('--moving-mps', type=float, default=0.15,
                    help='truth speed threshold for moving error stats, m/s (default: 0.15)')
    ap.add_argument('--out', help='also write metrics as JSON to this file')
    a = ap.parse_args(argv)

    params = BenchParams(
        display_ms=a.display_ms,
        miss_mm=a.miss_mm,
        moving_mps=a.moving_mps,
    )
    results = load_jsonl(a.poses)
    renders = load_jsonl(a.render)
    metrics = score_live(results, renders, params, truth_gap=a.truth_gap, scale=a.scale)
    print(format_report(metrics, params))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(metrics, f, indent=2)
            f.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Run the overlay benchmark over a take list and score the live pipeline offline.

Replays recordings through PhoneTracker, PoseFilter and the simulated 90 Hz render loop
(fip.bench), refuses any take/range overlapping a model's training manifest, and writes
JSON results suitable for comparison (tools/bench_compare.py) or parameter sweeps.

usage: python tools/bench.py [--takes bench/takes.json] [--set K=V ...]
                             [--step-ms MS] [--every N] [--out results.json]
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import inspect
import json
import math
import os
import socket
import subprocess
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from fip.bench import BenchParams, Step, Tick, pool, score_take, simulate  # noqa: E402
from fip.filter import FILTERS  # noqa: E402
from fip.overlay_error import Truth  # noqa: E402
from fip.sources.recording import RecordingSource  # noqa: E402
from fip.tracker import PhoneTracker  # noqa: E402

_BENCH_SCALAR_FIELDS = frozenset({
    'lead',
    'hold',
    'display_ms',
    'arrival_ms',
    'step_scale',
    'step_ms',
    'render_hz',
    'miss_mm',
    'moving_mps',
})
_LIVE_FIELDS = frozenset({'lead', 'hold'})
_FILTER_FIELDS = {name: frozenset(inspect.signature(cls.__init__).parameters) - {'self'}
                  for name, cls in FILTERS.items()}
_TRACKER_FIELDS = frozenset(inspect.signature(PhoneTracker.__init__).parameters) - {'self', 'cams', 'net', 'lit'}
_TOP_LEVEL_KEYS = _BENCH_SCALAR_FIELDS | {'tracker', 'filter', 'filter_class', 'live', 'net', 'lit', 'truth_gap'}


def _parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_overrides(items: list[str]) -> dict:
    """Parse --set KEY=VALUE items into a nested override dict.

    Values are parsed as JSON when valid (numbers, booleans, null, lists), else kept as strings.
    """
    out: dict = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f'override must be KEY=VALUE, got {item!r}')
        key, raw_val = item.split('=', 1)
        key = key.strip()
        if not key:
            raise ValueError(f'empty override key in {item!r}')
        val = _parse_value(raw_val)
        parts = key.split('.')
        if len(parts) == 1:
            if isinstance(out.get(key), dict):
                raise ValueError(f'override {key!r} conflicts with nested keys under {key}.*')
            out[key] = val
        elif len(parts) == 2 and all(parts):
            prefix, field = parts
            if prefix in out and not isinstance(out[prefix], dict):
                raise ValueError(f'override {key!r} conflicts with top-level key {prefix!r}')
            out.setdefault(prefix, {})[field] = val
        else:
            raise ValueError(f'unsupported override key {key!r}')
    return out


def build_config(overrides: dict) -> tuple[BenchParams, dict, str | None, bool, float]:
    """Validate overrides and map them onto BenchParams, PhoneTracker kwargs, net, lit and truth_gap."""
    unknown = set(overrides) - _TOP_LEVEL_KEYS
    if unknown:
        raise ValueError('unknown override(s): ' + ', '.join(sorted(unknown)))

    bench_kw: dict = {}
    for k in _BENCH_SCALAR_FIELDS:
        if k in overrides:
            v = overrides[k]
            bench_kw[k] = None if (k == 'step_ms' and v is None) else float(v)

    live_ov = overrides.get('live') or {}
    if not isinstance(live_ov, dict):
        raise ValueError('live override must use live.<field>=VALUE')
    bad_live = set(live_ov) - _LIVE_FIELDS
    if bad_live:
        raise ValueError('unknown live override(s): ' + ', '.join(sorted(bad_live)))
    for k, v in live_ov.items():
        bench_kw[k] = float(v)

    filter_ov = overrides.get('filter') or {}
    if not isinstance(filter_ov, dict):
        raise ValueError('filter override must use filter.<field>=VALUE')
    filter_class = overrides.get('filter_class', 'kalman')
    if filter_class not in _FILTER_FIELDS:
        raise ValueError(f'unknown filter_class {filter_class!r} (one of {", ".join(sorted(_FILTER_FIELDS))})')
    bad_filter = set(filter_ov) - _FILTER_FIELDS[filter_class]
    if bad_filter:
        raise ValueError('unknown filter override(s): ' + ', '.join(sorted(bad_filter)))
    bench_kw['filter'] = dict(filter_ov)
    bench_kw['filter_class'] = filter_class

    tracker_ov = overrides.get('tracker') or {}
    if not isinstance(tracker_ov, dict):
        raise ValueError('tracker override must use tracker.<field>=VALUE')
    bad_tracker = set(tracker_ov) - _TRACKER_FIELDS
    if bad_tracker:
        raise ValueError('unknown tracker override(s): ' + ', '.join(sorted(bad_tracker)))
    tracker_kw = dict(tracker_ov)

    net = overrides.get('net', None)
    if net is not None and not isinstance(net, str):
        raise ValueError(f'net override must be a path string or null, got {net!r}')

    lit = overrides.get('lit', True)
    if not isinstance(lit, bool):
        raise ValueError(f'lit override must be true or false, got {lit!r}')

    truth_gap = float(overrides.get('truth_gap', 0.15))

    return BenchParams(**bench_kw), tracker_kw, net, lit, truth_gap


def load_manifest(net_path: str) -> dict | None:
    """Load the training manifest next to an ONNX model, if present."""
    candidates = [
        os.path.splitext(net_path)[0] + '.json',
        net_path + '.json',
    ]
    if os.path.basename(net_path) == 'screen.onnx':
        candidates.append(os.path.join(REPO_ROOT, 'models', 'screen.json'))
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def _range_bounds(entry: dict) -> tuple[int, float]:
    lo = 0 if entry.get('from_set') is None else int(entry['from_set'])
    hi = math.inf if entry.get('to_set') is None else float(int(entry['to_set']))
    return lo, hi


def _fmt_range(lo: int, hi: float) -> str:
    return f'{lo}..end' if math.isinf(hi) else f'{lo}..{int(hi)}'


def check_manifest(takes: list[dict], manifest: dict | None) -> None:
    """Refuse any take or set range that overlaps the model's trained_on manifest."""
    if manifest is None:
        return
    trained = manifest.get('trained_on') or []
    overlaps: list[str] = []
    for take in takes:
        names = set()
        if take.get('name'):
            names.add(str(take['name']))
        if take.get('path'):
            base = os.path.basename(str(take['path']).rstrip('/'))
            if base:
                names.add(base)
        t_lo, t_hi = _range_bounds(take)
        for entry in trained:
            e_name = str(entry['take'])
            if e_name not in names:
                continue
            e_lo, e_hi = _range_bounds(entry)
            ov_lo = max(t_lo, e_lo)
            ov_hi = min(t_hi, e_hi)
            if ov_lo <= ov_hi:
                overlaps.append(f'{e_name} (sets {_fmt_range(ov_lo, ov_hi)})')
    if overlaps:
        raise ValueError('benchmark take overlaps model training data: ' + ', '.join(overlaps))


def _take_slice(n: int, take: dict) -> tuple[int, int]:
    start = 0 if take.get('from_set') is None else max(0, int(take['from_set']))
    stop = n if take.get('to_set') is None else min(n, int(take['to_set']) + 1)
    return start, max(start, stop)


def in_view_ranges_ns(source, take: dict) -> list[tuple[int, int]]:
    """Convert a take's inclusive in_view set-index ranges to capture-time ranges in ns."""
    raw = take.get('in_view') or []
    n = len(source)
    if not raw or n == 0:
        return []
    out: list[tuple[int, int]] = []
    for pair in raw:
        lo_i, hi_i = int(pair[0]), int(pair[1])
        if lo_i > hi_i:
            raise ValueError(f'invalid in_view range {pair!r}: start > end')
        lo_i = max(0, min(lo_i, n - 1))
        hi_i = max(0, min(hi_i, n - 1))
        out.append((int(source.read(lo_i).t_ns), int(source.read(hi_i).t_ns)))
    return out


def run_take(
    source,
    take: dict,
    params: BenchParams,
    tracker_factory,
    every: int = 1,
) -> tuple[list[Step], list[Tick]]:
    """Replay the take's configured set range through tracker_factory and simulate()."""
    if every < 1:
        raise ValueError(f'every must be >= 1, got {every}')
    start, stop = _take_slice(len(source), take)
    if hasattr(source, 'sets'):
        sets = list(source.sets(start, stop, every))
    else:
        sets = [source.read(i) for i in range(start, stop, every)]
    cams = source.cameras() if hasattr(source, 'cameras') else {}
    tracker = tracker_factory(cams)
    return simulate(sets, tracker, params)


def _measure_set_hz(source, take: dict, every: int) -> float | None:
    start, stop = _take_slice(len(source), take)
    idxs = range(start, stop, every)
    if len(idxs) < 2:
        return None
    t0 = int(source.read(idxs[0]).t_ns)
    t1 = int(source.read(idxs[-1]).t_ns)
    dt = (t1 - t0) / 1e9
    return ((len(idxs) - 1) / dt) if dt > 0 else None


def _load_truth(take: dict, ticks: list[Tick], params: BenchParams, truth_gap: float) -> Truth:
    labels_path = take.get('labels') or os.path.join(take['path'], 'labels.jsonl')
    if os.path.exists(labels_path):
        return Truth.from_jsonl(labels_path, truth_gap=truth_gap)
    if take.get('role', 'positive') == 'negative' and ticks:
        # Dedicated phone-free negative takes have no labels.jsonl; mark the whole span known-out.
        t0 = ticks[0].t_ns
        t1 = ticks[-1].t_ns + int(round(params.display_ms * 1e6)) + 50_000_000
        eye = np.eye(4).tolist()
        vis_out = {'slam_left': 'out', 'slam_right': 'out'}
        labels = [{'t_ns': t, 'world': eye, 'scale': 1.0, 'vis': vis_out} for t in range(t0, t1 + 1, 50_000_000)]
        return Truth(labels, truth_gap=truth_gap)
    raise FileNotFoundError(f"missing labels.jsonl for take {take['name']}: {labels_path}")


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _fmt(v: float | None, spec: str = '.2f') -> str:
    return '-' if v is None else format(v, spec)


def _format_take_line(name: str, m: dict) -> str:
    shown_pct = None if m.get('shown_fraction') is None else 100.0 * m['shown_fraction']
    return (
        f"{name}: miss {_fmt(m.get('miss_rate'), '.1f')}%  "
        f"shown {_fmt(shown_pct, '.1f')}%  "
        f"err {_fmt(m['err_mm']['median'], '.2f')}/{_fmt(m['err_mm']['p90'], '.2f')} mm  "
        f"mov {_fmt(m['err_moving_mm']['median'], '.2f')} mm  "
        f"false {m['false_ticks']}/{m['known_out_ticks']}  "
        f"shake {_fmt(m['shake_mm']['median'], '.2f')}/{_fmt(m['shake_mm']['p90'], '.2f')} mm  "
        f"flips {m['flips']}  "
        f"step {_fmt(m['step_ms']['median'], '.1f')} ms  "
        f"lat {_fmt(m['latency_ms']['median'], '.1f')} ms  "
        f"hz {_fmt(m.get('set_hz'), '.1f')}  "
        f"posed {m['posed']}/{m['results']}"
    )


def _format_pooled_line(p: dict) -> str:
    return (
        f"POOLED: score {_fmt(p.get('score'), '.2f')}  "
        f"miss {_fmt(p.get('miss_rate'), '.2f')}% ({p['misses']}/{p['ticks_in_view']})  "
        f"false {_fmt(p.get('false_rate'), '.2f')}% ({p['false_ticks']}/{p['known_out_ticks']})  "
        f"unshown_no_truth {p['unshown_without_truth']}  "
        f"shake p90 {_fmt(p.get('shake_p90_mm'), '.2f')} mm  flips {p['flips']}  "
        f"posed {p['posed']}/{p['results']}"
    )


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description='Run the overlay benchmark over a take list.')
    ap.add_argument('--takes', default='bench/takes.json', help='take list JSON (default: bench/takes.json)')
    ap.add_argument('--set', dest='overrides', action='append', default=[], metavar='K=V',
                    help='override parameter (e.g. tracker.max_rms=0.005, filter.beta=5, filter_class=kalman, live.lead=0.03, net=models/screen.onnx, lit=false)')
    ap.add_argument('--step-ms', type=float, default=None,
                    help='fixed tracker step duration in ms for deterministic runs (overrides measured wall time)')
    ap.add_argument('--every', type=int, default=1, help='use every N-th set for quick runs')
    ap.add_argument('--corners', default=None, help='optional CornerNet ONNX model paired with --set net=...')
    ap.add_argument('--hybrid', action='append', default=[], metavar='K=V',
                    help='HybridScreenNet option with --corners, e.g. blob_corners=true')
    ap.add_argument('--out', help='write JSON results to FILE')
    a = ap.parse_args(argv)

    takes_path = a.takes
    if not os.path.exists(takes_path) and a.takes == 'bench/takes.json':
        alt = os.path.join(REPO_ROOT, 'bench', 'takes.json')
        if os.path.exists(alt):
            takes_path = alt
    with open(takes_path) as f:
        takes = json.load(f)['takes']

    overrides = parse_overrides(a.overrides)
    params, tracker_kw, net_path, lit, truth_gap = build_config(overrides)
    if a.step_ms is not None:
        params.step_ms = a.step_ms

    net = None
    if net_path is not None:
        manifest = load_manifest(net_path)
        if manifest is None:
            print(f'warning: no training manifest found for model {net_path}', file=sys.stderr)
        check_manifest(takes, manifest)
        if a.corners:
            c_manifest = load_manifest(a.corners)
            if c_manifest is None:
                print(f'warning: no training manifest found for model {a.corners}', file=sys.stderr)
            check_manifest(takes, c_manifest)
            from fip.corner_net import HybridScreenNet
            net = HybridScreenNet(net_path, a.corners, **{k: _parse_value(v) for k, v in
                                                          (h.split('=', 1) for h in a.hybrid)})
        else:
            from fip.screen_net import ScreenNet
            net = ScreenNet(net_path)

    started = datetime.now(timezone.utc).isoformat(timespec='seconds')
    per_take: dict[str, dict] = {}
    for take in takes:
        name = take['name']
        src = RecordingSource(take['path'])
        steps, ticks = run_take(
            src,
            take,
            params,
            lambda cams: PhoneTracker(cams, net=net, lit=lit, **tracker_kw),
            every=a.every,
        )
        truth = _load_truth(take, ticks, params, truth_gap)
        ranges = in_view_ranges_ns(src, take)
        m = score_take(steps, ticks, truth, params, in_view_ranges=ranges)
        if not take.get('top_reliable', True):
            m['top_correct'] = None
        m['role'] = take.get('role', 'positive')
        m['set_hz'] = _measure_set_hz(src, take, a.every)
        per_take[name] = m
        print(_format_take_line(name, m), flush=True)

    pooled = pool(per_take)
    print(_format_pooled_line(pooled), flush=True)

    result = {
        'params': {
            **asdict(params),
            'tracker': tracker_kw,
            'net': net_path,
            'corners': a.corners,
            'hybrid': a.hybrid,
            'lit': lit,
            'truth_gap': truth_gap,
            'every': a.every,
            'takes': a.takes,
        },
        'takes': per_take,
        'pooled': pooled,
        'git': _git_head(),
        'host': socket.gethostname(),
        'started': started,
    }
    if a.out:
        parent = os.path.dirname(os.path.abspath(a.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
    return result


if __name__ == '__main__':
    main()

"""Compare two benchmark result JSONs side by side (B - A).

usage: python tools/bench_compare.py A.json B.json
"""
from __future__ import annotations

import argparse
import json


def _flatten(d: dict, prefix: str = '') -> dict:
    out = {}
    for k, v in d.items():
        full = f'{prefix}.{k}' if prefix else str(k)
        if isinstance(v, dict):
            if v:
                out.update(_flatten(v, full))
            else:
                out[full] = {}
        else:
            out[full] = v
    return out


def _get(d: dict | None, *keys):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _fmt_val(v, is_int: bool = False) -> str:
    if v is None:
        return '-'
    return f'{int(v)}' if is_int else f'{float(v):.2f}'


def _fmt_diff(va, vb, is_int: bool = False) -> str:
    if va is None or vb is None:
        return '-'
    diff = vb - va
    return f'{int(diff):+d}' if is_int else f'{float(diff):+.2f}'


def _row(label: str, va, vb, is_int: bool = False) -> str:
    return f'{label:<24s} {_fmt_val(va, is_int):>10s} {_fmt_val(vb, is_int):>10s} {_fmt_diff(va, vb, is_int):>10s}'


def _scale_pct(v):
    return None if v is None else 100.0 * float(v)


def _table(title: str, rows: list[tuple[str, object, object, bool]]) -> list[str]:
    lines = [
        title,
        f'{"metric":<24s} {"A":>10s} {"B":>10s} {"B-A":>10s}',
    ]
    for label, va, vb, is_int in rows:
        lines.append(_row(label, va, vb, is_int))
    return lines


def format_compare(a: dict, b: dict, label_a: str = 'A', label_b: str = 'B') -> str:
    """Format a side-by-side comparison table of pooled and per-take benchmark metrics."""
    lines = [
        f"A: {label_a}  (git {str(a.get('git') or '-')[:7]})",
        f"B: {label_b}  (git {str(b.get('git') or '-')[:7]})",
    ]

    pa = _flatten(a.get('params') or {})
    pb = _flatten(b.get('params') or {})
    diffs = [k for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)]
    if diffs:
        lines.append('param diffs:')
        for k in diffs:
            lines.append(f'  {k}: {pa.get(k)!r} -> {pb.get(k)!r}')

    po_a = a.get('pooled') or {}
    po_b = b.get('pooled') or {}
    lines.append('')
    lines.extend(_table('POOLED', [
        ('score', po_a.get('score'), po_b.get('score'), False),
        ('miss_rate (%)', po_a.get('miss_rate'), po_b.get('miss_rate'), False),
        ('false_rate (%)', po_a.get('false_rate'), po_b.get('false_rate'), False),
        ('false_ticks', po_a.get('false_ticks'), po_b.get('false_ticks'), True),
        ('misses', po_a.get('misses'), po_b.get('misses'), True),
        ('ticks_in_view', po_a.get('ticks_in_view'), po_b.get('ticks_in_view'), True),
        ('known_out_ticks', po_a.get('known_out_ticks'), po_b.get('known_out_ticks'), True),
        ('unshown_without_truth', po_a.get('unshown_without_truth'), po_b.get('unshown_without_truth'), True),
        ('results', po_a.get('results'), po_b.get('results'), True),
        ('posed', po_a.get('posed'), po_b.get('posed'), True),
    ]))

    takes_a = a.get('takes') or {}
    takes_b = b.get('takes') or {}
    take_names = list(dict.fromkeys([*takes_a.keys(), *takes_b.keys()]))
    for name in take_names:
        ta = takes_a.get(name) or {}
        tb = takes_b.get(name) or {}
        lines.append('')
        lines.extend(_table(f'take: {name}', [
            ('miss_rate (%)', ta.get('miss_rate'), tb.get('miss_rate'), False),
            ('shown (%)', _scale_pct(ta.get('shown_fraction')), _scale_pct(tb.get('shown_fraction')), False),
            ('false_ticks', ta.get('false_ticks'), tb.get('false_ticks'), True),
            ('known_out_ticks', ta.get('known_out_ticks'), tb.get('known_out_ticks'), True),
            ('unshown_without_truth', ta.get('unshown_without_truth'), tb.get('unshown_without_truth'), True),
            ('err_mm median', _get(ta, 'err_mm', 'median'), _get(tb, 'err_mm', 'median'), False),
            ('err_mm p90', _get(ta, 'err_mm', 'p90'), _get(tb, 'err_mm', 'p90'), False),
            ('err_mm p99', _get(ta, 'err_mm', 'p99'), _get(tb, 'err_mm', 'p99'), False),
            ('err_moving_mm median', _get(ta, 'err_moving_mm', 'median'), _get(tb, 'err_moving_mm', 'median'), False),
            ('err_moving_mm p90', _get(ta, 'err_moving_mm', 'p90'), _get(tb, 'err_moving_mm', 'p90'), False),
            ('top_correct (%)', _scale_pct(ta.get('top_correct')), _scale_pct(tb.get('top_correct')), False),
            ('step_ms median', _get(ta, 'step_ms', 'median'), _get(tb, 'step_ms', 'median'), False),
            ('step_ms p90', _get(ta, 'step_ms', 'p90'), _get(tb, 'step_ms', 'p90'), False),
            ('latency_ms median', _get(ta, 'latency_ms', 'median'), _get(tb, 'latency_ms', 'median'), False),
            ('latency_ms p90', _get(ta, 'latency_ms', 'p90'), _get(tb, 'latency_ms', 'p90'), False),
            ('results', ta.get('results'), tb.get('results'), True),
            ('posed', ta.get('posed'), tb.get('posed'), True),
        ]))

    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Compare two benchmark result JSONs (B - A).')
    ap.add_argument('a', help='baseline result JSON (A)')
    ap.add_argument('b', help='candidate result JSON (B)')
    args = ap.parse_args(argv)
    with open(args.a) as fa:
        da = json.load(fa)
    with open(args.b) as fb:
        db = json.load(fb)
    print(format_compare(da, db, args.a, args.b))


if __name__ == '__main__':
    main()

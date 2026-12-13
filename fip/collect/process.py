"""Post-session processing: label, check-sheet, and export kept takes at idle priority.

Reads a finished session.json, runs tools/nn_labels.py, tools/nn_check.py and
tools/nn_export.py under nice/ionice idle priority, records per-take stats back into
session.json, and prints bench/takes.json entries for bench and negative takes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any, Callable

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS_DIR = os.path.join(REPO_ROOT, 'tools')
LABELS_TOOL = os.path.join(TOOLS_DIR, 'nn_labels.py')
CHECK_TOOL = os.path.join(TOOLS_DIR, 'nn_check.py')
EXPORT_TOOL = os.path.join(TOOLS_DIR, 'nn_export.py')

IDLE_PREFIX = ['nice', '-n', '19', 'ionice', '-c', '3']

_LABELS_RE = re.compile(r':\s*(\d+)\s+sets,\s*(\d+)\s+anchors,\s*(\d+)\s+interpolated\b')
_NO_ANCHORS_RE = re.compile(r':\s*no anchors\b')
_EXPORT_RE = re.compile(r':\s*(\d+)\s+positive,\s*(\d+)\s+negative views\b')


def _kept_takes(session: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    kept: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for step in session.get('steps', []):
        for take in step.get('takes', []):
            if take.get('discarded', False):
                continue
            if not take.get('ok', False):
                continue
            if not take.get('take'):
                continue
            kept.append((step, take))
    return kept


def _plan_by_take(
    session: dict[str, Any],
    *,
    python: str = sys.executable,
    export_root: str | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any], list[tuple[str, list[str]]]]]:
    session_name = session.get('session') or session.get('scenario') or 'session'
    exp_dir = os.path.join(os.path.expanduser(export_root or '~/fip-nn'), session_name)
    planned: list[tuple[dict[str, Any], dict[str, Any], list[tuple[str, list[str]]]]] = []
    for step, take in _kept_takes(session):
        take_path = str(take['take'])
        labels = take.get('labels', step.get('labels', 'none'))
        role = take.get('role', step.get('role', 'train'))
        cmds: list[tuple[str, list[str]]] = []
        if labels != 'none':
            label_cmd = [*IDLE_PREFIX, python, LABELS_TOOL, take_path]
            if labels == 'flash':
                label_cmd.append('--flash')
            cmds.append(('labels', label_cmd))
            cmds.append((
                'check',
                [*IDLE_PREFIX, python, CHECK_TOOL, take_path, os.path.join(take_path, 'check.jpg')],
            ))
            if role == 'train':
                cmds.append((
                    'export',
                    [*IDLE_PREFIX, python, EXPORT_TOOL, exp_dir, take_path, '--quality', '85'],
                ))
        planned.append((step, take, cmds))
    return planned


def plan_processing(
    session: dict[str, Any],
    *,
    python: str = sys.executable,
    export_root: str | None = None,
) -> list[list[str]]:
    """Return the ordered idle-priority commands to label, check and export a session."""
    out: list[list[str]] = []
    for _, _, cmds in _plan_by_take(session, python=python, export_root=export_root):
        for _, cmd in cmds:
            out.append(cmd)
    return out


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _resolve_session_path(session_path: str) -> str:
    if os.path.isdir(session_path):
        return os.path.join(session_path, 'session.json')
    return session_path


def run(
    session_path: str,
    runner: Callable[[list[str]], Any] | None = None,
    *,
    python: str = sys.executable,
    export_root: str | None = None,
) -> dict[str, Any]:
    """Run all processing commands for a session, update session.json and print summaries."""
    path = _resolve_session_path(session_path)
    with open(path, encoding='utf-8') as f:
        session = json.load(f)

    exec_cmd = runner if runner is not None else _default_runner
    planned = _plan_by_take(session, python=python, export_root=export_root)

    bench_entries: list[dict[str, str]] = []
    summary_rows: list[str] = []
    failed = 0

    for step, take, cmds in planned:
        take_path = str(take['take'])
        take_base = os.path.basename(take_path.rstrip('/')) or take.get('name', '')
        role = take.get('role', step.get('role', 'train'))
        if take.get('processed'):
            # a re-run: nn_export appends to the export's manifest, so exporting a take again
            # would duplicate its rows in the training data
            summary_rows.append(f"{take_base} ({role}): already processed")
            continue

        anchors: int | None = None
        interpolated: int | None = None
        views: int | None = None
        can_use_labels = True
        take_failed = False

        for kind, cmd in cmds:
            if kind in ('check', 'export') and not can_use_labels:
                continue
            res = exec_cmd(cmd)
            stdout = getattr(res, 'stdout', '') or ''
            stderr = getattr(res, 'stderr', '') or ''
            rc = getattr(res, 'returncode', 0)
            if rc != 0:
                print(
                    f'process: {kind} failed for {take_base} (exit {rc}): {stderr.strip()}',
                    file=sys.stderr,
                )
                if kind == 'labels':
                    can_use_labels = False
                failed += 1
                take_failed = True
                continue

            if kind == 'labels':
                m = _LABELS_RE.search(stdout)
                if m:
                    if take.get('sets') is None:
                        take['sets'] = int(m.group(1))
                    anchors = int(m.group(2))
                    interpolated = int(m.group(3))
                elif _NO_ANCHORS_RE.search(stdout):
                    anchors = 0
                    interpolated = 0
                    can_use_labels = False
            elif kind == 'export':
                m = _EXPORT_RE.search(stdout)
                if m:
                    views = int(m.group(1))

        take['anchors'] = anchors
        take['interpolated'] = interpolated
        take['views'] = views
        take['processed'] = not take_failed

        summary_rows.append(
            f"{take_base} ({role}): sets={take.get('sets')}, anchors={anchors}, "
            f"interpolated={interpolated}, views={views}"
        )

        if role == 'bench':
            bench_entries.append({'name': take_base, 'path': take_path, 'role': 'positive'})
        elif role == 'negative':
            bench_entries.append({'name': take_base, 'path': take_path, 'role': 'negative'})

    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(session, f, indent=2, ensure_ascii=False)
        f.write('\n')
    os.replace(tmp, path)

    print(f"Session {session.get('session', '')} summary:")
    for row in summary_rows:
        print(f'  {row}')

    if bench_entries:
        print('\nbench/takes.json entries (bench and negative takes):')
        print(json.dumps(bench_entries, indent=2, ensure_ascii=False))

    session['_failed_steps'] = failed
    return session


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Process a finished collect session.')
    ap.add_argument('session', help='Path to session.json or its session directory')
    ap.add_argument('--export-root', default=None, help='Export root (default: ~/fip-nn)')
    args = ap.parse_args(argv)
    session = run(args.session, export_root=args.export_root)
    return 1 if session.get('_failed_steps') else 0


if __name__ == '__main__':
    raise SystemExit(main())

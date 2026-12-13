from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from fip.collect.process import plan_processing, run


def _sample_session() -> dict:
    return {
        'session': '20261214-1012-base',
        'scenario': 'base',
        'started': '2026-12-14T10:12:00+01:00',
        'ended': '2026-12-14T10:18:00+01:00',
        'phase': 'done',
        'steps': [
            {
                'id': 'flash-hand',
                'instruction': 'Drž telefon',
                'phone': 'flash',
                'seconds': 60,
                'record': True,
                'labels': 'flash',
                'role': 'train',
                'takes': [
                    {
                        'name': '20261214-1012-base-flash-hand',
                        'take': '/rec/20261214-101203-discarded',
                        'ok': True,
                        'sets': 100,
                        'message': 'ok',
                        'discarded': True,
                        'role': 'train',
                        'labels': 'flash',
                        'started': 1.0,
                        'ended': 61.0,
                    },
                    {
                        'name': '20261214-1012-base-flash-hand',
                        'take': '/rec/20261214-101310-failed',
                        'ok': False,
                        'sets': None,
                        'message': 'no end after 75 s',
                        'discarded': False,
                        'role': 'train',
                        'labels': 'flash',
                        'started': 70.0,
                        'ended': 145.0,
                    },
                    {
                        'name': '20261214-1012-base-flash-hand',
                        'take': '/rec/20261214-101500-kept-train',
                        'ok': True,
                        'sets': 1180,
                        'message': 'ok',
                        'discarded': False,
                        'role': 'train',
                        'labels': 'flash',
                        'started': 150.0,
                        'ended': 210.0,
                    },
                ],
            },
            {
                'id': 'free-apps',
                'instruction': 'Vlastní aplikace',
                'phone': 'free',
                'seconds': 60,
                'record': True,
                'labels': 'tracker',
                'role': 'bench',
                'takes': [
                    {
                        'name': '20261214-1012-base-free-apps',
                        'take': '/rec/20261214-101620-kept-bench',
                        'ok': True,
                        'sets': 1190,
                        'message': 'ok',
                        'discarded': False,
                        'role': 'bench',
                        'labels': 'tracker',
                        'started': 220.0,
                        'ended': 280.0,
                    },
                ],
            },
            {
                'id': 'no-phone',
                'instruction': 'Bez telefonu',
                'phone': 'none',
                'seconds': 40,
                'record': True,
                'labels': 'none',
                'role': 'negative',
                'takes': [
                    {
                        'name': '20261214-1012-base-no-phone',
                        'take': '/rec/20261214-101730-kept-neg',
                        'ok': True,
                        'sets': 790,
                        'message': 'ok',
                        'discarded': False,
                        'role': 'negative',
                        'labels': 'none',
                        'started': 290.0,
                        'ended': 330.0,
                    },
                ],
            },
        ],
    }


def _tool_of(cmd: list[str]) -> str:
    for part in cmd:
        if part.endswith(('nn_labels.py', 'nn_check.py', 'nn_export.py')):
            return os.path.basename(part)
    return ''


def test_only_kept_train_takes_are_exported():
    cmds = plan_processing(_sample_session())
    assert cmds
    for cmd in cmds:
        assert cmd[:6] == ['nice', '-n', '19', 'ionice', '-c', '3']

    export_cmds = [c for c in cmds if _tool_of(c) == 'nn_export.py']
    assert len(export_cmds) == 1
    export_cmd = export_cmds[0]
    assert '--quality' in export_cmd
    assert export_cmd[export_cmd.index('--quality') + 1] == '85'
    assert os.path.expanduser('~/fip-nn/20261214-1012-base') in export_cmd
    assert '/rec/20261214-101500-kept-train' in export_cmd

    all_joined = ' '.join(' '.join(c) for c in cmds)
    assert '/rec/20261214-101203-discarded' not in all_joined
    assert '/rec/20261214-101310-failed' not in all_joined
    export_joined = ' '.join(' '.join(c) for c in export_cmds)
    assert '/rec/20261214-101620-kept-bench' not in export_joined
    assert '/rec/20261214-101730-kept-neg' not in export_joined


def test_flash_labels_use_flash_flag():
    cmds = plan_processing(_sample_session())
    label_cmds = [c for c in cmds if _tool_of(c) == 'nn_labels.py']
    by_take = {
        next(arg for arg in c if arg.startswith('/rec/')): c
        for c in label_cmds
    }
    assert '--flash' in by_take['/rec/20261214-101500-kept-train']
    assert '--flash' not in by_take['/rec/20261214-101620-kept-bench']

    check_cmds = [c for c in cmds if _tool_of(c) == 'nn_check.py']
    check_outs = [c[-1] for c in check_cmds]
    assert '/rec/20261214-101500-kept-train/check.jpg' in check_outs
    assert '/rec/20261214-101620-kept-bench/check.jpg' in check_outs


def test_none_labels_skip_labelling():
    cmds = plan_processing(_sample_session())
    for cmd in cmds:
        assert '/rec/20261214-101730-kept-neg' not in cmd


@dataclass
class _FakeCompleted:
    returncode: int
    stdout: str
    stderr: str = ''


def test_run_writes_summary_and_prints_bench_entries(tmp_path: Path, capsys):
    sess = _sample_session()
    session_path = tmp_path / 'session.json'
    session_path.write_text(json.dumps(sess), encoding='utf-8')

    ran: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> _FakeCompleted:
        ran.append(cmd)
        tool = _tool_of(cmd)
        if tool == 'nn_labels.py':
            if '/rec/20261214-101500-kept-train' in cmd:
                return _FakeCompleted(
                    0,
                    '20261214-101500-kept-train: 1180 sets, 310 anchors, 190 interpolated, scale 0.905 -> /rec/.../labels.jsonl\n',
                )
            return _FakeCompleted(
                0,
                '20261214-101620-kept-bench: 1190 sets, 420 anchors, 85 interpolated, scale 0.910 -> /rec/.../labels.jsonl\n',
            )
        if tool == 'nn_check.py':
            return _FakeCompleted(0, '')
        if tool == 'nn_export.py':
            return _FakeCompleted(
                0,
                '20261214-101500-kept-train: 940 positive, 12 negative views\n',
            )
        raise AssertionError(f'unexpected cmd: {cmd}')

    run(str(session_path), runner=fake_runner)

    assert len(ran) == 5  # train: label+check+export; bench: label+check; negative: skipped

    updated = json.loads(session_path.read_text(encoding='utf-8'))
    train_take = updated['steps'][0]['takes'][2]
    assert train_take['anchors'] == 310
    assert train_take['interpolated'] == 190
    assert train_take['views'] == 940

    bench_take = updated['steps'][1]['takes'][0]
    assert bench_take['anchors'] == 420
    assert bench_take['interpolated'] == 85
    assert bench_take['views'] is None

    out = capsys.readouterr().out
    assert '/rec/20261214-101620-kept-bench' in out
    assert '/rec/20261214-101730-kept-neg' in out
    assert 'positive' in out
    assert 'negative' in out


def test_run_skips_check_and_export_when_no_anchors(tmp_path: Path):
    sess = {
        'session': '20261214-1100-tiny',
        'scenario': 'tiny',
        'steps': [
            {
                'id': 's1',
                'role': 'train',
                'labels': 'flash',
                'takes': [
                    {
                        'name': 't1',
                        'take': '/rec/t1',
                        'ok': True,
                        'sets': 50,
                        'message': 'ok',
                        'discarded': False,
                        'role': 'train',
                        'labels': 'flash',
                        'started': 1.0,
                        'ended': 2.0,
                    },
                ],
            },
        ],
    }
    session_path = tmp_path / 'session.json'
    session_path.write_text(json.dumps(sess), encoding='utf-8')

    ran: list[str] = []

    def fake_runner(cmd: list[str]) -> _FakeCompleted:
        ran.append(_tool_of(cmd))
        return _FakeCompleted(0, '/rec/t1: no anchors\n')

    run(str(session_path), runner=fake_runner)

    assert ran == ['nn_labels.py']
    updated = json.loads(session_path.read_text(encoding='utf-8'))
    take = updated['steps'][0]['takes'][0]
    assert take['anchors'] == 0
    assert take['interpolated'] == 0
    assert take['views'] is None


def test_rerun_does_not_export_again_and_failures_show(tmp_path: Path, monkeypatch):
    # Roborev (b4c7630): nn_export appends to the export's manifest, so a second run must not
    # export a take again; a failed step must make main() return non-zero
    from fip.collect import process as proc

    session_path = tmp_path / 'session.json'
    session_path.write_text(json.dumps(_sample_session()), encoding='utf-8')
    ran: list[list[str]] = []

    def ok_runner(cmd):
        ran.append(cmd)
        tool = _tool_of(cmd)
        if tool == 'nn_labels.py':
            return _FakeCompleted(0, 'x: 10 sets, 5 anchors, 2 interpolated, scale 0.9 -> l\n')
        if tool == 'nn_export.py':
            return _FakeCompleted(0, 'x: 9 positive, 0 negative views\n')
        return _FakeCompleted(0, '')

    run(str(session_path), runner=ok_runner)
    first = len([c for c in ran if _tool_of(c) == 'nn_export.py'])
    run(str(session_path), runner=ok_runner)
    assert first == 1
    assert len([c for c in ran if _tool_of(c) == 'nn_export.py']) == 1

    session_path.write_text(json.dumps(_sample_session()), encoding='utf-8')
    monkeypatch.setattr(proc, '_default_runner', lambda cmd: _FakeCompleted(1, '', 'boom'))
    assert proc.main([str(session_path)]) == 1

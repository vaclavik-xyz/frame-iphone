from __future__ import annotations

import json
import os
import sys
from unittest import mock

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import qwen_qa  # noqa: E402


def test_extract_json_handles_fences_and_prose():
    assert qwen_qa.extract_json('{"verdict": "good", "reason": "ok"}') == {
        'verdict': 'good', 'reason': 'ok',
    }
    assert qwen_qa.extract_json('```json\n{"verdict": "bad"}\n```') == {'verdict': 'bad'}
    assert qwen_qa.extract_json('Result: {"phone_visible": true}') == {'phone_visible': True}
    with pytest.raises(ValueError):
        qwen_qa.extract_json('no json here')


def test_contiguous_intervals():
    assert qwen_qa.contiguous_intervals([], 10) == []
    assert qwen_qa.contiguous_intervals([0, 10, 20, 50, 60], 10) == [[0, 20], [50, 60]]
    assert qwen_qa.contiguous_intervals([15], 10) == [[15, 15]]


def test_render_label_crop_returns_jpeg():
    img = np.full((240, 320), 100, dtype=np.uint8)
    corners = [[80, 60], [160, 60], [160, 180], [80, 180]]
    jpg = qwen_qa.render_label_crop(img, corners, src='interp')
    assert jpg[:2] == b'\xff\xd8'
    decoded = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[0] > 0 and decoded.shape[1] > 0


def test_audit_manifest_writes_clean_and_resumes(tmp_path):
    img_dir = tmp_path / 'img'
    img_dir.mkdir()
    img = np.full((200, 200), 80, dtype=np.uint8)
    for name in ('a.jpg', 'b.jpg', 'c.jpg'):
        cv2.imwrite(str(img_dir / name), img)

    rows = [
        {'file': 'img/a.jpg', 'take': 't1', 'i': 1, 'src': 'interp',
         'corners': [[20, 20], [80, 20], [80, 120], [20, 120]]},
        {'file': 'img/b.jpg', 'take': 't1', 'i': 2, 'src': 'interp',
         'corners': [[20, 20], [80, 20], [80, 120], [20, 120]]},
        {'file': 'img/c.jpg', 'take': 't1', 'i': 3, 'src': 'neg', 'corners': None},
    ]
    (tmp_path / 'manifest.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8',
    )

    replies = iter([
        {'verdict': 'good', 'reason': 'aligned'},
        {'verdict': 'bad', 'reason': 'no phone'},
    ])
    with mock.patch.object(qwen_qa, 'call_vision', side_effect=lambda *a, **kw: next(replies)) as m:
        rc = qwen_qa.main(['audit-manifest', str(tmp_path), '--workers', '1', '--write-clean'])
        assert rc == 0
        assert m.call_count == 2

    clean_lines = [
        json.loads(line)
        for line in (tmp_path / 'manifest.clean.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    assert [r['file'] for r in clean_lines] == ['img/a.jpg', 'img/c.jpg']

    # Second run should resume and make zero new API calls
    with mock.patch.object(qwen_qa, 'call_vision') as m2:
        rc = qwen_qa.main(['audit-manifest', str(tmp_path), '--workers', '1'])
        assert rc == 0
        assert m2.call_count == 0


def test_audit_retries_failed_calls_on_the_next_run(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / 'a.jpg'), np.full((64, 64), 128, np.uint8))
    item = {'file': 'a.jpg', 'take': 't', 'i': 0, 'src': 'anchor',
            'corners': [[10, 10], [50, 10], [50, 50], [10, 50]]}
    (tmp_path / 'manifest.jsonl').write_text(json.dumps(item) + '\n')
    calls = []

    def down(*a, **k):
        calls.append('down')
        raise OSError('tunnel down')

    def up(*a, **k):
        calls.append('up')
        return {'verdict': 'good', 'reason': ''}

    monkeypatch.setattr(qwen_qa, 'call_vision', down)
    qwen_qa.main(['audit-manifest', str(tmp_path)])
    monkeypatch.setattr(qwen_qa, 'call_vision', up)
    qwen_qa.main(['audit-manifest', str(tmp_path)])
    assert calls == ['down', 'up']
    last = [json.loads(line) for line in (tmp_path / 'qwen_audit.jsonl').read_text().splitlines()][-1]
    assert last['verdict'] == 'good'

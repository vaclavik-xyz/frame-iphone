from __future__ import annotations

import json
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from fip.collect.scenario import Scenario, Step
from fip.collect.server import (
    HandsLogger,
    RecordShRecorder,
    make_server,
)
from fip.collect.session import RecordResult, Session
from fip.sources.recording import SET_HDR, SET_MAGIC


class _FakeClock:
    def __init__(self, start: float = 0.0):
        self._lock = threading.Lock()
        self.t = start

    def __call__(self) -> float:
        with self._lock:
            return self.t

    def advance(self, dt: float) -> None:
        with self._lock:
            self.t += dt


class _StubRecorder:
    def __init__(self, auto_finish: bool = False):
        self.starts: list[tuple[str, float, str]] = []
        self.auto_finish = auto_finish
        self._done = False
        self._lock = threading.Lock()

    def start(self, name: str, seconds: float, note: str) -> None:
        with self._lock:
            self.starts.append((name, seconds, note))
            self._done = self.auto_finish

    def poll(self) -> RecordResult | None:
        with self._lock:
            if not self._done:
                return None
            self._done = False
            name = self.starts[-1][0]
            return RecordResult(ok=True, sets=42, message='ok', take=f'/tmp/{name}')


class _StubPopen:
    def __init__(self, returncode: int, stdout: str, stderr: str, polls_before_done: int = 1):
        self._rc = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._remaining = polls_before_done
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self._remaining > 0:
            self._remaining -= 1
            return None
        self.returncode = self._rc
        return self._rc

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        self.returncode = self._rc
        return self._stdout, self._stderr


def _http_json(url: str, method: str = 'GET', body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode('utf-8'))


def _scenario() -> Scenario:
    return Scenario(
        name='srv',
        steps=[
            Step(
                id='step1',
                instruction='Krok 1',
                phone='flash',
                seconds=10,
                record=True,
                labels='flash',
                role='train',
            ),
        ],
    )


def _start_test_server(tmp_path: Path, recorder=None, clock=None, countdown_s: float = 3.0):
    web_dir = tmp_path / 'web'
    web_dir.mkdir(exist_ok=True)
    (web_dir / 'index.html').write_text('<html><body>collect</body></html>', encoding='utf-8')
    out_dir = tmp_path / 'out'
    rec = recorder if recorder is not None else _StubRecorder()
    clk = clock if clock is not None else _FakeClock(100.0)
    sess = Session(_scenario(), rec, str(out_dir), clock=clk, countdown_s=countdown_s)
    srv = make_server(sess, str(web_dir), '127.0.0.1', 0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
    thread.start()
    host, port = srv.server_address[:2]
    base_url = f'http://{host}:{port}'
    return srv, thread, base_url, sess, rec, clk, out_dir


def test_state_and_action_roundtrip(tmp_path):
    srv, thread, url, _, _, _, out_dir = _start_test_server(tmp_path)
    try:
        # Static root serves index.html
        with urllib.request.urlopen(f'{url}/', timeout=5) as resp:
            assert resp.status == 200
            assert b'collect' in resp.read()

        status, st = _http_json(f'{url}/state')
        assert status == 200
        assert st['phase'] == 'ready'
        assert isinstance(st['server_time'], float)

        status, st = _http_json(f'{url}/action', method='POST', body={'action': 'start'})
        assert status == 200
        assert st['phase'] == 'countdown'
        assert isinstance(st['server_time'], float)

        status, resp = _http_json(
            f'{url}/phone-log',
            method='POST',
            body={'t': 1234.5, 'mode': 'flash', 'content': 'white'},
        )
        assert status == 200
        lines = (out_dir / 'phone-log.jsonl').read_text(encoding='utf-8').splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry['mode'] == 'flash'
        assert entry['content'] == 'white'
        assert isinstance(entry['received'], float)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def test_wrong_phase_is_409(tmp_path):
    srv, thread, url, _, _, _, _ = _start_test_server(tmp_path)
    try:
        status, body = _http_json(f'{url}/action', method='POST', body={'action': 'next'})
        assert status == 409
        assert 'error' in body
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def test_double_start_starts_one_recording(tmp_path):
    rec = _StubRecorder()
    clk = _FakeClock(10.0)
    srv, thread, url, _, _, _, _ = _start_test_server(
        tmp_path, recorder=rec, clock=clk, countdown_s=0.1,
    )
    try:
        barrier = threading.Barrier(2)
        results: list[int] = []
        results_lock = threading.Lock()

        def send_start():
            barrier.wait()
            code, _ = _http_json(f'{url}/action', method='POST', body={'action': 'start'})
            with results_lock:
                results.append(code)

        t1 = threading.Thread(target=send_start)
        t2 = threading.Thread(target=send_start)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert sorted(results) == [200, 409]

        # Advance clock past countdown and wait for the 50 ms ticker thread to start recording
        clk.advance(0.2)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not rec.starts:
            time.sleep(0.02)
        assert len(rec.starts) == 1
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def _write_fake_sets_bin(take_dir: Path, n_sets: int) -> None:
    take_dir.mkdir(parents=True, exist_ok=True)
    record_size = SET_HDR.size + 4
    with open(take_dir / 'sets.bin', 'wb') as f:
        for _ in range(n_sets):
            f.write(SET_HDR.pack(SET_MAGIC + b'\0', 0, record_size))
            f.write(b'\0' * 4)


def test_record_sh_output_parsed(tmp_path):
    take_ok = tmp_path / '20261214-101200-base-flash-hand'
    _write_fake_sets_bin(take_ok, 7)

    launched: list[tuple[list[str], dict[str, str]]] = []

    def popen_ok(cmd, **kwargs):
        launched.append((cmd, kwargs.get('env', {})))
        return _StubPopen(
            returncode=0,
            stdout=f'{take_ok} (18M, ft-hands exit 0)\n',
            stderr='',
            polls_before_done=1,
        )

    rec = RecordShRecorder(script='/fake/record.sh', popen=popen_ok)
    rec.start('base-flash-hand', 60.0, 'Drž telefon')
    assert launched[0][0] == ['/fake/record.sh', 'base-flash-hand', '60', 'Drž telefon']
    assert launched[0][1]['FIP_RECORD_HZ'] == '20'
    assert rec.poll() is None
    res = rec.poll()
    assert res is not None
    assert res.ok is True
    assert res.take == str(take_ok)
    assert res.sets == 7

    # Timeout case ("no end after")
    take_bad = tmp_path / '20261214-101500-base-flash-hand'

    def popen_timeout(cmd, **kwargs):
        return _StubPopen(
            returncode=0,
            stdout=f'{take_bad} (4.0K, ft-hands exit 124)\n',
            stderr='record.sh: no end after 75 s (are the cameras running? is the headset worn?)\n',
            polls_before_done=0,
        )

    rec_bad = RecordShRecorder(script='/fake/record.sh', popen=popen_timeout)
    rec_bad.start('base-flash-hand', 60.0, 'Drž telefon')
    res_bad = rec_bad.poll()
    assert res_bad is not None
    assert res_bad.ok is False
    assert 'no end after' in res_bad.message
    assert res_bad.take == str(take_bad)
    assert res_bad.sets is None

    # Non-zero record.sh exit
    def popen_die(cmd, **kwargs):
        return _StubPopen(
            returncode=1,
            stdout='',
            stderr='record.sh: SteamVR is not running\n',
            polls_before_done=0,
        )

    rec_die = RecordShRecorder(script='/fake/record.sh', popen=popen_die)
    rec_die.start('base-flash-hand', 60.0, 'Drž telefon')
    res_die = rec_die.poll()
    assert res_die is not None
    assert res_die.ok is False
    assert 'SteamVR is not running' in res_die.message
    assert res_die.take is None


def test_cli_refuses_when_live_running(monkeypatch, tmp_path, capsys):
    from fip.collect import server as srv_mod

    monkeypatch.setattr(srv_mod, 'is_live_running', lambda: True)
    rc = srv_mod.main([str(tmp_path / 'unused.json')])
    assert rc == 1
    assert 'fip.live' in capsys.readouterr().err


def test_missing_panel_warns_and_continues(capsys, monkeypatch):
    import sys
    from fip.collect import server as srv_mod

    monkeypatch.setitem(sys.modules, 'fip.collect.panel', None)    # as if the module weren't there
    stop = threading.Event()
    t = srv_mod._start_panel('http://127.0.0.1:8765/state', stop)
    assert t is None
    assert 'panel' in capsys.readouterr().err.lower()


def test_hands_logger_writes_jsonl(tmp_path):
    import numpy as np
    from fip.hands import Hand, Hands

    pts = np.zeros((21, 3), dtype=float)
    pts[0] = [0.1, 0.2, 0.3]

    class _FakeHandsReader:
        def __init__(self):
            self.n = 0

        def read(self):
            self.n += 1
            return Hands(capture_ns=1000 + self.n, hands=[Hand(1, True, True, 0.9, pts)])

    out = tmp_path / 'hands.jsonl'
    logger = HandsLogger(reader=_FakeHandsReader(), interval_s=0.005)
    logger.start(str(out))
    time.sleep(0.05)
    logger.stop()

    lines = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert len(lines) >= 2
    assert 't_ns' in lines[0]
    assert lines[0]['hands'][0]['id'] == 1
    assert len(lines[0]['hands'][0]['palm']) == 3

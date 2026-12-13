"""HTTP server, frame/record.sh recorder, and optional hands logger for collect sessions.

Exposes the Session state machine over LAN HTTP so the iPhone acts as controller and screen
content while the headset panel renders the same state.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from ..hands import HandsReader
from ..sources.recording import index_sets, set_files
from .scenario import load_scenario
from .session import ActionRefused, RecordResult, Session

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RECORD_SH = os.path.join(REPO_ROOT, 'frame', 'record.sh')
DEFAULT_WEB_DIR = os.path.join(REPO_ROOT, 'frame', 'collect', 'web')

_RECORD_SUMMARY_RE = re.compile(r'^(.+?)\s+\(([^,]+),\s*ft-hands exit (-?\d+)\)$')


class HandsLogger:
    """Polls Frametop's shared-memory hand output into a take's hands.jsonl while recording."""

    def __init__(self, reader: HandsReader | None = None, interval_s: float = 0.02):
        self._reader = reader if reader is not None else HandsReader()
        self._interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, path: str) -> None:
        """Start polling hands into ``path`` in a background daemon thread."""
        self.stop()
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(path,), name='collect-hands-logger', daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background polling thread and wait for the file to flush."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self, path: str) -> None:
        last_t_ns: int | None = None
        with open(path, 'w', encoding='utf-8') as f:
            while not self._stop.is_set():
                hands = self._reader.read()
                if hands is not None and hands.capture_ns != last_t_ns:
                    last_t_ns = hands.capture_ns
                    entry = {
                        't_ns': hands.capture_ns,
                        'hands': [
                            {
                                'id': h.id,
                                'right': h.right,
                                'stereo': h.stereo,
                                'confidence': h.confidence,
                                'palm': h.palm.tolist(),
                                'pts': h.pts.tolist(),
                            }
                            for h in hands.hands
                        ],
                    }
                    f.write(json.dumps(entry) + '\n')
                    f.flush()
                self._stop.wait(self._interval_s)


def _count_take_sets(take_dir: str | None) -> int | None:
    if not take_dir or not os.path.isdir(take_dir):
        return None
    try:
        files = set_files(take_dir)
        if not files:
            return None
        return sum(len(index_sets(p)) for p in files)
    except OSError:
        return None


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ''


def parse_record_sh_output(returncode: int, stdout: str, stderr: str) -> RecordResult:
    """Interpret frame/record.sh exit code, stdout summary line, and stderr."""
    last_out = _last_nonempty_line(stdout)
    match = _RECORD_SUMMARY_RE.match(last_out)
    take = match.group(1).strip() if match else None
    size = match.group(2).strip() if match else None
    ft_rc = int(match.group(3)) if match else None

    sets = _count_take_sets(take)

    timeout_line = next(
        (line.strip() for line in stderr.splitlines() if 'no end after' in line),
        None,
    )
    if timeout_line is not None:
        return RecordResult(ok=False, sets=sets, message=timeout_line, take=take)

    if returncode != 0:
        msg = _last_nonempty_line(stderr) or last_out or f'record.sh exited with {returncode}'
        return RecordResult(ok=False, sets=sets, message=msg, take=take)

    if match is None:
        msg = _last_nonempty_line(stderr) or last_out or 'unexpected record.sh output'
        return RecordResult(ok=False, sets=sets, message=msg, take=take)

    if ft_rc != 0:
        msg = _last_nonempty_line(stderr) or f'ft-hands exit {ft_rc}'
        return RecordResult(ok=False, sets=sets, message=msg, take=take)

    return RecordResult(ok=True, sets=sets, message=f'{size}, ft-hands exit 0', take=take)


class RecordShRecorder:
    """Runs frame/record.sh as a subprocess with FIP_RECORD_HZ=20 and parses its result."""

    def __init__(
        self,
        script: str = DEFAULT_RECORD_SH,
        record_hz: int = 20,
        hands_logger: HandsLogger | None = None,
        popen: Callable[..., Any] = subprocess.Popen,
    ):
        self.script = script
        self.record_hz = int(record_hz)
        self._hands_logger = hands_logger
        self._popen = popen
        self._proc: Any = None
        self._hands_tmp: str | None = None

    def start(self, name: str, seconds: float, note: str) -> None:
        if self._proc is not None:
            raise RuntimeError('a recording is already in progress')
        cmd = [self.script, name, str(int(round(seconds))), note]
        env = {**os.environ, 'FIP_RECORD_HZ': str(self.record_hz)}
        self._proc = self._popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        if self._hands_logger is not None:
            fd, tmp_path = tempfile.mkstemp(prefix='fip-hands-', suffix='.jsonl')
            os.close(fd)
            self._hands_tmp = tmp_path
            self._hands_logger.start(tmp_path)

    def poll(self) -> RecordResult | None:
        if self._proc is None:
            return None
        if self._proc.poll() is None:
            return None
        proc = self._proc
        self._proc = None
        stdout, stderr = proc.communicate()
        res = parse_record_sh_output(proc.returncode, stdout or '', stderr or '')
        self._finish_hands(res.take)
        return res

    def _finish_hands(self, take: str | None) -> None:
        if self._hands_logger is None or self._hands_tmp is None:
            return
        tmp = self._hands_tmp
        self._hands_tmp = None
        self._hands_logger.stop()
        try:
            if take and os.path.isdir(take):
                shutil.move(tmp, os.path.join(take, 'hands.jsonl'))
            elif os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


class FakeTimeRecorder:
    """In-memory recorder for --fake-recorder dry runs without a headset."""

    def __init__(self, out_dir: str, clock: Callable[[], float] = time.monotonic):
        self._out_dir = out_dir
        self._clock = clock
        self._name: str | None = None
        self._seconds = 0.0
        self._end: float | None = None

    def start(self, name: str, seconds: float, note: str) -> None:
        self._name = name
        self._seconds = seconds
        self._end = self._clock() + seconds

    def poll(self) -> RecordResult | None:
        if self._end is None or self._clock() < self._end:
            return None
        name = self._name or 'fake'
        sets = max(1, int(round(self._seconds * 20)))
        self._end = None
        self._name = None
        return RecordResult(
            ok=True,
            sets=sets,
            message='fake',
            take=os.path.join(self._out_dir, f'fake-{name}'),
        )


class CollectHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that drives Session.tick() in the background under a lock."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: Session,
        web_dir: str,
        tick_interval_s: float = 0.05,
    ):
        self.session = session
        self.session_lock = threading.Lock()
        self.web_dir = os.path.realpath(web_dir)
        self._tick_interval_s = float(tick_interval_s)
        self._stop_tick = threading.Event()
        super().__init__(server_address, _CollectHandler)
        self._ticker = threading.Thread(
            target=self._tick_loop, name='collect-session-ticker', daemon=True,
        )
        self._ticker.start()

    def _tick_loop(self) -> None:
        while not self._stop_tick.is_set():
            with self.session_lock:
                self.session.tick()
            self._stop_tick.wait(self._tick_interval_s)

    def server_close(self) -> None:
        self._stop_tick.set()
        if hasattr(self, '_ticker') and self._ticker.is_alive():
            self._ticker.join(timeout=2.0)
        super().server_close()


class _CollectHandler(BaseHTTPRequestHandler):
    server: CollectHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Silence per-request polling logs; startup and errors print directly.
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Any:
        length_hdr = self.headers.get('Content-Length')
        try:
            length = int(length_hdr) if length_hdr is not None else 0
        except ValueError as exc:
            raise ValueError('invalid Content-Length') from exc
        raw = self.rfile.read(max(0, length))
        return json.loads(raw.decode('utf-8'))

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == '/state':
            with self.server.session_lock:
                st = self.server.session.state()
            st['server_time'] = time.time()
            self._send_json(200, st)
            return

        rel = 'index.html' if path == '/' else path.lstrip('/')
        target = os.path.realpath(os.path.join(self.server.web_dir, rel))
        web_root = self.server.web_dir
        if not (target == web_root or target.startswith(web_root + os.sep)) or not os.path.isfile(target):
            self._send_json(404, {'error': 'not found'})
            return

        ctype, _ = mimetypes.guess_type(target)
        if ctype is None:
            ctype = 'application/octet-stream'
        if ctype.startswith('text/') or ctype in ('application/javascript', 'application/json'):
            ctype = f'{ctype}; charset=utf-8'
        with open(target, 'rb') as f:
            data = f.read()
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path not in ('/action', '/phone-log'):
            self._send_json(404, {'error': 'not found'})
            return
        try:
            body = self._read_json_body()
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(400, {'error': f'invalid JSON body: {exc}'})
            return

        if path == '/action':
            if not isinstance(body, dict) or not isinstance(body.get('action'), str):
                self._send_json(400, {'error': 'missing string "action"'})
                return
            act = body['action']
            with self.server.session_lock:
                try:
                    st = self.server.session.action(act)
                except ActionRefused as exc:
                    cur = self.server.session.state()
                    cur['server_time'] = time.time()
                    self._send_json(409, {'error': str(exc), 'state': cur})
                    return
            st['server_time'] = time.time()
            self._send_json(200, st)
            return

        # /phone-log
        now = time.time()
        records: list[dict[str, Any]] = []
        if isinstance(body, dict):
            records.append({**body, 'received': now})
        elif isinstance(body, list):
            for item in body:
                if isinstance(item, dict):
                    records.append({**item, 'received': now})
                else:
                    records.append({'data': item, 'received': now})
        else:
            records.append({'data': body, 'received': now})

        log_path = os.path.join(self.server.session.out_dir, 'phone-log.jsonl')
        with self.server.session_lock:
            with open(log_path, 'a', encoding='utf-8') as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        self._send_json(200, {'ok': True, 'server_time': now})


def make_server(session: Session, web_dir: str, host: str, port: int) -> ThreadingHTTPServer:
    """Create the session HTTP server serving web_dir and driving session.tick()."""
    return CollectHTTPServer((host, port), session, web_dir)


def find_lan_ip() -> str:
    """First global IPv4 address not on a tailscale interface (matching frame/flash.sh)."""
    try:
        out = subprocess.check_output(
            ['ip', '-4', '-o', 'addr', 'show', 'scope', 'global'],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f'cannot query home-network address: {exc}') from exc

    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        iface = parts[1]
        if iface.startswith('tailscale'):
            continue
        ip = parts[3].split('/', 1)[0]
        if ip:
            return ip
    raise RuntimeError('no home-network address found')


def is_live_running() -> bool:
    """True if fip.live is running (cannot match itself via [f]ip.live)."""
    try:
        res = subprocess.run(
            ['pgrep', '-f', '[f]ip.live'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return False
    return res.returncode == 0


def _start_panel(state_url: str, stop: threading.Event) -> threading.Thread | None:
    try:
        from .panel import run_panel
    except ImportError as exc:
        print(
            f'collect: headset panel unavailable ({exc}); continuing without panel',
            file=sys.stderr,
        )
        return None
    thread = threading.Thread(
        target=run_panel, args=(state_url, stop), name='collect-panel', daemon=True,
    )
    thread.start()
    return thread


def _unique_session_dir(out_root: str, scenario_name: str) -> tuple[str, str]:
    base_id = f"{time.strftime('%Y%m%d-%H%M')}-{scenario_name}"
    out_dir = os.path.join(out_root, base_id)
    if not os.path.exists(out_dir):
        return base_id, out_dir
    base_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{scenario_name}"
    out_dir = os.path.join(out_root, base_id)
    return base_id, out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Run a guided data-collection session server.')
    ap.add_argument('scenario', help='Path to scenario JSON file')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--out', default='~/frame-iphone-sessions')
    ap.add_argument('--hands', action='store_true', help='Log ft-hands into each take')
    ap.add_argument('--no-panel', action='store_true', help='Do not start the headset OpenVR panel')
    ap.add_argument('--fake-recorder', action='store_true', help='Simulate recordings without record.sh')
    ap.add_argument('--host', default=None, help='Bind address (default: Frame LAN IPv4)')
    ap.add_argument('--web-dir', default=DEFAULT_WEB_DIR, help='Directory with the phone page')
    args = ap.parse_args(argv)

    if is_live_running():
        print('collect: fip.live is running; stop it before starting a session', file=sys.stderr)
        return 1

    scenario = load_scenario(args.scenario)
    out_root = os.path.expanduser(args.out)
    session_id, out_dir = _unique_session_dir(out_root, scenario.name)

    if args.fake_recorder:
        recorder: Any = FakeTimeRecorder(out_dir)
    else:
        hands_logger = HandsLogger() if args.hands else None
        recorder = RecordShRecorder(hands_logger=hands_logger)

    session = Session(scenario, recorder, out_dir, session_id=session_id)

    try:
        host = args.host or find_lan_ip()
    except RuntimeError as exc:
        print(f'collect: {exc}', file=sys.stderr)
        return 1

    srv = make_server(session, args.web_dir, host, args.port)
    actual_port = srv.server_address[1]
    phone_url = f'http://{host}:{actual_port}/'
    state_url = f'http://{host}:{actual_port}/state'

    panel_stop = threading.Event()
    panel_thread = None if args.no_panel else _start_panel(state_url, panel_stop)

    print(f'open {phone_url} on the iPhone', flush=True)
    print(f'session: {out_dir}', flush=True)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        panel_stop.set()
        srv.shutdown()
        srv.server_close()
        if panel_thread is not None:
            panel_thread.join(timeout=2.0)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

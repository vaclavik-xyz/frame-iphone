"""The phone's IMU on the Frame: UDP receiver, clock sync, sample buffer, raw log, recorder.

The FrameMotion app streams CoreMotion samples (docs/imu.md, wire protocol v1 in
``fip.imu_proto``) stamped on the phone's clock (seconds since boot). The Frame pings the
phone about 10 times a second; each PONG gives one NTP-style reading of the offset
between the two clocks and its round trip. ``fit_clock`` turns those readings into a
linear map phone time -> Frame CLOCK_MONOTONIC (offset and drift), robust to Wi-Fi
jitter: of each 2 s bin only the reading with the shortest round trip counts, and only
bins whose shortest round trip is near the overall shortest. That is the one place the
clock offset is estimated (live: the last 60 s of pings; offline: a whole take).

``ImuBuffer`` keeps the samples (in the phone's clock, so a refined clock fit applies to
all of them) and hands out windows of them in Frame time, as the fusion
(``fip.fusion.ImuPoseFilter``) needs. ``ImuReceiver`` is the thread that receives,
answers nothing but sends the pings, and keeps statistics (rate, loss from sequence gaps,
clock fit). ``RawLog`` writes every datagram in and out with its CLOCK_MONOTONIC time
(``imu.bin``: ``fip.sources.imu`` reads it back and re-fits the clock over the whole take).

usage (on the Frame, project venv):
    python -m fip.imu record OUT.bin [--seconds N] [--port 38800]   # frame/record.sh FIP_IMU=1
"""
from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np

from . import imu_proto as P


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


# ---- clock sync ---------------------------------------------------------------------------

@dataclass
class ClockFit:
    """Frame time = phone time + offset, the offset linear in Frame time:
    offset(f) = offset_ns + drift * (f - ref_ns). Every quantity in ns of Frame time."""

    offset_ns: float
    ref_ns: int
    drift: float = 0.0          # d(offset)/d(frame time); 1e-6 is 1 ppm
    rtt_ns: float = 0.0         # the shortest round trip used: the offset is within +- rtt/2
    n: int = 0                  # readings used (one per bin)
    resid_ns: float = 0.0       # rms of those readings about the line
    span_s: float = 0.0         # Frame time the readings used cover

    def to_frame_ns(self, phone_s):
        """Phone time (s since boot, scalar or array) -> Frame CLOCK_MONOTONIC ns (float)."""
        p = np.asarray(phone_s, float) * 1e9
        return (p + self.offset_ns - self.drift * self.ref_ns) / (1.0 - self.drift)

    def to_phone_s(self, frame_ns):
        f = np.asarray(frame_ns, float)
        return (f - self.offset_ns - self.drift * (f - self.ref_ns)) / 1e9


def fit_clock(t1_ns, t2_s, t3_s, t4_ns, bin_s: float = 2.0, min_span_s: float = 10.0,
              max_drift: float = 500e-6) -> Optional[ClockFit]:
    """The phone -> Frame clock map from ping exchanges, or None without any.

    Per exchange: t1 Frame sent the PING, t2 phone received it, t3 phone sent the PONG,
    t4 Frame received it. Offset (Frame minus phone) = mid(t1, t4) - mid(t2, t3), round
    trip = (t4 - t1) - (t3 - t2); a reading is wrong by at most half its round trip, and
    by the asymmetry of the two directions. Wi-Fi adds delay, never removes it, so the
    shortest round trips are the most trustworthy: per ``bin_s`` bin the shortest one is
    kept, then only bins within max(1 ms, the overall shortest) of the overall shortest.
    With those spanning ``min_span_s`` or more (and at least 3), a straight line gives the
    drift (clamped to +-``max_drift``); otherwise the drift is 0 and the offset their median.
    """
    t1 = np.asarray(t1_ns, np.int64)
    if len(t1) == 0:
        return None
    t4 = np.asarray(t4_ns, np.int64)
    t2 = np.asarray(t2_s, float)
    t3 = np.asarray(t3_s, float)
    rtt = (t4 - t1).astype(float) - (t3 - t2) * 1e9
    mid = t1 + (t4 - t1) // 2
    off = mid.astype(float) - (t2 + t3) * 0.5e9
    ok = rtt >= 0
    if not ok.any():
        return None
    mid, off, rtt = mid[ok], off[ok], rtt[ok]
    b = (mid - mid.min()) // int(bin_s * 1e9)
    keep = []
    for k in np.unique(b):
        i = np.flatnonzero(b == k)
        keep.append(i[np.argmin(rtt[i])])
    keep = np.array(keep)
    rmin = rtt[keep].min()
    keep = keep[rtt[keep] <= rmin + max(1e6, rmin)]
    x, y = mid[keep], off[keep]
    ref = int(x.max())
    span = (x.max() - x.min()) / 1e9
    if len(keep) >= 3 and span >= min_span_s:
        X = (x - ref).astype(float)
        A = np.stack([np.ones_like(X), X], axis=1)
        (o, d), *_ = np.linalg.lstsq(A, y, rcond=None)
        d = float(np.clip(d, -max_drift, max_drift))
        o = float(np.mean(y - d * X))
    else:
        o, d = float(np.median(y)), 0.0
    resid = y - (o + d * (x - ref))
    return ClockFit(o, ref, d, float(rmin), int(len(keep)), float(np.sqrt(np.mean(resid ** 2))), float(span))


# ---- samples ------------------------------------------------------------------------------

class ImuBuffer:
    """Ring buffer of the phone's samples, read out in Frame time (seconds).

    Rows as ``imu_proto.samples_array`` without t: rotation rate (3), gravity (3), user
    acceleration (3), quaternion xyzw (4), device frame. ``shift_s`` is added to every
    sample's Frame time: the residual offset between the IMU and the camera stamps after
    the clock sync (docs/imu.md, "Timing")."""

    def __init__(self, capacity: int = 8192, shift_s: float = 0.0):
        self.cap = int(capacity)
        self.t = np.zeros(self.cap)                 # phone s, increasing
        self.recv = np.zeros(self.cap, np.int64)    # Frame ns when it arrived
        self.rows = np.zeros((self.cap, 13))
        self.n = 0                                  # total ever added
        self.fit: Optional[ClockFit] = None
        self.shift_s = float(shift_s)
        self.dropped_old = 0                        # samples not newer than the newest one
        self.lock = threading.Lock()

    def add(self, a: np.ndarray, recv_ns: int) -> int:
        """a: (k, 14) rows with t first. Samples not newer than the newest are dropped."""
        added = 0
        with self.lock:
            for r in a:
                if self.n and r[0] <= self.t[(self.n - 1) % self.cap]:
                    self.dropped_old += 1
                    continue
                i = self.n % self.cap
                self.t[i], self.recv[i], self.rows[i] = r[0], recv_ns, r[1:]
                self.n += 1
                added += 1
        return added

    def set_fit(self, fit: Optional[ClockFit]):
        with self.lock:
            self.fit = fit

    def _ordered(self, lo: int, hi: int):
        idx = np.arange(lo, hi) % self.cap
        return self.t[idx], self.rows[idx], self.recv[idx]

    def phone_to_frame_s(self, phone_s):
        return self.fit.to_frame_ns(phone_s) / 1e9 + self.shift_s

    def window(self, t0: float, t1: float):
        """(times in Frame s, rows) of the samples in (t0, t1], plus the newest one at or
        before t0 if any (whose values hold from its time until the next sample). Empty
        arrays before the clock is synced."""
        with self.lock:
            if self.fit is None or self.n == 0:
                return np.zeros(0), np.zeros((0, 13))
            lo = max(0, self.n - self.cap)
            t, rows, _ = self._ordered(lo, self.n)
            tf = self.phone_to_frame_s(t)
        a = max(int(np.searchsorted(tf, t0, side='right')) - 1, 0)
        b = int(np.searchsorted(tf, t1, side='right'))
        return tf[a:b], rows[a:b]

    def latest(self):
        """(Frame s, row) of the newest sample, or None (none yet, or the clock not synced)."""
        with self.lock:
            if self.fit is None or self.n == 0:
                return None
            i = (self.n - 1) % self.cap
            return float(self.phone_to_frame_s(self.t[i])), self.rows[i].copy()

    def recent(self, seconds: float):
        """(phone t, Frame recv ns, rows) of the samples of the last ``seconds`` of phone time."""
        with self.lock:
            if self.n == 0:
                return np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 13))
            lo = max(0, self.n - self.cap)
            t, rows, recv = self._ordered(lo, self.n)
        k = int(np.searchsorted(t, t[-1] - seconds, side='left'))
        return t[k:], recv[k:], rows[k:]


# ---- raw log ------------------------------------------------------------------------------

LOG_MAGIC = b'FIPIMU1\n'
LOG_REC = struct.Struct('<BqH')        # direction (0 in, 1 out), CLOCK_MONOTONIC ns, length
IN, OUT = 0, 1


class RawLog:
    """Every datagram received or sent, with its time: the input of an offline re-sync."""

    def __init__(self, path: str):
        self.f = open(path, 'wb', buffering=1 << 16)
        self.f.write(LOG_MAGIC)
        self.lock = threading.Lock()

    def write(self, direction: int, t_ns: int, data: bytes):
        with self.lock:
            if self.f is not None:
                self.f.write(LOG_REC.pack(direction, int(t_ns), len(data)) + data)

    def close(self):
        with self.lock:
            if self.f is not None:
                self.f.close()
                self.f = None


def read_raw_log(path: str):
    """[(direction, t_ns, datagram)] of a RawLog file; a record cut short at the end is dropped."""
    out = []
    with open(path, 'rb') as f:
        if f.read(len(LOG_MAGIC)) != LOG_MAGIC:
            raise ValueError('%s: not an IMU log' % path)
        buf = f.read()
    o = 0
    while o + LOG_REC.size <= len(buf):
        d, t, n = LOG_REC.unpack_from(buf, o)
        if o + LOG_REC.size + n > len(buf):
            break
        out.append((d, t, buf[o + LOG_REC.size:o + LOG_REC.size + n]))
        o += LOG_REC.size + n
    return out


# ---- discovery ----------------------------------------------------------------------------

def _pdeathsig():
    """A preexec_fn that makes a Linux child get SIGTERM when its parent dies, so a killed
    receiver doesn't leave its avahi-publish running (seen on the Frame 2026-12-16); None
    elsewhere. libc is loaded here, in the parent: the child (forked from a process that may
    run other threads) only calls the bound prctl, no import or dlopen. The signal follows
    the thread that started the child, so the Advertiser is made on a long-lived thread
    (fip.live: the main thread)."""
    if not sys.platform.startswith('linux'):
        return None
    import ctypes
    try:
        prctl = ctypes.CDLL('libc.so.6', use_errno=True).prctl
    except OSError:
        return None
    return lambda: prctl(1, signal.SIGTERM)          # PR_SET_PDEATHSIG


class Advertiser:
    """Publishes ``_fipimu._udp`` over mDNS with the system's own tool, if there is one:
    ``avahi-publish`` (SteamOS, through the running avahi daemon, no root) or ``dns-sd``
    (macOS). Nothing is installed; without either tool the app needs the host typed in."""

    def __init__(self, port: int, name: str = 'Steam Frame IMU'):
        self.proc = None
        self.how = None
        if shutil.which('avahi-publish'):
            cmd = ['avahi-publish', '-s', name, P.SERVICE, str(port)]
        elif shutil.which('dns-sd'):
            cmd = ['dns-sd', '-R', name, P.SERVICE, 'local', str(port)]
        else:
            return
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         stdin=subprocess.DEVNULL, preexec_fn=_pdeathsig())
            self.how = cmd[0]
        except OSError:
            self.proc = None

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()                 # our own child, by its pid
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


# ---- receiver -----------------------------------------------------------------------------

class ImuReceiver:
    """Receives the phone's packets on UDP ``port``, pings it, keeps the clock fit and stats.

    Runs a daemon thread from ``start()`` until ``close()``."""

    PING_HZ = 10.0
    WINDOW_S = 60.0              # pings kept for the live clock fit
    ACTIVE_S = 2.0               # ping while SAMPLES arrived this recently

    def __init__(self, port: int = P.PORT, host: str = '0.0.0.0', buffer: Optional[ImuBuffer] = None,
                 raw_log: Optional[RawLog] = None, advertise: bool = False,
                 on_packet: Optional[Callable[[object, int], None]] = None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.port = self.sock.getsockname()[1]
        self.buffer = buffer if buffer is not None else ImuBuffer()
        self.raw_log = raw_log
        self.on_packet = on_packet
        self.adv = Advertiser(self.port) if advertise else None
        self.lock = threading.Lock()
        self.pings: deque = deque()               # (t1, t2, t3, t4)
        self.peer = None                          # where the latest SAMPLES came from
        self.last_samples_ns = 0
        self.ping_seq = 0
        self.last_seq = None
        self.packets = self.lost = self.dup_or_late = self.bad = 0
        self.samples = 0
        self.flags = 0
        self.hello: Optional[P.Hello] = None
        self.started_ns = now_ns()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True, name='imu-receiver')

    def start(self) -> 'ImuReceiver':
        self._thread.start()
        return self

    def close(self):
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(1.0)
        self.sock.close()
        if self.adv is not None:
            self.adv.close()

    # -- loop

    def _run(self):
        next_ping = now_ns()
        while not self._stop:
            t = now_ns()
            if t >= next_ping:
                self._ping(t)
                next_ping = t + int(1e9 / self.PING_HZ)
            wait = max(0.0, (next_ping - now_ns()) / 1e9)
            try:
                r, _, _ = select.select([self.sock], [], [], min(wait, 0.05))
            except (OSError, ValueError):
                return
            if not r:
                continue
            try:
                data, addr = self.sock.recvfrom(4096)
            except OSError:
                continue
            self.handle(data, addr, now_ns())

    def _ping(self, t: int):
        with self.lock:
            peer = self.peer if t - self.last_samples_ns < self.ACTIVE_S * 1e9 else None
            seq = self.ping_seq
            self.ping_seq = (self.ping_seq + 1) & 0xFFFFFFFF
        if peer is None:
            return
        t = now_ns()
        data = P.encode(P.Ping(seq, t))
        try:
            self.sock.sendto(data, peer)
        except OSError:
            return
        if self.raw_log is not None:
            self.raw_log.write(OUT, t, data)

    def handle(self, data: bytes, addr, t_ns: int):
        """One datagram received at t_ns (public for tests and offline replay)."""
        if self.raw_log is not None:
            self.raw_log.write(IN, t_ns, data)
        try:
            p = P.decode(data)
        except P.ProtocolError:
            with self.lock:
                self.bad += 1
            return
        with self.lock:
            if not isinstance(p, P.Ping):
                self._count_seq(p.seq)
            if isinstance(p, P.Samples):
                self.peer = addr
                self.last_samples_ns = t_ns
                self.flags = p.flags
                self.samples += len(p.samples)
            elif isinstance(p, P.Hello):
                self.hello = p
                self.flags = p.flags
        if isinstance(p, P.Samples):
            self.buffer.add(P.samples_array(p.samples), t_ns)
        elif isinstance(p, P.Pong):
            self._pong(p, t_ns)
        if self.on_packet is not None:
            self.on_packet(p, t_ns)

    def _count_seq(self, seq: int):
        self.packets += 1
        if self.last_seq is not None:
            d = (seq - self.last_seq) & 0xFFFFFFFF
            if d == 0 or d >= 0x80000000:
                self.dup_or_late += 1
                return
            if d > 10000:                         # the phone restarted its counter
                d = 1
            self.lost += d - 1
        self.last_seq = seq

    def _pong(self, p: P.Pong, t4: int):
        if p.frame_t0 <= 0 or p.frame_t0 > t4 or t4 - p.frame_t0 > 2e9:
            return                                # not one of our recent pings
        with self.lock:
            self.pings.append((p.frame_t0, p.phone_rx, p.phone_tx, t4))
            while self.pings and t4 - self.pings[0][3] > self.WINDOW_S * 1e9:
                self.pings.popleft()
            a = np.array([(x[0], x[3]) for x in self.pings], np.int64)
            b = np.array([(x[1], x[2]) for x in self.pings], float)
        self.buffer.set_fit(fit_clock(a[:, 0], b[:, 0], b[:, 1], a[:, 1]))

    # -- diagnostics

    def stats(self, window_s: float = 2.0) -> dict:
        """Rate, loss, clock and motion figures for status lines and tools/imu_check.py."""
        t, recv, rows = self.buffer.recent(window_s)
        fit = self.buffer.fit
        with self.lock:
            out = dict(packets=self.packets, lost=self.lost, dup_or_late=self.dup_or_late, bad=self.bad,
                       samples=self.samples, synthetic=bool(self.flags & P.FLAG_SYNTHETIC),
                       pings=len(self.pings), peer=None if self.peer is None else '%s:%d' % self.peer[:2],
                       hello=None if self.hello is None else dict(name=self.hello.name, rate_hz=self.hello.rate_hz))
        sent = out['packets'] + out['lost']
        out['loss'] = out['lost'] / sent if sent else None
        out['rate_hz'] = float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 2 and t[-1] > t[0] else None
        out['max_gap_ms'] = float(np.diff(t).max() * 1000) if len(t) > 2 else None
        if len(t):
            out['gyro_dps'] = float(np.degrees(np.linalg.norm(rows[-1, 0:3])))
            out['gravity_g'] = float(np.linalg.norm(rows[-1, 3:6]))
            out['user_acc_g'] = float(np.linalg.norm(rows[-1, 6:9]))
        if fit is not None:
            out['clock'] = dict(offset_s=fit.offset_ns / 1e9, drift_ppm=fit.drift * 1e6, min_rtt_ms=fit.rtt_ns / 1e6,
                                resid_ms=fit.resid_ns / 1e6, bins=fit.n, span_s=fit.span_s)
            if len(t):
                age = (recv - fit.to_frame_ns(t)) / 1e6       # sample time -> its arrival
                out['arrival_ms'] = dict(min=float(age.min()), median=float(np.median(age)),
                                         p90=float(np.percentile(age, 90)))
                out['newest_age_ms'] = float((now_ns() - fit.to_frame_ns(t[-1])) / 1e6)
        return out


def status_line(s: dict) -> str:
    """One line of ImuReceiver.stats() for the live status."""
    if not s.get('samples'):
        return 'imu: no samples%s' % ('' if s.get('peer') is None else ' from %s' % s['peer'])
    c = s.get('clock')
    return ('imu %s%s: %s Hz, loss %.1f%%, max gap %s ms, clock %s'
            % (s['peer'], ' synthetic' if s['synthetic'] else '',
               '-' if s['rate_hz'] is None else '%.0f' % s['rate_hz'], 100 * (s['loss'] or 0.0),
               '-' if s['max_gap_ms'] is None else '%.0f' % s['max_gap_ms'],
               'not synced' if c is None else 'rtt %.1f ms drift %.0f ppm' % (c['min_rtt_ms'], c['drift_ppm'])))


# ---- recorder (frame/record.sh FIP_IMU=1) --------------------------------------------------

def record(path: str, seconds: float, port: int, advertise: bool = True) -> dict:
    """Receive and log raw datagrams to ``path`` until SIGINT/SIGTERM or ``seconds``; write
    the summary next to it (``imu.json`` for ``imu.bin``)."""
    log = RawLog(path)
    rx = ImuReceiver(port, raw_log=log, advertise=advertise).start()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    t0 = time.monotonic()
    stop.wait(seconds)
    rx.close()
    log.close()
    s = rx.stats(window_s=max(1.0, time.monotonic() - t0))
    fit = rx.buffer.fit
    s.update(seconds=time.monotonic() - t0, port=rx.port, fit=None if fit is None else asdict(fit),
             advertised=None if rx.adv is None else rx.adv.how)
    with open(os.path.splitext(path)[0] + '.json', 'w') as f:
        json.dump(s, f, indent=1)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description='the phone IMU receiver (docs/imu.md)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record', help='log every datagram to a file (frame/record.sh FIP_IMU=1)')
    r.add_argument('out')
    r.add_argument('--seconds', type=float, default=3600.0)
    r.add_argument('--port', type=int, default=P.PORT)
    r.add_argument('--no-advertise', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'record':
        s = record(a.out, a.seconds, a.port, advertise=not a.no_advertise)
        print(json.dumps({k: s[k] for k in ('samples', 'packets', 'lost', 'rate_hz')}), file=sys.stderr)


if __name__ == '__main__':
    main()

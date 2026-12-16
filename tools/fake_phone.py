#!/usr/bin/env python3
"""A stand-in for the FrameMotion app: the phone side of the IMU protocol v1 (docs/imu.md).

Sends SAMPLES (``--batch`` samples a packet at ``--rate`` Hz) and a HELLO every second to
HOST:PORT, and answers every PING with a PONG from the same socket. The motion is synthetic
(``fip.imu_synth.Trajectory.synthetic``) or a live session's tracker poses smoothed
(``--replay POSES.jsonl``), read out through ``fip.imu_synth.ImuModel``.

The phone's clock is this machine's CLOCK_MONOTONIC minus ``--clock-offset`` seconds,
running ``--clock-drift`` ppm fast, so a receiver on the same machine can be checked against
the truth: ``tools/imu_check.py --truth-offset OFFSET --truth-drift PPM``.

usage: python tools/fake_phone.py [HOST] [--port 38800] [--rate 100] [--batch 2] [--seconds 30]
                                  [--replay POSES.jsonl] [--loss 0.0] [--clock-offset 1000] [--clock-drift 20]
"""
from __future__ import annotations

import argparse
import json
import os
import select
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip import imu_proto as P  # noqa: E402
from fip.imu_synth import ImuModel, Trajectory  # noqa: E402


def mono() -> float:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC) / 1e9


def load_trajectory(path: str | None, seconds: float) -> Trajectory:
    if path is None:
        return Trajectory.synthetic(max(seconds, 10.0) + 1.0)
    rows = [json.loads(x) for x in open(path) if x.strip()]
    rows = [r for r in rows if r.get('world') is not None]
    t = np.array([r['t_ns'] / 1e9 for r in rows])
    order = np.argsort(t, kind='stable')
    trajs = Trajectory.from_poses(t[order], [np.array(rows[i]['world']) for i in order])
    if not trajs:
        raise SystemExit('%s: no densely posed stretch of 1 s or more' % path)
    return max(trajs, key=lambda tr: tr.t1 - tr.t0)


class FakePhone:
    def __init__(self, host: str, port: int, traj: Trajectory, model: ImuModel, batch: int = 2,
                 loss: float = 0.0, name: str = 'fake_phone', synthetic: bool = True, seed: int = 0):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('0.0.0.0', 0))
        self.traj, self.model = traj, model
        self.batch = max(1, min(P.MAX_SAMPLES, batch))
        self.loss = loss
        self.rng = np.random.default_rng(seed)
        self.name = name
        self.flags = P.FLAG_SYNTHETIC if synthetic else 0
        self.seq = 0
        self.sent = self.dropped = self.pongs = 0

    def _send(self, pkt):
        pkt.seq = self.seq
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        if self.loss and self.rng.random() < self.loss:
            self.dropped += 1
            return
        self.sock.sendto(P.encode(pkt), self.addr)
        self.sent += 1

    def _answer_pings(self):
        while True:
            r, _, _ = select.select([self.sock], [], [], 0)
            if not r:
                return
            data, src = self.sock.recvfrom(2048)
            rx = self.model.phone_time(mono())
            try:
                p = P.decode(data)
            except P.ProtocolError:
                continue
            if isinstance(p, P.Ping):
                pong = P.Pong(0, p.frame_t0, rx, 0.0)
                pong.phone_tx = self.model.phone_time(mono())
                self._send(pong)
                self.pongs += 1

    def run(self, seconds: float):
        period = 1.0 / self.model.rate_hz
        start = mono()
        span = self.traj.t1 - self.traj.t0
        nxt, next_hello, pending = start, start, []
        while mono() - start < seconds:
            now = mono()
            if now >= next_hello:
                self._send(P.Hello(0, self.model.rate_hz, self.name, self.flags))
                next_hello += 1.0
            while nxt <= now:
                # the motion runs on its own clock, looping over the trajectory
                tm = self.traj.t0 + ((nxt - start) % span)
                row = self.model.sample(self.traj, tm)
                row[0] = self.model.phone_time(nxt)             # stamped with when it was sampled
                pending.append(P.Sample(row[0], tuple(row[1:4]), tuple(row[4:7]), tuple(row[7:10]), tuple(row[10:14])))
                nxt += period
                if len(pending) >= self.batch:
                    self._send(P.Samples(0, self.flags, pending))
                    pending = []
            self._answer_pings()
            r, _, _ = select.select([self.sock], [], [], max(0.0, min(nxt, next_hello) - mono()))
            if r:
                self._answer_pings()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('host', nargs='?', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=P.PORT)
    ap.add_argument('--rate', type=float, default=100.0)
    ap.add_argument('--batch', type=int, default=2, help='samples a packet (1..16)')
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--replay', help='a fip.live --pose-log to take the motion from')
    ap.add_argument('--loss', type=float, default=0.0, help='drop this share of packets before sending')
    ap.add_argument('--clock-offset', type=float, default=1000.0, help='phone clock = CLOCK_MONOTONIC - this (s)')
    ap.add_argument('--clock-drift', type=float, default=20.0, help='ppm the phone clock runs fast')
    ap.add_argument('--name', default='fake_phone')
    a = ap.parse_args(argv)
    model = ImuModel(rate_hz=a.rate, clock_offset_s=a.clock_offset, clock_drift_ppm=a.clock_drift)
    ph = FakePhone(a.host, a.port, load_trajectory(a.replay, a.seconds), model, a.batch, a.loss, a.name,
                   synthetic=a.replay is None)
    try:
        ph.run(a.seconds)
    except KeyboardInterrupt:
        pass
    print(json.dumps(dict(sent=ph.sent, dropped=ph.dropped, pongs=ph.pongs, seq=ph.seq)), file=sys.stderr)


if __name__ == '__main__':
    main()

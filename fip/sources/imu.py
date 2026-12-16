"""The phone's IMU recorded next to a take (``imu.bin``, ``frame/record.sh FIP_IMU=1``) or by
``fip.live --imu-log``: every datagram in and out with its CLOCK_MONOTONIC time
(``fip.imu.RawLog``).

``ImuLog`` decodes it and fits the phone's clock to the Frame's over the whole log (the same
``fip.imu.fit_clock`` as live, which only had the last 60 s and no future), so the samples'
Frame times are better than live's were. ``buffer()`` gives an ``ImuBuffer`` holding all of
them, for running ``fip.fusion.ImuPoseFilter`` offline.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .. import imu_proto as P
from ..imu import IN, OUT, ClockFit, ImuBuffer, fit_clock, read_raw_log


class ImuLog:
    def __init__(self, path: str, bin_s: float = 2.0):
        self.path = path
        rows, recv, pongs, pings = [], [], [], []
        self.hello: Optional[P.Hello] = None
        self.bad = 0
        self.flags = 0
        seqs = []
        for d, t_ns, data in read_raw_log(path):
            try:
                p = P.decode(data)
            except P.ProtocolError:
                self.bad += 1
                continue
            if d == OUT:
                if isinstance(p, P.Ping):
                    pings.append(t_ns)
                continue
            if d != IN:
                continue
            seqs.append(p.seq)
            if isinstance(p, P.Samples):
                a = P.samples_array(p.samples)
                rows.append(a)
                recv.extend([t_ns] * len(a))
                self.flags = p.flags
            elif isinstance(p, P.Pong):
                if 0 < p.frame_t0 <= t_ns and t_ns - p.frame_t0 < 2e9:
                    pongs.append((p.frame_t0, p.phone_rx, p.phone_tx, t_ns))
            elif isinstance(p, P.Hello):
                self.hello = p
        a = np.vstack(rows) if rows else np.zeros((0, 14))
        order = np.argsort(a[:, 0], kind='stable')
        a, recv = a[order], np.asarray(recv, np.int64)[order]
        keep = np.concatenate([[True], np.diff(a[:, 0]) > 0]) if len(a) else np.zeros(0, bool)
        self.phone_t, self.rows, self.recv_ns = a[keep, 0], a[keep, 1:], recv[keep]
        self.pings_sent = len(pings)
        self.pongs = np.array(pongs, float).reshape(-1, 4)
        self.packets = len(seqs)
        d = (np.diff(np.asarray(seqs, np.int64)) % (1 << 32)) if len(seqs) > 1 else np.zeros(0)
        self.lost = int(np.sum(d[(d > 0) & (d < 10000)] - 1))
        self.fit: Optional[ClockFit] = None
        if len(self.pongs):
            p = self.pongs
            self.fit = fit_clock(p[:, 0].astype(np.int64), p[:, 1], p[:, 2], p[:, 3].astype(np.int64), bin_s=bin_s)

    def __len__(self) -> int:
        return len(self.phone_t)

    @property
    def t_ns(self) -> np.ndarray:
        """The samples' times on the Frame's CLOCK_MONOTONIC (ns); empty without a clock fit."""
        if self.fit is None:
            return np.zeros(0)
        return self.fit.to_frame_ns(self.phone_t)

    def buffer(self, shift_s: float = 0.0) -> ImuBuffer:
        """Every sample in an ImuBuffer with this log's clock fit (for fusion offline)."""
        b = ImuBuffer(capacity=max(16, len(self)), shift_s=shift_s)
        b.add(np.column_stack([self.phone_t, self.rows]), 0)
        b.set_fit(self.fit)
        return b

    def summary(self) -> dict:
        t = self.phone_t
        dt = np.diff(t)
        return dict(samples=len(t), seconds=float(t[-1] - t[0]) if len(t) > 1 else 0.0,
                    rate_hz=float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 2 else None,
                    max_gap_ms=float(dt.max() * 1000) if len(dt) else None,
                    packets=self.packets, lost=self.lost, bad=self.bad, pongs=len(self.pongs),
                    synthetic=bool(self.flags & P.FLAG_SYNTHETIC),
                    clock=None if self.fit is None else dict(min_rtt_ms=self.fit.rtt_ns / 1e6,
                                                             drift_ppm=self.fit.drift * 1e6,
                                                             resid_ms=self.fit.resid_ns / 1e6))

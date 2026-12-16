"""Replay a recording as a CameraSource, for offline evaluation.

A recording directory (made by frame/record.sh) holds:

- ``sets.bin`` (then ``sets-2.bin``, ...): Frametop's FHSET01 frame sets, as
  ``ft-hands --record-only`` writes them (``hands/track/record.h``): per set a header
  ``<8sII`` (magic "FHSET01\\0", ncams, bytes of the whole record), per camera
  ``<16sIIQQ`` (calibration name, width, height, capture_ns on CLOCK_MONOTONIC_RAW,
  dqbuf_ns on CLOCK_MONOTONIC), then each camera's pixels (w*h, packed) in that order.
  Dark twins are named ``<name>_dk``.
- ``xrservice.json``, ``device_config.json``: copies of the headset's factory calibration.
- ``poses.jsonl`` (optional): head poses from frame/poselog.
- ``meta.json``: ``raw_minus_mono_ns`` (CLOCK_MONOTONIC_RAW minus CLOCK_MONOTONIC, measured
  at the start and end), and notes.
- ``mirror.bin`` (optional, ``FIP_MIRROR=1``): the AirPlay mirror's frames, small and grey,
  on CLOCK_MONOTONIC (fip/sources/mirror.py); ``mirror_at`` / ``mirror_nearest``.
- ``imu.bin`` (optional, ``FIP_IMU=1``): the phone's IMU datagrams (fip/sources/imu.py),
  ``imu`` (an ImuLog, its samples on CLOCK_MONOTONIC through a clock fit over the take).
"""
from __future__ import annotations

import json
import os
import struct
from typing import Iterator, Optional

import numpy as np

from .. import factory_calib
from ..camera import Camera
from ..source import CameraFrame, FrameSet, PoseHistory
from .imu import ImuLog
from .mirror import MirrorLog

SET_MAGIC = b'FHSET01'
SET_HDR = struct.Struct('<8sII')
SET_CAM = struct.Struct('<16sIIQQ')


def set_files(d: str) -> list[str]:
    out = [os.path.join(d, 'sets.bin')]
    k = 2
    while os.path.exists(os.path.join(d, 'sets-%d.bin' % k)):
        out.append(os.path.join(d, 'sets-%d.bin' % k))
        k += 1
    return [p for p in out if os.path.exists(p)]


def index_sets(path: str) -> list[tuple[int, int]]:
    """(offset, bytes) of every complete set in one file."""
    offs, size = [], os.path.getsize(path)
    with open(path, 'rb') as f:
        off = 0
        while off + SET_HDR.size <= size:
            f.seek(off)
            magic, _, nbytes = SET_HDR.unpack(f.read(SET_HDR.size))
            if magic[:7] != SET_MAGIC or nbytes <= SET_HDR.size or off + nbytes > size:
                break
            offs.append((off, nbytes))
            off += nbytes
    return offs


def pack_set(frames) -> bytes:
    """One FHSET01 record from [(name, image uint8 H x W, capture_ns, dqbuf_ns)] (for tests
    and synthetic takes)."""
    heads = b''.join(SET_CAM.pack(n.encode(), img.shape[1], img.shape[0], int(cap), int(dq))
                     for n, img, cap, dq in frames)
    pix = b''.join(np.ascontiguousarray(img, np.uint8).tobytes() for _, img, _, _ in frames)
    return SET_HDR.pack(b'FHSET01\0', len(frames), SET_HDR.size + len(heads) + len(pix)) + heads + pix


def parse_set(buf: bytes) -> list[tuple[str, int, int, int, int, np.ndarray]]:
    """[(name, width, height, capture_ns, dqbuf_ns, image)] of one set record."""
    magic, ncams, nbytes = SET_HDR.unpack_from(buf, 0)
    if magic[:7] != SET_MAGIC:
        raise ValueError('not an FHSET01 record')
    heads = []
    off = SET_HDR.size
    for _ in range(ncams):
        name, w, h, cap, dq = SET_CAM.unpack_from(buf, off)
        heads.append((name.split(b'\0', 1)[0].decode(), w, h, cap, dq))
        off += SET_CAM.size
    out = []
    for name, w, h, cap, dq in heads:
        img = np.frombuffer(buf, np.uint8, w * h, off).reshape(h, w)
        off += w * h
        out.append((name, w, h, cap, dq, img))
    return out


class RecordingSource:
    def __init__(self, d: str, cams: Optional[dict[str, Camera]] = None, use_poses: bool = True):
        self.dir = d
        self.meta = {}
        mp = os.path.join(d, 'meta.json')
        if os.path.exists(mp):
            with open(mp) as f:
                self.meta = json.load(f)
        self._cams = cams if cams is not None else factory_calib.load_dir(d)
        pp = os.path.join(d, 'poses.jsonl')
        self.poses = PoseHistory.from_jsonl(pp) if use_poses and os.path.exists(pp) else None
        self.has_clock = 'raw_minus_mono_ns' in self.meta      # else fall back to dqbuf_ns
        self.raw_minus_mono_ns = int(self.meta.get('raw_minus_mono_ns', 0))
        # CLOCK_MONOTONIC is slewed by NTP and RAW is not: their difference moved 1.0 ms in
        # a 20 s dry run (2026-12-12), so interpolate between the start and end readings.
        self._off = None
        m = self.meta
        if all(k in m for k in ('raw_minus_mono_end_ns', 'start_mono_ns', 'end_mono_ns')) \
                and m['end_mono_ns'] > m['start_mono_ns']:
            self._off = (int(m['start_mono_ns']), int(m['end_mono_ns']),
                         int(m['raw_minus_mono_ns']), int(m['raw_minus_mono_end_ns']))
        self.files = set_files(d)
        self.index = [(p, off, n) for p in self.files for off, n in index_sets(p)]
        mp = os.path.join(d, 'mirror.bin')
        self.mirror: Optional[MirrorLog] = MirrorLog(mp) if os.path.exists(mp) else None
        ip = os.path.join(d, 'imu.bin')
        self.imu: Optional[ImuLog] = ImuLog(ip) if os.path.exists(ip) else None

    def mirror_at(self, t_ns: int, latency_ns: int = 0, max_age_ns: Optional[int] = None):
        """(mirror t_ns, grey) the phone showed at t_ns (a set's t_ns): the newest mirror
        frame received by t_ns + latency_ns, latency_ns being AirPlay's delay from the
        phone's screen to the recorder (estimated per take, tools/mirror_labels.py), however
        old unless max_age_ns (a still picture sends no frames). None without a mirror or
        frame."""
        return None if self.mirror is None else self.mirror.at(t_ns + latency_ns, max_age_ns)

    def mirror_nearest(self, t_ns: int, latency_ns: int = 0):
        """(mirror t_ns, grey) of the mirror frame received nearest t_ns + latency_ns."""
        return None if self.mirror is None else self.mirror.nearest(t_ns + latency_ns)

    def cameras(self) -> dict[str, Camera]:
        return self._cams

    def mono_from_raw(self, raw_ns: int) -> int:
        if self._off is None:
            return raw_ns - self.raw_minus_mono_ns
        t0, t1, o0, o1 = self._off
        guess = raw_ns - o0
        a = min(max((guess - t0) / (t1 - t0), 0.0), 1.0)
        return int(raw_ns - (o0 + a * (o1 - o0)))

    def __len__(self) -> int:
        return len(self.index)

    def read(self, i: int) -> FrameSet:
        path, off, n = self.index[i]
        with open(path, 'rb') as f:
            f.seek(off)
            buf = f.read(n)
        return self._build(parse_set(buf))

    def sets(self, start: int = 0, stop: Optional[int] = None, step: int = 1) -> Iterator[FrameSet]:
        stop = len(self.index) if stop is None else min(stop, len(self.index))
        cur, fh = None, None
        try:
            for i in range(start, stop, step):
                path, off, n = self.index[i]
                if path != cur:
                    if fh:
                        fh.close()
                    fh, cur = open(path, 'rb'), path
                fh.seek(off)
                yield self._build(parse_set(fh.read(n)))
        finally:
            if fh:
                fh.close()

    def _build(self, cams) -> FrameSet:
        frames = {}
        for name, w, h, cap, dq, img in cams:
            dark = name.endswith('_dk')
            cid = name[:-3] if dark else name
            cam = self._cams.get(cid)
            if cam is None or (cam.width, cam.height) != (w, h):
                continue
            t = self.mono_from_raw(cap) if self.has_clock else dq
            pose = self.poses.at(t) if self.poses else None
            frames[name] = CameraFrame(cid, img, t, cam, pose, dark,
                                       dict(capture_raw_ns=cap, dqbuf_ns=dq))
        bright = [f.t_ns for f in frames.values() if not f.dark]
        return FrameSet(max(bright) if bright else 0, frames)

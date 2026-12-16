"""The phone IMU wire protocol, v1: the only place that packs or unpacks its bytes.

The spec is docs/imu.md ("Wire protocol v1"); the shared golden vectors in
tests/data/imu_v1_vectors.json pin it for both sides (the Swift app decodes and encodes
the same bytes). Change it only together with the spec, the vectors and the app.

All integers little-endian. Every packet starts with a 12-byte header:
magic b'FMIM', version 1, type, count, flags (bit0: synthetic motion), seq (u32, one
counter per sender over all its packets, wrapping).

- SAMPLES (1, phone -> Frame): ``count`` (1..16) samples of 60 bytes: t f64 (the
  CMDeviceMotion timestamp, s since phone boot), rotationRate xyz f32 (rad/s, device
  frame, bias-corrected), gravity xyz f32 (g), userAcceleration xyz f32 (g), attitude
  quaternion xyzw f32 (reference frame xArbitraryCorrectedZVertical).
- PING (2, Frame -> phone): frame_t0 i64 (CLOCK_MONOTONIC ns).
- PONG (3, phone -> Frame): frame_t0 i64 echoed, phone_rx f64, phone_tx f64 (both
  ProcessInfo.systemUptime, the same clock as the samples' t).
- HELLO (4, phone -> Frame, once a second): rate_hz f32, name 32 bytes UTF-8 zero-padded.

``count`` is 0 on PING, PONG and HELLO and ignored there; unknown flag bits are ignored.
A bad magic, another version, an unknown type or a wrong length raises ``ProtocolError``
(the receiver drops the packet).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Union

import numpy as np

MAGIC = b'FMIM'
VERSION = 1
PORT = 38800
SERVICE = '_fipimu._udp'

SAMPLES, PING, PONG, HELLO = 1, 2, 3, 4
FLAG_SYNTHETIC = 0x01
MAX_SAMPLES = 16

HEADER = struct.Struct('<4sBBBBI')         # 12 bytes
SAMPLE = struct.Struct('<d13f')            # 60 bytes
PING_BODY = struct.Struct('<q')            # 8
PONG_BODY = struct.Struct('<qdd')          # 24
HELLO_BODY = struct.Struct('<f32s')        # 36
NAME_BYTES = 32


class ProtocolError(ValueError):
    pass


@dataclass
class Sample:
    t: float                                   # s since phone boot (CoreMotion clock)
    rotation_rate: tuple[float, float, float]  # rad/s, device frame
    gravity: tuple[float, float, float]        # g, device frame
    user_acc: tuple[float, float, float]       # g, device frame
    quat: tuple[float, float, float, float]    # x, y, z, w

    def row(self) -> list[float]:
        return [self.t, *self.rotation_rate, *self.gravity, *self.user_acc, *self.quat]


@dataclass
class Samples:
    seq: int
    flags: int
    samples: list[Sample] = field(default_factory=list)


@dataclass
class Ping:
    seq: int
    frame_t0: int                              # CLOCK_MONOTONIC ns on the Frame
    flags: int = 0


@dataclass
class Pong:
    seq: int
    frame_t0: int
    phone_rx: float                            # s, phone clock
    phone_tx: float
    flags: int = 0


@dataclass
class Hello:
    seq: int
    rate_hz: float
    name: str
    flags: int = 0


Packet = Union[Samples, Ping, Pong, Hello]


def _header(ptype: int, count: int, flags: int, seq: int) -> bytes:
    return HEADER.pack(MAGIC, VERSION, ptype, count, flags & 0xFF, seq & 0xFFFFFFFF)


def encode_name(name: str) -> bytes:
    """UTF-8, cut to 32 bytes on a character boundary, zero-padded."""
    b = name.encode('utf-8')
    if len(b) > NAME_BYTES:
        b = b[:NAME_BYTES]
        while b and (b[-1] & 0xC0) == 0x80:      # a continuation byte: back to the lead byte
            b = b[:-1]
        if b and b[-1] >= 0xC0:                  # drop the incomplete character's lead byte
            b = b[:-1]
    return b.ljust(NAME_BYTES, b'\0')


def encode(p: Packet) -> bytes:
    if isinstance(p, Samples):
        n = len(p.samples)
        if not 1 <= n <= MAX_SAMPLES:
            raise ProtocolError('SAMPLES needs 1..%d samples, got %d' % (MAX_SAMPLES, n))
        return _header(SAMPLES, n, p.flags, p.seq) + b''.join(SAMPLE.pack(*s.row()) for s in p.samples)
    if isinstance(p, Ping):
        return _header(PING, 0, p.flags, p.seq) + PING_BODY.pack(int(p.frame_t0))
    if isinstance(p, Pong):
        return _header(PONG, 0, p.flags, p.seq) + PONG_BODY.pack(int(p.frame_t0), p.phone_rx, p.phone_tx)
    if isinstance(p, Hello):
        return _header(HELLO, 0, p.flags, p.seq) + HELLO_BODY.pack(p.rate_hz, encode_name(p.name))
    raise TypeError(type(p))


def decode(data: bytes) -> Packet:
    if len(data) < HEADER.size:
        raise ProtocolError('short packet (%d bytes)' % len(data))
    magic, version, ptype, count, flags, seq = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ProtocolError('bad magic %r' % magic)
    if version != VERSION:
        raise ProtocolError('version %d' % version)
    body = memoryview(data)[HEADER.size:]
    if ptype == SAMPLES:
        if not 1 <= count <= MAX_SAMPLES or len(body) != count * SAMPLE.size:
            raise ProtocolError('SAMPLES count %d with %d body bytes' % (count, len(body)))
        out = []
        for i in range(count):
            v = SAMPLE.unpack_from(body, i * SAMPLE.size)
            out.append(Sample(v[0], tuple(v[1:4]), tuple(v[4:7]), tuple(v[7:10]), tuple(v[10:14])))
        return Samples(seq, flags, out)
    if ptype == PING:
        if len(body) != PING_BODY.size:
            raise ProtocolError('PING length')
        return Ping(seq, PING_BODY.unpack(body)[0], flags)
    if ptype == PONG:
        if len(body) != PONG_BODY.size:
            raise ProtocolError('PONG length')
        t0, rx, tx = PONG_BODY.unpack(body)
        return Pong(seq, t0, rx, tx, flags)
    if ptype == HELLO:
        if len(body) != HELLO_BODY.size:
            raise ProtocolError('HELLO length')
        rate, raw = HELLO_BODY.unpack(body)
        return Hello(seq, rate, raw.rstrip(b'\0').decode('utf-8', 'replace'), flags)
    raise ProtocolError('unknown type %d' % ptype)


def samples_array(samples: list[Sample]) -> np.ndarray:
    """(N, 14) float64 rows: t, rotation rate xyz, gravity xyz, user acceleration xyz, quaternion xyzw."""
    return np.array([s.row() for s in samples], float).reshape(-1, 14)

"""Optional input: the hands ft-hands publishes (Frametop's FHHANDS1 file).

Contract: Frametop's ``hands/include/fh_hands.md`` (MIT): ``/run/user/UID/frametop-hands/
hands``, rewritten in place under a sequence lock (``seq`` odd while writing). Header
``<8sIIQQQII16x`` (magic FHHANDS1, version, size, seq, capture_ns, publish_ns, nhands,
ncapsules), then two 272-byte hands at offset 64: ``<IIff`` (id, flags, confidence, _),
``pts[21][3]`` float32 MediaPipe landmarks in the head frame at ``capture_ns``, ncapsules.
Flags: 1 right hand, 2 triangulated from two or more cameras.

The tracker works without this (docs/plan.md). With it, fip.live can search near a hand
when the phone is lost, and keep the drawn screen with the hand for a moment.
"""
from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np

MAGIC = b'FHHANDS1'
HDR = struct.Struct('<8sIIQQQII16x')
HAND = struct.Struct('<IIff')
HAND_OFF, HAND_SIZE = 64, 272
SEQ_OFF = 16
PALM = (0, 5, 9, 13, 17)            # wrist and the four knuckles


@dataclass
class Hand:
    id: int
    right: bool
    stereo: bool
    confidence: float
    pts: np.ndarray                  # (21,3) head frame at capture_ns, m

    @property
    def palm(self) -> np.ndarray:
        return self.pts[list(PALM)].mean(axis=0)


@dataclass
class Hands:
    capture_ns: int
    hands: list[Hand]


def hands_path() -> str:
    return '/run/user/%d/frametop-hands/hands' % os.getuid()


def parse(buf) -> Optional[Hands]:
    """Hands from a consistent copy of the file, or None if it isn't one."""
    if len(buf) < HAND_OFF + 2 * HAND_SIZE:
        return None
    magic, version, size, seq, cap, pub, nh, nc = HDR.unpack_from(buf, 0)
    if magic != MAGIC or version < 1 or seq % 2:
        return None
    out = []
    for k in range(min(nh, 2)):
        off = HAND_OFF + k * HAND_SIZE
        hid, flags, conf, _ = HAND.unpack_from(buf, off)
        pts = np.frombuffer(bytes(buf[off + 16:off + 16 + 21 * 12]), '<f4').reshape(21, 3).astype(float)
        out.append(Hand(hid, bool(flags & 1), bool(flags & 2), conf, pts))
    return Hands(cap, out)


class HandsReader:
    def __init__(self, path: Optional[str] = None):
        self.path = path or hands_path()
        self.map = None
        self.ino = None

    def _open(self) -> bool:
        try:
            st = os.stat(self.path)
        except OSError:
            self.map = None
            return False
        if self.map is not None and st.st_ino == self.ino and len(self.map) >= st.st_size:
            return True
        fd = os.open(self.path, os.O_RDONLY)
        try:
            self.map = mmap.mmap(fd, 0, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)
        self.ino = st.st_ino
        return True

    def read(self) -> Optional[Hands]:
        if not self._open():
            return None
        for _ in range(3):
            s0 = struct.unpack_from('<Q', self.map, SEQ_OFF)[0]
            if s0 % 2:
                continue
            buf = bytes(self.map[:HAND_OFF + 2 * HAND_SIZE])
            if struct.unpack_from('<Q', self.map, SEQ_OFF)[0] == s0:
                return parse(buf)
        return None

"""The AirPlay mirror recorded next to a take (``mirror.bin``, fip/mirror_rec.py).

Format: a sequence of records, each a header ``<8sQqIHHHH`` (magic "FIPMIR1\\0",
``t_ns`` CLOCK_MONOTONIC when the decoded frame reached the recorder, ``pts_ns`` the
GStreamer buffer's presentation time or -1, ``n`` the count of frames received so far
including this one (frames the recorder dropped leave gaps), stored width and height,
the source's width and height), then width*height bytes of grey (luma), row-major.

Times are on CLOCK_MONOTONIC, as the frame sets' ``t_ns`` (fip.sources.recording converts
the cameras' CLOCK_MONOTONIC_RAW) and the head poses. ``t_ns`` is when the frame left
UxPlay's video sink, which runs with ``sync=true`` (docs/measurements.md, "Live path"):
the phone showed it some time before, by AirPlay's latency. That latency is not assumed
anywhere: tools/mirror_labels.py estimates it per take (docs/recording.md).

A mirror frame stays on the phone's screen until the next one (iOS sends frames when the
picture changes), so ``at(t)`` (the newest frame received at or before t) is what the
screen showed; ``nearest(t)`` is the closest one in time.
"""
from __future__ import annotations

import os
import struct
from typing import Optional

import numpy as np

MAGIC = b'FIPMIR1\0'
HDR = struct.Struct('<8sQqIHHHH')


def pack(t_ns: int, pts_ns: int, n: int, grey: np.ndarray, src_wh: tuple[int, int]) -> bytes:
    """One record (header and pixels) for a uint8 H x W grey image."""
    g = np.ascontiguousarray(grey, np.uint8)
    h, w = g.shape
    return HDR.pack(MAGIC, int(t_ns), int(pts_ns), int(n), w, h, int(src_wh[0]), int(src_wh[1])) + g.tobytes()


class MirrorLog:
    """Index of a mirror.bin: frame times and offsets; images read on demand."""

    def __init__(self, path: str):
        self.path = path
        t, pts, n, off, wh, src = [], [], [], [], [], []
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            o = 0
            while o + HDR.size <= size:
                f.seek(o)
                magic, tn, pt, k, w, h, sw, sh = HDR.unpack(f.read(HDR.size))
                if magic != MAGIC or o + HDR.size + w * h > size:
                    break                       # the last record cut short when the recorder stopped
                t.append(tn)
                pts.append(pt)
                n.append(k)
                off.append(o + HDR.size)
                wh.append((w, h))
                src.append((sw, sh))
                o += HDR.size + w * h
        self.t = np.asarray(t, np.int64)
        self.pts = np.asarray(pts, np.int64)
        self.n = np.asarray(n, np.int64)
        self.off = off
        self.wh = wh
        self.src_wh = src
        self._fh = None

    def __len__(self) -> int:
        return len(self.off)

    def image(self, k: int) -> np.ndarray:
        if self._fh is None:
            self._fh = open(self.path, 'rb')
        w, h = self.wh[k]
        self._fh.seek(self.off[k])
        return np.frombuffer(self._fh.read(w * h), np.uint8).reshape(h, w)

    def index_at(self, t_ns: int) -> Optional[int]:
        """The newest frame received at or before t_ns (what the screen showed), or None."""
        k = int(np.searchsorted(self.t, t_ns, side='right'))
        return k - 1 if k > 0 else None

    def index_nearest(self, t_ns: int) -> Optional[int]:
        if not len(self):
            return None
        k = int(np.searchsorted(self.t, t_ns))
        if k == 0:
            return 0
        if k >= len(self):
            return len(self) - 1
        return k if self.t[k] - t_ns < t_ns - self.t[k - 1] else k - 1

    def at(self, t_ns: int, max_age_ns: Optional[int] = None) -> Optional[tuple[int, np.ndarray]]:
        """(t_ns of the frame, grey image) shown at t_ns: the newest received at or before it.
        A still picture brings no new frames, so by default a frame stays shown however old
        it is; max_age_ns limits that (e.g. when the stream is known to have stopped)."""
        k = self.index_at(t_ns)
        if k is None or (max_age_ns is not None and t_ns - self.t[k] > max_age_ns):
            return None
        return int(self.t[k]), self.image(k)

    def nearest(self, t_ns: int) -> Optional[tuple[int, np.ndarray]]:
        k = self.index_nearest(t_ns)
        return None if k is None else (int(self.t[k]), self.image(k))

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

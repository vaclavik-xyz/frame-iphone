"""The camera source interface: everything the tracker knows about the cameras.

The tracker never reads Frametop's ring, a recording or framevision directly. It takes
``FrameSet``s from a ``CameraSource``. Implementations:

- ``fip.sources.ftcamd.FtCamdSource``: Frametop's ft-camd ring (live, today).
- ``fip.sources.recording.RecordingSource``: a recording (offline evaluation).
- later, a source built on ~/Projects/framevision.

Times are ``CLOCK_MONOTONIC`` nanoseconds on the headset. A source converts its own
clocks (the mono cameras stamp ``CLOCK_MONOTONIC_RAW``) before handing frames out.
"""
from __future__ import annotations

import bisect
import json
import threading
from dataclasses import dataclass, field
from typing import Iterator, Optional, Protocol

import numpy as np

from .camera import Camera
from .geom import interp_pose


@dataclass
class CameraFrame:
    cam_id: str                       # calibration name, e.g. "slam_left"
    image: np.ndarray                 # uint8, H x W
    t_ns: int                         # capture time, CLOCK_MONOTONIC
    camera: Camera                    # intrinsics and head_from_cam extrinsics
    head_pose: Optional[np.ndarray]   # 4x4 world_from_head at t_ns, None if unknown
    dark: bool = False                # a near-black exposure (only light sources show)
    meta: dict = field(default_factory=dict)


@dataclass
class FrameSet:
    t_ns: int                         # the set's reference time (newest bright frame)
    frames: dict[str, CameraFrame]    # by cam_id; dark twins as "<cam_id>_dk"

    def bright(self) -> list[CameraFrame]:
        return [f for f in self.frames.values() if not f.dark]


class CameraSource(Protocol):
    def cameras(self) -> dict[str, Camera]:
        """The calibrated cameras this source delivers, by cam_id."""

    def sets(self) -> Iterator[FrameSet]:
        """Frame sets in time order. A live source blocks for the next one."""


class PoseHistory:
    """Head poses (world_from_head, 4x4) by CLOCK_MONOTONIC time; interpolated lookups."""

    MAX_GAP_NS = 50_000_000

    def __init__(self, keep_s: float = 0.0):
        """keep_s: if set, a live history keeps only the last keep_s seconds."""
        self.t: list[int] = []
        self.M: list[np.ndarray] = []
        self.keep_ns = int(keep_s * 1e9)
        self.lock = threading.Lock()

    def add(self, t_ns: int, M: np.ndarray) -> None:
        with self.lock:
            if self.t and t_ns <= self.t[-1]:
                return
            self.t.append(int(t_ns))
            self.M.append(np.asarray(M, float))
            if self.keep_ns and len(self.t) > 64 and self.t[-1] - self.t[0] > 1.5 * self.keep_ns:
                cut = bisect.bisect(self.t, self.t[-1] - self.keep_ns)
                del self.t[:cut], self.M[:cut]

    def at(self, t_ns: int) -> Optional[np.ndarray]:
        with self.lock:
            i = bisect.bisect(self.t, t_ns)
            if i == 0 or i >= len(self.t):
                return None
            t0, t1 = self.t[i - 1], self.t[i]
            if t1 - t0 > self.MAX_GAP_NS:
                return None
            A, B = self.M[i - 1], self.M[i]
        return interp_pose(A, B, (t_ns - t0) / (t1 - t0))

    @classmethod
    def from_jsonl(cls, path: str) -> 'PoseHistory':
        """poses.jsonl as frame/poselog writes it (ft-handpanel's format):
        {"t": ns, "hmd": {"m": [12 floats, 3x4 row-major], "r": result, "ok": bool}, ...}"""
        h = cls()
        with open(path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue          # a line cut short when the logger stopped
                hmd = d.get('hmd')
                if not hmd or not hmd.get('ok'):
                    continue
                M = np.eye(4)
                M[:3, :] = np.asarray(hmd['m'], float).reshape(3, 4)
                h.add(int(d['t']), M)
        return h

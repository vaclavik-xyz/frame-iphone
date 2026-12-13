"""Live frames from Frametop's ft-camd ring (FHRING01), as a CameraSource.

The layout is Frametop's ``hands/camd/fhring.md`` (on the Frame under
``~/.local/share/frametop/releases/current/hands/camd/``). Only what is needed here:

- header ``<8sIIIIQqQ16x`` (magic FHRING01, version 1, header_bytes, ncams, _, file_bytes,
  writer_pid, heartbeat_ns), then 8 cameras of ``<32s32siIIIIIQQQQQIf24x`` at offset 64.
- slot s of camera c at ``slot_offset + s * slot_bytes``: a 64-byte header ``<QQQQQIf16x``
  (seq, frame, capture_ns, dqbuf_ns, publish_ns, v4l2_seq, mean), then ``height`` rows of
  ``stride`` bytes. Sequence lock: a slot of frame n is complete while seq == 2n + 2.
- mono capture_ns is CLOCK_MONOTONIC_RAW; dqbuf_ns is CLOCK_MONOTONIC.

Which ring camera is which calibration camera comes from XRService's log (``Found camera``
and ``TrackingCameraInit`` lines), falling back to the mapping measured on our headset.
Not run live yet: the first live test is part of phase 1, step 3.
"""
from __future__ import annotations

import glob
import mmap
import os
import re
import struct
import time
from typing import Iterator, Optional

import numpy as np

from .. import factory_calib
from ..camera import Camera
from ..source import CameraFrame, FrameSet, PoseHistory

RING_MAGIC = b'FHRING01'
HDR = struct.Struct('<8sIIIIQqQ16x')
CAM = struct.Struct('<32s32siIIIIIQQQQQIf24x')
SLOT = struct.Struct('<QQQQQIf16x')
CAM_LATEST_OFF = 104
HEARTBEAT_OFF = 40
FLAG_DARK, FLAG_COLOR = 1, 2

# Measured on our Frame 2026-12-12 (XRService log): /dev/videoN -> calibration name.
DEFAULT_NODES = {9: 'slam_right', 13: 'slam_left', 6: 'upper_left', 7: 'upper_right'}

LOG_GLOBS = ['~/.local/share/Steam/logs/*.txt', '~/.steam/steam/logs/*.txt']


def ring_path() -> str:
    return '/run/user/%d/frametop-hands/cam-ring' % os.getuid()


def nodes_from_xrservice_log() -> dict[int, str]:
    """{video node: calibration name} from the newest XRService start in SteamVR's logs."""
    lines = []
    for g in LOG_GLOBS:
        for p in glob.glob(os.path.expanduser(g)):
            try:
                with open(p, errors='replace') as f:
                    lines += [l for l in f if 'Found camera' in l or 'TrackingCameraInit' in l]
            except OSError:
                pass
    lines.sort()                                           # each line starts with its date
    name_of_subdev, out = {}, {}
    for l in lines:
        m = re.search(r"Found camera '(\w+)'.*v4l_subdev=/dev/v4l-subdev(\d+)", l)
        if m:
            name_of_subdev[int(m.group(2))] = m.group(1)
            continue
        m = re.search(r'video device: /dev/video(\d+)\. v4l subdevice: /dev/v4l-subdev(\d+)', l)
        if m and int(m.group(2)) in name_of_subdev:
            out[int(m.group(1))] = name_of_subdev[int(m.group(2))]
    return out


class _RingCam:
    def __init__(self, i, fields):
        (sensor, name, self.node, self.format, self.width, self.height, self.stride, self.nslots,
         self.slot_offset, self.slot_bytes, _latest, _pub, _drop, self.flags, _dm) = fields
        self.index = i
        self.sensor = sensor.split(b'\0', 1)[0].decode()
        self.slug = name.split(b'\0', 1)[0].decode()
        self.dark = bool(self.flags & FLAG_DARK)
        self.color = bool(self.flags & FLAG_COLOR)
        self.latest_off = HDR.size + i * CAM.size + CAM_LATEST_OFF


class FtCamdSource:
    def __init__(self, cams: Optional[dict[str, Camera]] = None, poses: Optional[PoseHistory] = None,
                 path: Optional[str] = None, nodes: Optional[dict[int, str]] = None,
                 pair_ms: float = 5.0, poll_s: float = 0.002, time_shift_ms: float = 0.0):
        """time_shift_ms: added to every frame's capture time (so also to the moment its head
        pose is looked up at); for a camera whose stamps are off from the head poses' clock."""
        self._cams = cams if cams is not None else factory_calib.load()
        self.poses = poses
        self.path = path or ring_path()
        self.nodes = nodes or nodes_from_xrservice_log() or DEFAULT_NODES
        self.pair_ns = int(pair_ms * 1e6)
        self.poll_s = poll_s
        self.shift_ns = int(time_shift_ms * 1e6)
        self._open()

    def _open(self):
        fd = os.open(self.path, os.O_RDONLY)
        try:
            self.map = mmap.mmap(fd, 0, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)
        magic, version, _hb, ncams, _, file_bytes, self.writer_pid, _ = HDR.unpack_from(self.map, 0)
        if magic != RING_MAGIC or version != 1 or len(self.map) < file_bytes:
            raise RuntimeError('%s is not an FHRING01 v1 ring' % self.path)
        self.ring = [_RingCam(i, CAM.unpack_from(self.map, HDR.size + i * CAM.size)) for i in range(ncams)]
        self.seen = {}

    def cameras(self) -> dict[str, Camera]:
        return self._cams

    def alive(self, max_age_s: float = 1.0) -> bool:
        hb = struct.unpack_from('<Q', self.map, HEARTBEAT_OFF)[0]
        return hb != 0 and (time.clock_gettime_ns(time.CLOCK_MONOTONIC) - hb) < max_age_s * 1e9

    def _read(self, rc: _RingCam):
        """(fields, image) of the newest complete frame, or None."""
        for _ in range(3):
            n = struct.unpack_from('<Q', self.map, rc.latest_off)[0]
            if n == 0:
                return None
            off = rc.slot_offset + (n % rc.nslots) * rc.slot_bytes
            f = SLOT.unpack_from(self.map, off)
            if f[0] != 2 * n + 2:
                continue
            img = np.frombuffer(self.map, np.uint8, rc.stride * rc.height, off + SLOT.size)
            img = img.reshape(rc.height, rc.stride)[:, :rc.width].copy()
            if struct.unpack_from('<Q', self.map, off)[0] == f[0]:
                return f, img
        return None

    def _frame(self, rc: _RingCam, raw_minus_mono: int):
        cid = self.nodes.get(rc.node)
        cam = self._cams.get(cid) if cid else None
        if cam is None or rc.color or (cam.width, cam.height) != (rc.width, rc.height):
            return None
        r = self._read(rc)
        if r is None:
            return None
        (_, n, cap, dq, pub, vseq, mean), img = r
        t = cap - raw_minus_mono + self.shift_ns
        pose = self.poses.at(t) if self.poses else None
        return CameraFrame(cid, img, t, cam, pose, rc.dark,
                           dict(frame=n, capture_raw_ns=cap, dqbuf_ns=dq, publish_ns=pub, v4l2_seq=vseq))

    def sets(self, stale_s: float = 3.0) -> Iterator[FrameSet]:
        """A set whenever both side cameras have a new frame within pair_ms of each other,
        with the newest frame of every other camera. Ends when the ring's heartbeat has been
        stale for stale_s: ft-camd stopped, or restarted with a new ring (open a new source)."""
        last = {}
        stale_since = None
        while True:
            if not self.alive(2.0):
                stale_since = stale_since or time.monotonic()
                if time.monotonic() - stale_since > stale_s:
                    return
                time.sleep(0.2)
                continue
            stale_since = None
            raw_minus_mono = (time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                              - time.clock_gettime_ns(time.CLOCK_MONOTONIC))
            frames = {}
            for rc in self.ring:
                f = self._frame(rc, raw_minus_mono)
                if f is not None:
                    frames[f.cam_id + ('_dk' if f.dark else '')] = f
            sl, sr = frames.get('slam_left'), frames.get('slam_right')
            key = (sl.meta['frame'], sr.meta['frame']) if sl and sr else None
            if key and key != last.get('sides') and abs(sl.t_ns - sr.t_ns) <= self.pair_ns:
                last['sides'] = key
                yield FrameSet(max(sl.t_ns, sr.t_ns), frames)
            else:
                time.sleep(self.poll_s)

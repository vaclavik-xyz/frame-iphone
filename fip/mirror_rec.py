"""Record the AirPlay mirror next to a take (frame/record.sh with FIP_MIRROR=1).

Reads UxPlay's decoded frames as fip.airplay does (``tcpclientsrc ! gdpdepay`` from
frame/airplay.sh's loopback port; tcpserversink repeats the stream header to a late
client, so this can join while fip.live also reads), converts them to grey in GStreamer,
shrinks them in Python to ``--long`` px on the long side and appends them to
``mirror.bin`` (fip/sources/mirror.py) with their arrival time on CLOCK_MONOTONIC, the
clock of the frame sets and head poses. On exit it writes ``mirror.json`` next to it:
frames, sizes, rate, bytes.

The side cameras see the screen at well under 200 px (docs/detection.md), so 320 px grey
keeps more than they can show; about 47 KB a portrait frame.

Run it with the project venv (it sees the system's gi, frame/setup.sh):

    .venv/bin/python -m fip.mirror_rec OUT/mirror.bin --seconds 33 [--port 38790] [--long 320]

Stops after --seconds, or on SIGINT/SIGTERM. Without a stream (nobody mirroring) it keeps
trying to connect until then and writes an empty file.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import sys
import time

import cv2
import numpy as np

from .sources.mirror import pack


def shrink_grey(img: np.ndarray, long_side: int) -> np.ndarray:
    """An RGBA (H x W x 4) or grey frame shrunk to long_side on its long side (area
    averaging), then made grey: shrinking first is about 25 x less work for the colour
    conversion at 888 x 1920."""
    h, w = img.shape[:2]
    f = long_side / float(max(h, w))
    if f < 1.0:
        img = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return np.ascontiguousarray(img)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--seconds', type=float, required=True)
    ap.add_argument('--port', type=int, default=38790)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--long', type=int, default=320, help='long side of the stored frames, px')
    a = ap.parse_args(argv)

    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    Gst.init(None)

    stop = {'v': False}

    def on_sig(*_):
        stop['v'] = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    t_start = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    deadline = t_start + int(a.seconds * 1e9)
    n = frames = nbytes = connects = 0
    sizes: collections.Counter = collections.Counter()
    first = last = None
    work_ms = []
    # frame/airplay.sh sends RGBA already; a full-size videoconvert to GRAY8 cost about
    # 0.75 of a Frame core at 888 x 1920, 60 fps (2026-12-16), shrinking in OpenCV first less
    desc = ('tcpclientsrc host=%s port=%d ! gdpdepay ! appsink name=sink max-buffers=8 drop=false sync=false'
            % (a.host, a.port))
    with open(a.out, 'wb', buffering=1 << 20) as fo:
        while not stop['v'] and time.clock_gettime_ns(time.CLOCK_MONOTONIC) < deadline:
            p = Gst.parse_launch(desc)
            sink = p.get_by_name('sink')
            p.set_state(Gst.State.PLAYING)
            connects += 1
            bus = p.get_bus()
            while not stop['v'] and time.clock_gettime_ns(time.CLOCK_MONOTONIC) < deadline:
                sample = sink.emit('try-pull-sample', 100 * Gst.MSECOND)
                if bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS) is not None:
                    break                                   # no server, or it went away: reconnect
                if sample is None:
                    continue
                t = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                n += 1
                s = sample.get_caps().get_structure(0)
                w, h = s.get_value('width'), s.get_value('height')
                fmt = s.get_value('format')
                ch = {'RGBA': 4, 'RGBx': 4, 'BGRA': 4, 'BGRx': 4, 'GRAY8': 1}.get(fmt)
                if ch is None:
                    print('mirror_rec: unexpected format %s' % fmt, file=sys.stderr)
                    stop['v'] = True
                    break
                buf = sample.get_buffer()
                pts = buf.pts if buf.pts != Gst.CLOCK_TIME_NONE else -1
                ok, info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue
                try:
                    stride = info.size // h
                    img = np.frombuffer(info.data, np.uint8, h * stride).reshape(h, stride)[:, :w * ch]
                    img = img.reshape(h, w, ch) if ch > 1 else img
                    if fmt.startswith('BGR'):
                        img = img[..., [2, 1, 0, 3]]
                    small = shrink_grey(img, a.long)
                finally:
                    buf.unmap(info)
                rec = pack(t, pts, n, small, (w, h))
                fo.write(rec)
                frames += 1
                nbytes += len(rec)
                sizes['%dx%d' % (w, h)] += 1
                first = t if first is None else first
                last = t
                work_ms.append((time.clock_gettime_ns(time.CLOCK_MONOTONIC) - t) / 1e6)
            p.set_state(Gst.State.NULL)
            if not stop['v']:
                time.sleep(0.3)
    t_end = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    span = (last - first) / 1e9 if frames > 1 else 0.0
    summary = dict(file=os.path.basename(a.out), frames=frames, received=n, bytes=nbytes,
                   start_mono_ns=t_start, end_mono_ns=t_end, first_frame_ns=first, last_frame_ns=last,
                   fps=(frames - 1) / span if span > 0 else None,
                   mb_per_s=nbytes / 1e6 / span if span > 0 else None,
                   mb_per_s_of_take=nbytes / 1e6 / max((t_end - t_start) / 1e9, 1e-9),
                   source_sizes=dict(sizes), long=a.long, port=a.port, connects=connects,
                   work_ms_median=float(np.median(work_ms)) if work_ms else None,
                   work_ms_p99=float(np.percentile(work_ms, 99)) if work_ms else None)
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'mirror.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary), file=sys.stderr)


if __name__ == '__main__':
    main()

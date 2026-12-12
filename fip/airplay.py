"""The AirPlay mirror's frames, from UxPlay over loopback TCP.

UxPlay runs (in its podman image, frame/airplay.sh) with a video sink of
``videoconvert ! video/x-raw,format=RGBA ! gdppay ! tcpserversink host=127.0.0.1``: its
decoded frames go over loopback TCP with GDP framing, so their caps (size, format) travel
with them; the mirror changes size when the phone turns. GDP sends the caps once, at the
start of the stream; tcpserversink repeats that stream header to every client that
connects later, which shmsink does not (a late shmsrc reader fails with "Received a
buffer without first receiving caps", tested 2026-12-12). This reads them with
``tcpclientsrc ! gdpdepay ! appsink`` through the host's GStreamer Python bindings (gi),
keeping the newest frame and a short history of small grey copies (for matching the
screen's content against the cameras later).

Run it with a Python that sees the system's ``gi`` (the project venv is made with
``--system-site-packages``, frame/setup.sh).
"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

THUMB_LONG = 160          # the grey history's long side, px
THUMB_EVERY = 3           # keep a grey copy of every 3rd frame (about 10 a second)


@dataclass
class Mirror:
    image: np.ndarray       # H x W x 4 RGBA, uint8
    t_ns: int               # CLOCK_MONOTONIC when it arrived here
    n: int                  # frame counter


class AirPlayFrames:
    def __init__(self, port: int = 38790, host: str = '127.0.0.1', history: int = 30):
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        self.Gst = Gst
        self.host, self.port = host, port
        self.lock = threading.Lock()
        self.latest: Optional[Mirror] = None
        self.thumbs: collections.deque = collections.deque(maxlen=history)   # (t_ns, grey)
        self.n = 0
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _pipeline(self):
        desc = ('tcpclientsrc host=%s port=%d ! gdpdepay ! videoconvert ! video/x-raw,format=RGBA ! '
                'appsink name=sink max-buffers=1 drop=true sync=false' % (self.host, self.port))
        p = self.Gst.parse_launch(desc)
        return p, p.get_by_name('sink')

    def _run(self):
        Gst = self.Gst
        while not self.stop:
            p, sink = self._pipeline()
            p.set_state(Gst.State.PLAYING)
            bus = p.get_bus()
            while not self.stop:
                sample = sink.emit('try-pull-sample', 200 * Gst.MSECOND)
                msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None:
                    break                              # the writer went away: reconnect
                if sample is None:
                    continue
                self._take(sample)
            p.set_state(Gst.State.NULL)
            time.sleep(0.5)

    def _take(self, sample):
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value('width'), s.get_value('height')
        buf = sample.get_buffer()
        ok, info = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return
        try:
            stride = info.size // h
            img = np.frombuffer(info.data, np.uint8, h * stride).reshape(h, stride)[:, :w * 4]
            img = img.reshape(h, w, 4).copy()
        finally:
            buf.unmap(info)
        t = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        thumb = None
        if self.n % THUMB_EVERY == 0:
            f = THUMB_LONG / max(w, h)
            small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
            thumb = cv2.cvtColor(small, cv2.COLOR_RGBA2GRAY)
        with self.lock:
            self.n += 1
            self.latest = Mirror(img, t, self.n)
            if thumb is not None:
                self.thumbs.append((t, thumb))

    def get(self) -> Optional[Mirror]:
        with self.lock:
            return self.latest

    def close(self):
        self.stop = True

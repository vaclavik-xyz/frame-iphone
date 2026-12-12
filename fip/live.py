"""Live: the iPhone's AirPlay mirror drawn on the real phone in SteamVR.

Threads:
- head: samples the HMD pose from SteamVR at 250 Hz into a PoseHistory (camera frames
  are matched to it by their capture time);
- tracker: frame sets from the camera source (today ft-camd's ring), PhoneTracker, then
  the PoseFilter in the world frame;
- AirPlayFrames: the newest mirror frame from UxPlay (frame/airplay.sh);
- main: about 90 times a second, the filtered pose predicted ``--lead`` seconds ahead goes
  to the overlay, and a new mirror frame becomes its texture.

The overlay hides when the phone hasn't been seen for ``--hold`` seconds, unless ft-hands
(optional, Frametop's hands file) shows the hand that held it: then the screen follows
that hand's palm for up to ``--hand-hold`` seconds. While nothing is tracked, the tracker
also searches near the hands at full size. A status line
goes to stderr every 5 s. ``--log FILE`` writes one CSV line per tracker result.

usage (on the Frame, project venv): python -m fip.live [--lead 0.03] [--hold 0.4] [--log FILE]
                                                    [--no-mirror] [--test-pattern]
"""
from __future__ import annotations

import argparse
import sys
import threading
import time

import numpy as np

from . import factory_calib
from .display import anchored_offset, overlay_matrix, overlay_width
from .identity import ISLAND_FROM_TOP_MM
from .filter import PoseFilter
from .hands import HandsReader
from .source import PoseHistory
from .sources.ftcamd import FtCamdSource
from .tracker import PhoneTracker


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def from34(m) -> np.ndarray:
    M = np.eye(4)
    for r in range(3):
        for c in range(4):
            M[r, c] = m.m[r][c]
    return M


def mat34(M):
    import openvr
    m = openvr.HmdMatrix34_t()
    for r in range(3):
        for c in range(4):
            m.m[r][c] = float(M[r, c])
    return m


def test_pattern(w=330, h=717) -> np.ndarray:
    """A portrait RGBA card with a top marker, for checking placement without AirPlay."""
    img = np.full((h, w, 4), 255, np.uint8)
    img[..., :3] = (40, 90, 160)
    img[:40, :, :3] = (240, 200, 40)                  # the top (island end)
    img[::60, :, :3] = 255
    img[:, ::60, :3] = 255
    img[h // 2 - 4:h // 2 + 4, :, :3] = (220, 40, 40)
    return img


class Live:
    def __init__(self, a):
        import openvr
        self.a = a
        openvr.init(openvr.VRApplication_Overlay)
        self.openvr = openvr
        self.sys = openvr.VRSystem()
        self.ov = openvr.IVROverlay()
        self.handle = self.ov.createOverlay('frame-iphone.screen', 'iPhone')
        self.ov.setOverlaySortOrder(self.handle, 5)
        from .sharedtex import SharedTexture
        self.tex = SharedTexture(self.ov, self.handle)
        self.heads = PoseHistory(keep_s=10.0)
        self.filter = PoseFilter()
        self.lock = threading.Lock()
        self.seen_ns = 0
        self.offset_x = 0.0
        self.hand_offset = None                   # phone minus palm (world) at the last sighting
        self.palm_world = None                    # (t_ns, world point) of the hand nearest it
        self.hands = None if a.no_hands else HandsReader()
        self.stats = dict(sets=0, posed=0, step_ms=[], kinds={})
        self.stop = False
        self.mirror = None
        if not a.no_mirror:
            from .airplay import AirPlayFrames
            self.mirror = AirPlayFrames(port=a.port)
        self.logf = open(a.log, 'a') if a.log else None
        threading.Thread(target=self._heads, daemon=True).start()
        threading.Thread(target=self._track, daemon=True).start()

    # ---- threads

    def _heads(self):
        openvr = self.openvr
        poses = (openvr.TrackedDevicePose_t * 1)()
        period = 0.004
        while not self.stop:
            t = now_ns()
            self.sys.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0, poses)
            if poses[0].bPoseIsValid:
                self.heads.add(t, from34(poses[0].mDeviceToAbsoluteTracking))
            time.sleep(max(0.0, period - (now_ns() - t) / 1e9))

    def _track(self):
        while not self.stop:
            try:
                src = FtCamdSource(cams=factory_calib.load(), poses=self.heads)
            except (OSError, RuntimeError) as e:
                print('camera source not ready (%s); retrying' % e, file=sys.stderr)
                time.sleep(2.0)
                continue
            tracker = PhoneTracker(src.cameras())
            for fs in src.sets():
                if self.stop:
                    return
                if any(f.head_pose is None for f in fs.bright()):
                    continue                     # the head history doesn't reach this set yet
                palms = self._palms(fs)
                t0 = time.perf_counter()
                r = tracker.step(fs, hints=[p for p, _ in palms] or None)
                ms = (time.perf_counter() - t0) * 1000
                with self.lock:
                    st = self.stats
                    st['sets'] += 1
                    st['step_ms'].append(ms)
                    st['kinds'][r.kind] = st['kinds'].get(r.kind, 0) + 1
                    if r.world is not None:
                        st['posed'] += 1
                        self.filter.update(r.t_ns / 1e9, r.world)
                        self.seen_ns = r.t_ns
                        self.offset_x = anchored_offset(tracker.size[0] * r.pose.scale, r.island_mm,
                                                        self.a.island_from_top)
                        near = [w for _, w in palms if np.linalg.norm(w - r.world[:3, 3]) < 0.15]
                        self.hand_offset = (r.world[:3, 3] - near[0]) if near else None
                    if palms:
                        p_w = [w for _, w in palms]
                        ref = self.filter.M[:3, 3] if self.filter.M is not None else p_w[0]
                        self.palm_world = (r.t_ns, min(p_w, key=lambda w: np.linalg.norm(w - ref)))
                if self.logf and r.world is not None:
                    p = r.world[:3, 3]
                    self.logf.write('%d,%s,%.5f,%.5f,%.5f,%.1f,%.2f\n' % (r.t_ns, r.kind, *p, r.island, ms))
            print('camera ring went stale; reopening', file=sys.stderr)

    def _palms(self, fs):
        """[(palm in this set's head frame, palm in the world)] from ft-hands, if it runs and
        its hands are within 100 ms of this set; [] otherwise."""
        if self.hands is None:
            return []
        hs = self.hands.read()
        if hs is None or not hs.hands or abs(hs.capture_ns - fs.t_ns) > 100_000_000:
            return []
        H_cap = self.heads.at(hs.capture_ns)
        f = next(iter(fs.bright()), None)
        H_set = f.head_pose if f is not None else None
        if H_cap is None or H_set is None:
            return []
        out = []
        for h in hs.hands:
            w = H_cap[:3, :3] @ h.palm + H_cap[:3, 3]
            out.append((np.linalg.inv(H_set)[:3, :3] @ w + np.linalg.inv(H_set)[:3, 3], w))
        return out

    # ---- main loop

    def run(self):
        openvr = self.openvr
        shown = False
        last_status = time.monotonic()
        last_frame = -1
        landscape = False
        if self.a.test_pattern or self.mirror is None:
            self.tex.show(test_pattern())
        while True:
            t = now_ns()
            if self.mirror is not None and not self.a.test_pattern:
                m = self.mirror.get()
                if m is not None and m.n != last_frame:
                    last_frame = m.n
                    landscape = m.image.shape[1] > m.image.shape[0]
                    try:
                        self.tex.show(m.image)
                    except RuntimeError as e:
                        print('mirror frame not shown: %s' % e, file=sys.stderr)
            with self.lock:
                M = self.filter.predict(t / 1e9 + self.a.lead)
                fresh = t - self.seen_ns < self.a.hold * 1e9
                # lost, but a hand carried it: follow the hand for a moment (position only)
                if (M is not None and not fresh and self.hand_offset is not None and self.palm_world
                        and t - self.seen_ns < self.a.hand_hold * 1e9
                        and t - self.palm_world[0] < self.a.hold * 1e9):
                    M = M.copy()
                    M[:3, 3] = self.palm_world[1] + self.hand_offset
                    fresh = True
            show = M is not None and fresh and (self.mirror is None or self.a.test_pattern or last_frame >= 0)
            if show:
                O = overlay_matrix(M, landscape, offset_m=(self.offset_x + self.a.nudge / 1000, 0.0))
                self.ov.setOverlayWidthInMeters(self.handle, overlay_width(landscape))
                self.ov.setOverlayTransformAbsolute(self.handle, openvr.TrackingUniverseStanding, mat34(O))
            if show != shown:
                (self.ov.showOverlay if show else self.ov.hideOverlay)(self.handle)
                shown = show
            if time.monotonic() - last_status > 5.0:
                last_status = time.monotonic()
                with self.lock:
                    st = self.stats
                    ms = np.array(st['step_ms']) if st['step_ms'] else np.zeros(1)
                    print('sets %d  posed %d  kinds %s  step ms median %.1f p90 %.1f  mirror frames %s  shown %s'
                          % (st['sets'], st['posed'], st['kinds'], np.median(ms), np.percentile(ms, 90),
                             None if self.mirror is None else self.mirror.n, shown), file=sys.stderr, flush=True)
                    st.update(sets=0, posed=0, step_ms=[], kinds={})
            ev = openvr.VREvent_t()
            while self.sys.pollNextEvent(ev):
                if ev.eventType == openvr.VREvent_Quit:
                    return
            time.sleep(1 / 90)

    def close(self):
        self.stop = True
        try:
            self.ov.hideOverlay(self.handle)
            self.ov.destroyOverlay(self.handle)
        finally:
            self.openvr.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lead', type=float, default=0.03, help='draw this far ahead of the last capture (s)')
    ap.add_argument('--hold', type=float, default=0.4, help='hide after this long without the phone (s)')
    ap.add_argument('--port', type=int, default=38790, help="frame/airplay.sh's loopback port")
    ap.add_argument('--no-mirror', action='store_true', help='no AirPlay: draw a test card')
    ap.add_argument('--test-pattern', action='store_true',
                    help='draw the test card instead of the mirror (frames are still read)')
    ap.add_argument('--island-from-top', type=float, default=ISLAND_FROM_TOP_MM,
                    help="the island's centre below the display's top edge, mm (unverified default)")
    ap.add_argument('--nudge', type=float, default=0.0, help='extra shift towards the top, mm')
    ap.add_argument('--no-hands', action='store_true', help="don't read ft-hands' hands")
    ap.add_argument('--hand-hold', type=float, default=1.5,
                    help='after losing the phone, keep it with the hand that held it this long (s)')
    ap.add_argument('--log')
    a = ap.parse_args()
    app = Live(a)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == '__main__':
    main()

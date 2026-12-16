"""Live: the iPhone's AirPlay mirror drawn on the real phone in SteamVR.

Threads:
- head: samples the HMD pose from SteamVR at 250 Hz into a PoseHistory (camera frames
  are matched to it by their capture time);
- tracker: frame sets from the camera source (today ft-camd's ring), PhoneTracker, then
  the pose filter (fip/filter.py, ``--filter-class``) in the world frame;
- AirPlayFrames: the newest mirror frame from UxPlay (frame/airplay.sh);
- main: about 90 times a second, the filtered pose predicted ``--lead`` seconds ahead goes
  to the overlay, and a new mirror frame becomes its texture.

The overlay hides when the phone hasn't been seen for ``--hold`` seconds, unless ft-hands
(optional, Frametop's hands file) shows the hand that held it: then the screen follows
that hand's palm for up to ``--hand-hold`` seconds. While nothing is tracked, the tracker
also searches near the hands at full size. A status line
goes to stderr every 5 s. ``--log FILE`` writes one CSV line per tracker result.

``--imu [PORT]`` (off by default): the phone's own IMU from the FrameMotion app (docs/imu.md),
received on UDP PORT (38800); the overlay then draws fip.fusion.ImuPoseFilter's pose (camera
poses fused with the gyro and accelerometer, predicted from the newest IMU sample), and
falls back to the camera-only filter by itself when the IMU stops.

``--finger-cutout MODEL`` (off by default; the flat overlay only, not --model3d): a worker
thread (fip.fingers.FingerCutout) finds where fingers cover the screen in the tracked sets
and the overlay's picture is made transparent there, so the passthrough shows the real
finger (docs/fingers.md).

usage (on the Frame, project venv): python -m fip.live [--lead 0.03] [--hold 0.4] [--log FILE]
                                                    [--no-mirror] [--test-pattern]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

from . import factory_calib
from .bezel import PhoneBezel
from .display import anchored_offset, overlay_matrix, overlay_width
from .identity import ISLAND_FROM_TOP_MM
from .filter import FILTERS, make_filter
from .fingers import MaskParams, apply_alpha, picture_alpha, up_plus_y
from .hands import HandFollow, HandsReader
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


def _mat4(M: np.ndarray | None) -> list[list[float]] | None:
    return None if M is None else np.asarray(M, dtype=float).tolist()


def pose_log_line(t_ns: int, t_done_ns: int, world: np.ndarray | None, kind: str, step_ms: float) -> str:
    """One JSONL line for --pose-log: a tracker result and when it became ready."""
    return json.dumps({
        't_ns': int(t_ns),
        't_done_ns': int(t_done_ns),
        'world': _mat4(world),
        'kind': str(kind),
        'step_ms': float(step_ms),
    })


def render_log_line(t_ns: int, shown: bool, drawn: np.ndarray | None, overlay: np.ndarray | None,
                    src: str | None = None) -> str:
    """One JSONL line for --render-log: one main-loop tick's predicted and sent poses, and with
    --imu which filter drew it ('fused' or 'camera')."""
    d = {
        't_ns': int(t_ns),
        'shown': bool(shown),
        'drawn': _mat4(drawn),
        'overlay': _mat4(overlay),
    }
    if src is not None:
        d['src'] = src
    return json.dumps(d)


def step_alpha(alpha: float, want: bool, dt: float, fade_in: float = 0.08, fade_out: float = 0.25) -> float:
    """Smoothly ramp overlay alpha in [0, 1] to avoid harsh 1/0 blinking during brief dropouts."""
    dt = max(0.0, float(dt))
    if want:
        if fade_in <= 0.0:
            return 1.0
        return min(1.0, alpha + dt / fade_in)
    if fade_out <= 0.0:
        return 0.0
    return max(0.0, alpha - dt / fade_out)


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
        self.sbs = None
        self.eye_l = None
        self.eye_r = None
        self._sbs_poses = (openvr.TrackedDevicePose_t * 1)()
        self._vsync_to_photons = 0.015
        self._frame_period = 1.0 / 90.0
        self.tex = None
        if getattr(a, 'model3d', None):
            from .phone3d.gl_sbs import SteamVRSbsOverlay
            self.sbs = SteamVRSbsOverlay(self.ov, self.handle, a.model3d)
            self.eye_l = from34(self.sys.getEyeToHeadTransform(openvr.Eye_Left))
            self.eye_r = from34(self.sys.getEyeToHeadTransform(openvr.Eye_Right))
            try:
                v2p = float(self.sys.getFloatTrackedDeviceProperty(
                    openvr.k_unTrackedDeviceIndex_Hmd, openvr.Prop_SecondsFromVsyncToPhotons_Float))
                if 0.0 < v2p < 0.06:
                    self._vsync_to_photons = v2p
                hz = float(self.sys.getFloatTrackedDeviceProperty(
                    openvr.k_unTrackedDeviceIndex_Hmd, openvr.Prop_DisplayFrequency_Float))
                if 40.0 <= hz <= 240.0:
                    self._frame_period = 1.0 / hz
            except Exception:
                pass
        else:
            from .sharedtex import SharedTexture
            self.tex = SharedTexture(self.ov, self.handle)
        self.heads = PoseHistory(keep_s=10.0)
        self.filter = make_filter(getattr(a, 'filter_class', 'kalman'),
                                  **dict(_filter_kv(kv) for kv in getattr(a, 'filter', None) or []))
        self.imu = None
        self.imu_log = None
        if getattr(a, 'imu', None) is not None:
            from .fusion import ImuPoseFilter
            from .imu import ImuBuffer, ImuReceiver, RawLog
            self.imu_log = RawLog(a.imu_log) if getattr(a, 'imu_log', None) else None
            self.imu = ImuReceiver(a.imu, buffer=ImuBuffer(shift_s=a.imu_shift / 1000.0), raw_log=self.imu_log,
                                   advertise=True).start()
            self.filter = ImuPoseFilter(self.imu.buffer, camera=self.filter,
                                        **dict(_filter_kv(kv) for kv in getattr(a, 'imu_filter', None) or []))
            print('imu: listening on UDP %d (mDNS %s)' % (self.imu.port, self.imu.adv.how if self.imu.adv else None),
                  file=sys.stderr)
        self.lock = threading.Lock()
        self.seen_ns = 0
        self.offset_x = 0.0
        self.bezel = None if getattr(a, 'no_bezel', False) else PhoneBezel()
        self.width_m: float | None = None
        self.follow = HandFollow()
        self.hands = None if a.no_hands else HandsReader()
        self.stats = dict(sets=0, posed=0, step_ms=[], kinds={})
        self.stop = False
        self.mirror = None
        if not a.no_mirror:
            from .airplay import AirPlayFrames
            self.mirror = AirPlayFrames(port=a.port)
        self.logf = open(a.log, 'a', buffering=1) if a.log else None   # line-buffered: readable live
        self.headf = open(a.head_log, 'a', buffering=1) if a.head_log else None
        self.posef = open(a.pose_log, 'a', buffering=1) if a.pose_log else None
        self.renderf = open(a.render_log, 'a', buffering=1) if a.render_log else None
        self.dumped_ns, self.dumped = 0, []
        self.cutout = None                         # fip.fingers.FingerCutout, made with the tracker
        if getattr(a, 'finger_cutout', None) and self.sbs is not None:
            print('--finger-cutout works on the flat overlay only; ignored with --model3d', file=sys.stderr)
            a.finger_cutout = None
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
                M = from34(poses[0].mDeviceToAbsoluteTracking)
                self.heads.add(t, M)
                if self.headf:                   # poselog's format (PoseHistory.from_jsonl)
                    self.headf.write(json.dumps({'t': t, 'hmd': {'m': [round(float(v), 6) for v in M[:3].ravel()],
                                                                 'ok': True}}) + '\n')
            time.sleep(max(0.0, period - (now_ns() - t) / 1e9))

    def _track(self):
        while not self.stop:
            try:
                src = FtCamdSource(cams=factory_calib.load(), poses=self.heads, time_shift_ms=self.a.time_shift)
            except (OSError, RuntimeError) as e:
                print('camera source not ready (%s); retrying' % e, file=sys.stderr)
                time.sleep(2.0)
                continue
            net = None
            if self.a.net:
                if getattr(self.a, 'corners', None):
                    from .corner_net import HybridScreenNet
                    net = HybridScreenNet(self.a.net, self.a.corners,
                                          **dict(_hybrid_kv(kv) for kv in getattr(self.a, 'hybrid', None) or []))
                else:
                    from .screen_net import ScreenNet
                    net = ScreenNet(self.a.net)
            tracker = PhoneTracker(src.cameras(), net=net, lit=not self.a.no_lit)
            if getattr(self.a, 'finger_cutout', None):
                from .fingers import FingerCutout
                if self.cutout is not None:
                    self.cutout.close()
                params = MaskParams(**dict(_filter_kv(kv) for kv in getattr(self.a, 'finger', None) or []))
                self.cutout = FingerCutout(self.a.finger_cutout, tracker.cams, params, self.a.finger_fuse,
                                           lens=tracker.masks, kind=self.a.finger_kind)
                self.cutout.start()
            for fs in src.sets():
                if self.stop:
                    return
                if any(f.head_pose is None for f in fs.bright()):
                    continue                     # the head history doesn't reach this set yet
                try:
                    palms = self._palms(fs)
                except Exception as e:                 # optional input: never stop tracking for it
                    print('hands not read: %s' % e, file=sys.stderr)
                    palms = []
                t0 = time.perf_counter()
                r = tracker.step(fs, hints=[p for _, p, _ in palms] or None)
                ms = (time.perf_counter() - t0) * 1000
                with self.lock:
                    st = self.stats
                    st['sets'] += 1
                    st['step_ms'].append(ms)
                    st['kinds'][r.kind] = st['kinds'].get(r.kind, 0) + 1
                    if r.world is not None:
                        st['posed'] += 1
                        self.filter.update(r.t_ns / 1e9, r.world, kind=r.kind)
                        self.seen_ns = r.t_ns
                        self.offset_x = anchored_offset(tracker.size[0] * r.pose.scale, r.island_mm,
                                                        self.a.island_from_top)
                        self.follow.sighting(r.t_ns, r.world[:3, 3], [(i, w) for i, _, w in palms])
                    elif palms:
                        self.follow.hands(r.t_ns, [(i, w) for i, _, w in palms])
                if self.cutout is not None:
                    if r.pose is None:
                        self.cutout.submit(fs, None, tracker.size)
                    elif tracker.posed % max(1, self.a.finger_every) == 0:
                        self.cutout.submit(fs, r.pose, tracker.size, r.world)
                if self.posef:
                    self.posef.write(pose_log_line(r.t_ns, now_ns(), r.world, r.kind, ms) + '\n')
                if self.a.dump_lost and r.world is None:
                    self._dump(fs)
                if self.logf and r.world is not None:
                    p = r.world[:3, 3]
                    # head yaw/pitch at capture (OpenVR looks along -z) and the result's age
                    # when logged, to tell a wandering screen caused by head turns from noise
                    fwd = -fs.bright()[0].head_pose[:3, 2]
                    yaw = np.degrees(np.arctan2(fwd[0], -fwd[2]))
                    pitch = np.degrees(np.arcsin(np.clip(fwd[1], -1, 1)))
                    age = (now_ns() - r.t_ns) / 1e6
                    self.logf.write('%d,%s,%.5f,%.5f,%.5f,%.1f,%.2f,%.2f,%.2f,%.1f\n'
                                    % (r.t_ns, r.kind, *p, r.island, ms, yaw, pitch, age))
            print('camera ring went stale; reopening', file=sys.stderr)

    def _dump(self, fs):
        """--dump-lost: the side cameras' images about twice a second while nothing is tracked,
        keeping the newest 120 sets, to see afterwards why the phone wasn't found."""
        if fs.t_ns - self.dumped_ns < 0.5e9:
            return
        import cv2
        os.makedirs(self.a.dump_lost, exist_ok=True)
        names = []
        for k in ('slam_left', 'slam_right'):
            f = fs.frames.get(k)
            if f is not None:
                names.append(os.path.join(self.a.dump_lost, '%d_%s.png' % (fs.t_ns, k)))
                cv2.imwrite(names[-1], f.image)
        self.dumped.append(names)
        while len(self.dumped) > 120:
            for n in self.dumped.pop(0):
                try:
                    os.unlink(n)
                except OSError:
                    pass
        self.dumped_ns = fs.t_ns

    def _palms(self, fs):
        """[(hand id, palm in this set's head frame, palm in the world)] from ft-hands, if it
        runs and its hands are within 100 ms of this set; [] otherwise."""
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
            Hi = np.linalg.inv(H_set)
            out.append((h.id, Hi[:3, :3] @ w + Hi[:3, 3], w))
        return out

    # ---- main loop

    def _photon_head_pose(self, t: int):
        """Predict HMD world pose at display photon time for rock-solid 3D SBS parallax."""
        try:
            ok, since_vsync, _ = self.sys.getTimeSinceLastVsync()
            ahead = (self._frame_period - float(since_vsync)) + self._vsync_to_photons if ok else self._vsync_to_photons
            ahead = float(np.clip(ahead, 0.0, 0.05))
            self.sys.getDeviceToAbsoluteTrackingPose(
                self.openvr.TrackingUniverseStanding, ahead, self._sbs_poses)
            if self._sbs_poses[0].bPoseIsValid:
                return from34(self._sbs_poses[0].mDeviceToAbsoluteTracking)
        except Exception:
            pass
        head_w = self.heads.at(t)
        if head_w is None:
            with self.heads.lock:
                head_w = self.heads.M[-1] if self.heads.M else None
        return head_w

    def run(self):
        openvr = self.openvr
        shown = False
        alpha = 0.0
        last_alpha = -1.0
        last_tick_ns = now_ns()
        last_status = time.monotonic()
        last_frame = -1
        landscape = False
        pic = None                                # the picture last shown (flat overlay), for --finger-cutout
        cut_seen, cut_on = 0, False
        M_last = None
        if self.a.test_pattern or self.mirror is None:
            pat = test_pattern()
            if self.sbs is not None:
                self.sbs.update_screen(pat)
            else:
                pic = pat
                self._show(pat, False, None)
        while True:
            t = now_ns()
            dt = (t - last_tick_ns) / 1e9
            last_tick_ns = t
            if self.mirror is not None and not self.a.test_pattern:
                m = self.mirror.get()
                if m is not None and m.n != last_frame:
                    last_frame = m.n
                    landscape = m.image.shape[1] > m.image.shape[0]
                    try:
                        if self.sbs is not None:
                            self.sbs.update_screen(m.image)
                        else:
                            pic = m.image
                            cut_on = self._show(pic, landscape, M_last)
                    except RuntimeError as e:
                        print('mirror frame not shown: %s' % e, file=sys.stderr)
            if self.cutout is not None and pic is not None:
                # a new cut-out, or the shown one went stale: the same picture again
                v = self.cutout.version
                if v != cut_seen or (cut_on and self._cut(t) is None):
                    cut_seen = v
                    try:
                        cut_on = self._show(pic, landscape, M_last)
                    except RuntimeError as e:
                        print('cut-out not shown: %s' % e, file=sys.stderr)
            with self.lock:
                M = self.filter.predict(t / 1e9 + self.a.lead)
                fresh = t - self.seen_ns < self.a.hold * 1e9
                # lost, but the hand that held it is seen: follow it for a moment (position only)
                if M is not None and not fresh and t - self.seen_ns < self.a.hand_hold * 1e9:
                    p = self.follow.position(t, int(self.a.hold * 1e9))
                    if p is not None:
                        M = M.copy()
                        M[:3, 3] = p
                        fresh = True
            M_last = M if M is not None else M_last
            show = M is not None and fresh and (self.mirror is None or self.a.test_pattern or last_frame >= 0)
            alpha = step_alpha(alpha, show, dt)
            visible = alpha > 0.0 and M is not None
            O = None
            if visible:
                if self.sbs is not None:
                    head_w = self._photon_head_pose(t)
                    if head_w is not None:
                        M_s = M.copy()
                        dx = self.offset_x + self.a.nudge / 1000.0
                        M_s[:3, 3] = M_s[:3, 3] + M_s[:3, :3] @ np.array([dx, 0.0, 0.0])
                        O = self.sbs.submit(M_s, head_w, self.eye_l, self.eye_r, landscape=landscape)
                else:
                    O = overlay_matrix(M, landscape, offset_m=(self.offset_x + self.a.nudge / 1000, 0.0))
                    w_m = self.width_m if self.width_m is not None else overlay_width(landscape)
                    self.ov.setOverlayWidthInMeters(self.handle, w_m)
                    self.ov.setOverlayTransformAbsolute(self.handle, openvr.TrackingUniverseStanding, mat34(O))
            if abs(alpha - last_alpha) > 1e-3:
                self.ov.setOverlayAlpha(self.handle, float(alpha))
                last_alpha = alpha
            if visible != shown:
                (self.ov.showOverlay if visible else self.ov.hideOverlay)(self.handle)
                shown = visible
            if self.renderf:
                # what the wearer sees: a fading overlay is still drawn (tools/live_score.py)
                src = getattr(self.filter, 'source', None) if self.imu is not None else None
                self.renderf.write(render_log_line(t, visible, M, O, src) + '\n')
            if time.monotonic() - last_status > 5.0:
                last_status = time.monotonic()
                with self.lock:
                    st = self.stats
                    ms = np.array(st['step_ms']) if st['step_ms'] else np.zeros(1)
                    cut = self.cutout.latest() if self.cutout is not None else None
                    print('sets %d  posed %d  kinds %s  step ms median %.1f p90 %.1f  mirror frames %s  shown %s%s'
                          % (st['sets'], st['posed'], st['kinds'], np.median(ms), np.percentile(ms, 90),
                             None if self.mirror is None else self.mirror.n, shown,
                             '' if cut is None else '  cut-outs %d (last %.1f ms, hole %.1f%%)'
                             % (self.cutout.version, cut.ms, 100 * (1 - cut.alpha.mean()))),
                          file=sys.stderr, flush=True)
                    st.update(sets=0, posed=0, step_ms=[], kinds={})
                    if self.imu is not None:
                        from .imu import status_line
                        fs = self.filter.stats
                        print('%s; drawing %s; fused %d of %d poses, rejected %d, restarts %d'
                              % (status_line(self.imu.stats()), self.filter.source, fs['fused'], fs['updates'],
                                 fs['rejected'], fs['restarts']), file=sys.stderr, flush=True)
            ev = openvr.VREvent_t()
            while self.sys.pollNextEvent(ev):
                if ev.eventType == openvr.VREvent_Quit:
                    return
            rem = (1.0 / 90.0) - (now_ns() - t) / 1e9
            if rem > 0.0005:
                time.sleep(rem)

    def _cut(self, t_ns: int):
        """The newest finger cut-out if it is recent enough to draw (--finger-stale)."""
        cut = self.cutout.latest() if self.cutout is not None else None
        if cut is None or t_ns - cut.t_ns > self.a.finger_stale * 1e9 or cut.alpha.min() > 0.99:
            return None
        return cut

    def _show(self, pic: np.ndarray, landscape: bool, M) -> bool:
        """The picture (RGBA) to the flat overlay: the bezel around it, and with --finger-cutout
        transparent where the newest cut-out has a finger. True when a cut-out was applied."""
        h, w = pic.shape[:2]
        frame, at = pic, (0, 0)
        if self.bezel is not None:
            frame, self.width_m = self.bezel.apply(pic)
            at = self.bezel.inner_origin(h, w)
        else:
            self.width_m = None
        cut = self._cut(now_ns()) if M is not None else None
        if cut is not None:
            a = picture_alpha(cut.alpha_for(M), cut.rect_m, (h, w), landscape, up_plus_y(M),
                              offset_x_m=self.offset_x + self.a.nudge / 1000)
            frame = apply_alpha(frame, a, at)
        self.tex.show(frame)
        return cut is not None

    def close(self):
        self.stop = True
        if self.imu is not None:
            self.imu.close()
        if self.imu_log is not None:
            self.imu_log.close()
        if self.cutout is not None:
            self.cutout.close()
        try:
            self.ov.hideOverlay(self.handle)
            self.ov.destroyOverlay(self.handle)
            if self.sbs is not None:
                self.sbs.close()
        finally:
            self.openvr.shutdown()


def _filter_kv(kv: str) -> tuple[str, float]:
    k, _, v = kv.partition('=')
    return k.strip(), float(v)


def _hybrid_kv(kv: str) -> tuple[str, object]:
    """'blob_corners=true' -> ('blob_corners', True): a JSON value, as tools/bench.py --hybrid."""
    k, _, v = kv.partition('=')
    return k.strip(), json.loads(v)


def _arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument('--filter', action='append', metavar='K=V',
                    help='pose filter argument, e.g. --filter d_cutoff=0.7 (tools/filter_sim.py)')
    ap.add_argument('--filter-class', choices=sorted(FILTERS), default='kalman',
                    help='pose filter: One Euro (PoseFilter) or Kalman (KalmanPoseFilter), fip/filter.py')
    ap.add_argument('--lead', type=float, default=0.03, help='draw this far ahead of the last capture (s)')
    ap.add_argument('--hold', type=float, default=0.4, help='hide after this long without the phone (s)')
    ap.add_argument('--port', type=int, default=38790, help="frame/airplay.sh's loopback port")
    ap.add_argument('--no-mirror', action='store_true', help='no AirPlay: draw a test card')
    ap.add_argument('--no-bezel', action='store_true', help='draw raw sharp rectangle without iPhone bezel/rounded corners')
    ap.add_argument('--model3d', help='render a 3D stereo GLB phone model (e.g. assets/iphone_17_pro_max.glb) via EGL/GLES SBS overlay')
    ap.add_argument('--test-pattern', action='store_true',
                    help='draw the test card instead of the mirror (frames are still read)')
    ap.add_argument('--island-from-top', type=float, default=ISLAND_FROM_TOP_MM,
                    help="the island's centre below the display's top edge, mm (unverified default)")
    ap.add_argument('--nudge', type=float, default=0.0, help='extra shift towards the top, mm')
    ap.add_argument('--no-hands', action='store_true', help="don't read ft-hands' hands")
    ap.add_argument('--hand-hold', type=float, default=1.5,
                    help='after losing the phone, keep it with the hand that held it this long (s)')
    ap.add_argument('--log')
    ap.add_argument('--pose-log', help='one JSON line per tracker result (for tools/live_score.py)')
    ap.add_argument('--render-log', help='one JSON line per render tick (for tools/live_score.py)')
    ap.add_argument('--dump-lost', help='save camera images here about once a second while the phone is lost')
    ap.add_argument('--head-log', help='every head pose (250 Hz) as poses.jsonl, to refit --time-shift offline')
    ap.add_argument('--net', help='also the screen network (ONNX model), docs/network.md')
    ap.add_argument('--corners', help='optional CornerNet ONNX model for direct 4-corner refinement')
    ap.add_argument('--hybrid', action='append', metavar='K=V',
                    help='with --corners: HybridScreenNet option, e.g. --hybrid blob_corners=true '
                         '--hybrid corners_when_unlit=true (dark mode, docs/network.md)')
    ap.add_argument('--no-lit', action='store_true', help='with --net: the network alone, without the lit-quad detector')
    ap.add_argument('--finger-cutout', metavar='MODEL',
                    help='make the overlay transparent where fingers cover the screen, from this network '
                         '(e.g. models/fingers-g2-w8.onnx; docs/fingers.md). Off by default')
    ap.add_argument('--finger', action='append', metavar='K=V',
                    help='with --finger-cutout: fip.fingers.MaskParams field, e.g. --finger thresh=0.4')
    ap.add_argument('--finger-kind', choices=('window', 'grid'), default='grid',
                    help="with --finger-cutout: MODEL is the finger net on the screen grid (models/fingers-g2-w8.onnx) "
                         "or a modal segmentation network on the camera's window (screen-f2)")
    ap.add_argument('--finger-fuse', choices=('mean', 'min', 'max'), default='min',
                    help="with --finger-cutout: how the two cameras' masks combine (min: a finger either sees)")
    ap.add_argument('--finger-every', type=int, default=1, help='with --finger-cutout: every n-th posed set')
    ap.add_argument('--finger-stale', type=float, default=0.3,
                    help='with --finger-cutout: a cut-out older than this (s) is not drawn')
    ap.add_argument('--imu', type=int, nargs='?', const=38800, metavar='PORT',
                    help="fuse the phone's IMU from the FrameMotion app, received on this UDP port "
                         '(default 38800; docs/imu.md). Off by default')
    ap.add_argument('--imu-shift', type=float, default=0.0,
                    help="with --imu: added to the IMU samples' synced times (ms), the residual offset "
                         'to the camera stamps (tools/imu_calib.py)')
    ap.add_argument('--imu-filter', action='append', metavar='K=V',
                    help='with --imu: fip.fusion.ImuPoseFilter argument, e.g. --imu-filter blend=0.05')
    ap.add_argument('--imu-log', help='with --imu: every IMU datagram in and out (fip.sources.imu reads it)')
    ap.add_argument('--time-shift', type=float, default=0.0,
                    help="added to the cameras' capture times before the head pose is looked up (ms)")
    return ap


def main():
    a = _arg_parser().parse_args()
    app = Live(a)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == '__main__':
    main()

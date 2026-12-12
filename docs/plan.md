# Plan

## Goal

Hold an iPhone 17 Pro Max in VR on the Steam Frame and see its live screen where the
real phone is, posed in 6DoF, while touching the real glass.

## What iOS rules out (why Android projects don't port)

- No drawing over other apps and no virtual displays: the real screen cannot show
  fiducial markers while apps run (MrDarkMoon/phone-screen does this on Android).
- No continuous IMU from a backgrounded app: once the user switches apps, the phone
  stops sending sensor data. Tracking must therefore run on the headset.
- Input: nothing to forward. The finger is on the real screen.

## What the Frame already has (measured on our headset, 2026-12-12)

- UxPlay 1.71 (AirPlay mirroring server): the existing "simple mirroring".
- Frametop: `ft-camd` (borrows XRService camera buffers, publishes a ring of frames),
  `ft-hands` (hand tracking), `frametop-handview`. Docs on the Frame:
  `~/.local/share/frametop/releases/current/hands/README.md`.
- Arcturus colour module. Known issue (Frametop README, 2026-09-30): while the headset
  is worn, the colour module writes only a half-size image into the top-left quarter of
  its buffers and ft-camd drops those frames; buffer mappings also go stale while Room
  View shows. The colour calibration mapping (`HANDS_COLOR_LEFT`, `HANDS_COLOR_CROP`)
  is not settled. So phase 1 starts on the mono cameras; colour is a later upgrade.
- `~/Projects/framevision` (our repo): reads the Arcturus buffers via pidfd_getfd + vb2
  tracepoints; pixel-layout notes in its NOTES.md.

## Phases

0. Panel attached to the hand (ft-hands palm pose + fixed offset), video from UxPlay as
   an OpenVR overlay. Quick MVP, not accurate.
1. **6DoF screen tracking (current).** Find the lit screen quad near the hand in the
   ft-camd frames, solve PnP against the known screen size, disambiguate and reject
   other bright rectangles by matching against recent AirPlay frames (we know what the
   screen shows). Filter the pose (Kalman / One-Euro); fall back to the hand pose when
   the cameras lose the phone. Pose path is independent of the 100-250 ms AirPlay
   video latency.
2. Fingers over the panel: translucent hands from ft-hands, or a fingertip dot.
- Later: retroreflective IR dots on the case corners if quad detection is unreliable;
  a ReplayKit iOS sender only if AirPlay latency is a problem.

## Phone geometry (iPhone 17 Pro Max) — verify by measurement

- Display 6.9", 2868 x 1320 px at 460 ppi, so the active area is about 158.4 x 72.9 mm
  (computed, not measured). Corners are rounded; there is a Dynamic Island cutout.
- Body about 163.4 x 78.0 x 8.75 mm (published spec, to be checked).

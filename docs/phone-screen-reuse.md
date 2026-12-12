# What we can take from MrDarkMoon/phone-screen

Reviewed at commit `c8cbfa46d236587330313ed5d9422363ddce2afd` (2026-11-19).
**License: MIT** (Copyright (c) 2026 MrDarkMoon). Code we copy or adapt keeps that
notice in THIRD_PARTY.md and in the file it lands in.

phone-screen tracks an Android phone that *shows ArUco markers* on its real screen and
streams its IMU at about 200 Hz. We have neither (docs/plan.md), so its main pose source
does not apply. What it does around that does.

| Piece | What it does there | Use here |
|---|---|---|
| `solve.fit` | Gauss-Newton over the angle between each observed ray and where the model point would be. All cameras in one fit, each ray from its own camera centre. Optional rotation prior and a fitted scale. | **Adapt.** Our model points are the screen quad's corners (or edge points) instead of marker corners. A two-camera fit with `fit_scale` also measures the screen's real size, which is how we verify the display dimensions. |
| `solve.Outline` | Fits the screen rectangle to the lit outline's edge points by signed edge distance, **given the rotation from the IMU**; only the position is solved. Learns a per-camera "glow" margin. | **Adapt, with a change.** Without an IMU the rotation comes from our own quad PnP or the filter's prediction; the outline fit then refines the position. The glow margin matters for us too: a bright screen blooms in the IR cameras (to be measured). |
| `markers.screen_outline`, `bright_box` | Biggest bright patch, Otsu in its box, morphological close, convexity check, rejects patches cut off by the search box. | **Starting point** for our candidate finder (tools/screen_survey.py is the measuring version). The "biggest bright patch" rule must go: room lights and monitors are brighter or bigger. |
| `headhist.py` | Samples the HMD pose at 200 Hz and interpolates to each picture's time, instead of asking SteamVR to predict backwards. | **Done the same way** in `frame/poselog` (C++, 250 Hz) and `fip.source.PoseHistory`. |
| `learn.py` camera delay | While the phone's IMU says it is still, a camera's delay is the shift that keeps its sightings still in the world while the head moves. | **Idea only.** No IMU: we need another stillness signal (phone lying on a table, user told to hold still, or the track itself in a low-motion window). |
| `replay.py` | Offline replay of a recorded track through the filter; metrics: replay match, surprise, *drawn error* (drawn pose vs. where two or more cameras later saw the phone), jitter. | **Adopt the metrics.** Our replay goes one level lower (raw frame sets, so detection is replayed too), and reports the same four numbers. |
| `fusion.py` | Kalman filter driven by IMU accelerations. | **No.** Without IMU we need a constant-velocity / One-Euro filter on the pose alone. |
| `frametop-camd-exact-buffers.patch` | Asks `VIDIOC_QUERYBUF` which DMA-BUF holds each V4L2 index at every frame. Before it, side-camera frames were 0-250 ms older than their timestamps after a streaming restart; static-phone wander went from 20-40 mm to 4-5 mm. | **Not applied** (we install nothing into Frametop). Frametop 0.4.0's ft-camd binds each camera's buffers by `VIDIOC_QUERYBUF` at setup ("bound by VIDIOC_QUERYBUF", measured in its log 2026-12-12). **Unverified** whether that also covers the per-frame shuffle the patch fixes. To measure: a phone lying still on a table while the head moves; frame age shows up as world-frame wander correlated with head motion. |
| markers, face tracking, scrcpy, sensors, Android app | Android-only or marker-only. | No. |

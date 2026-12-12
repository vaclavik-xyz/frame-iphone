# Measurements

Each entry: what was measured, when, how. Anything not measured is marked **unverified**.

## The Frame (2026-12-12, SteamOS kernel 7.2.0, Frametop 0.4.0)

- **Tracking cameras in ft-camd's ring:** `og01a1b 4-0036` video9 and `og01a1b 4-0060`
  video13 at 1056x1024; `og0ve10` video6 and video7 at 640x480. All four "bound by
  VIDIOC_QUERYBUF" (ft-camd's start log).
- **Which is which** (XRService's log, `Found camera` and `TrackingCameraInit` lines):
  video9 = `slam_right` (4-0036), video13 = `slam_left` (4-0060), video6 = `upper_left`,
  video7 = `upper_right`. This matches Frametop's README. `fip.sources.ftcamd` reads the
  log each start and uses this table only as a fallback.
- **Headset not worn:** ft-camd published 0 fps from all four cameras for 10 s and the
  panel backlight read 0. Recording needs the headset on someone's head.
- **CLOCK_MONOTONIC_RAW − CLOCK_MONOTONIC** went from 275.593 ms to 276.588 ms over one
  ~20 s dry-run take. One sample only; it is why recordings store both ends.
- **fip-poselog:** 497 samples in 2.0 s (median interval 4.0 ms, longest 25.7 ms) with the
  headset idle. Every pose was invalid (tracking result 101) because nobody wore it.
  **Unverified** worn.

## Session 1 (2026-12-12 17:15, `frame/takes/screen-survey.txt`, 15 sets/s, with dark frames)

- **Takes 1-5 complete:** 208-301 sets each, none dropped; 3932 of 3932 head poses
  valid in take 1. Each set had 8 cameras (4 bright, 4 dark).
- **Takes 2-6 show a black full-screen image, not the home screen** the take names say
  (the user's report; each take has a `labels.json` saying so). They are the dark-screen
  case.
- **Take 6 stopped after 5 s:** vrcompositor was killed with SIGXCPU (a realtime thread
  over its CPU-time limit; systemd-coredump, 17:17:46) and SteamVR quit everything
  ("Compositor exited unexpectedly"). Before it XRService logged "Group write was late"
  and "Buffer is older than 250 ms". That message came 20 times in the 2.75 min of
  recording against 6 times in the 75 min before. **Likely, not proven:** our recording
  load (about 83 MB/s of writes, ft-camd copying dark frames too) helped cause it. The
  earlier vrcompositor crashes in coredumpctl (2026-11-01 to 12-03) were SIGSEGV, not
  SIGXCPU. Recording now defaults to no dark frames and the second session uses 10 sets/s
  (about 28 MB/s).
- **Dark frames show nothing useful:** in three sampled sets the side cameras' dark
  frames peaked at 11-21 of 255 (mean 3.6). Neither the phone nor the laptop screens
  stand out. The two upper cameras' dark frames had identical statistics in all three
  sets (max 221-227, mean 0.33-0.48), which suggests one buffer published for both.
  Not investigated, since they are not used.
- **The phone with a black screen is still visible** in the side cameras as a rounded
  rectangle: dark glass against hand and sleeve, with a bright specular area on part of
  the glass (most likely the headset's own IR illuminators reflected, **unverified**). So
  brightness thresholding finds only part of it; the outline is an edge. About 100 px
  long at arm's length in slam_left (take 3, set 150). Laptop screens in the same frames
  are bright with readable content, so these cameras see display light.

## iPhone 17 Pro Max screen with light content

**Unverified.** Session 2 (`frame/takes/screen-survey-light.txt`) is pending. The screen
size will be measured from two-camera fits (docs/phone-screen-reuse.md) and checked
against 2868x1320 px at 460 ppi.

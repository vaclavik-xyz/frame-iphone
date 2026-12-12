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

## iPhone 17 Pro Max screen

**Unverified.** Step 1 recordings (docs/recording.md, `frame/takes/screen-survey.txt`)
are pending. The screen size will be measured from two-camera fits (the scale fit in
docs/phone-screen-reuse.md) and checked against 2868x1320 px at 460 ppi.

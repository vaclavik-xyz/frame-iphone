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

## Session 2 (2026-12-12 17:26, `frame/takes/screen-survey-light.txt`, 10 sets/s, no dark frames)

- **All 7 takes complete**, 151-251 sets, none dropped; SteamVR stayed up. XRService's
  "Group write was late" came twice in the 3.3 min (20 times in 2.75 min in session 1).
- **The upper cameras are one camera twice.** In ft-camd's ring (and so in the recordings)
  `upper_left` and `upper_right` were pixel-identical in 21 of 21 sampled sets of session 1
  and of session 2, with capture times 0.02-0.07 ms apart. ft-camd names the sensor of both
  nodes `og0ve10 5-0060`, while XRService's log puts `upper_right` on `5-003e`. So only the
  two side cameras (and one upper view of unknown identity) are usable from Frametop 0.4.0
  on this headset. Not reported upstream yet.
  **Most likely software, not hardware:** XRService loaded the upper cameras' FPGA
  interleaving ("Upper cameras FPGA interleaving support: 1", "Set upper camera driver
  in-sync") and opened both nodes (video6 = `msm_vfe2_video0`, video7 = `msm_vfe2_video1`),
  and the two copies have separate dequeue times. Frametop's README says the two upper
  cameras "share one run of buffers" that only allocation order can split; ft-camd bound
  both nodes to the same 16 buffers. Not in Frametop's known issues. A direct check needs
  our own buffer reader (source 3, framevision).
- **The lit screen with light content** (`tools/phone_stats.py`, every 2nd set; a pair of
  bright patches in slam_left and slam_right whose centre rays meet within 2 cm, 0.12-1 m
  away, with phone-like sides of 100-220 x 40-110 mm):

  | take | sets with a pair | distance (m, median) | ray miss (mm, median) | size (mm, median) | saturated | 4-corner hull |
  |---|---|---|---|---|---|---|
  | light-auto-near | 98% | 0.44 | 0.5 | 161 x 78 | 84% | 75% |
  | light-auto-far | 94% | 0.44 | 0.4 | 161 x 78 | 82% | 84% |
  | light-max-near | 81% | 0.40 | 0.4 | 158 x 77 | 90% | 80% |
  | light-max-far | 100% | 0.51 | 0.3 | 162 x 78 | 83% | 64% |
  | use-thumb | 90% | 0.42 | 3.3 | 162 x 77 | 80% | 64% |
  | landscape | 86% | 0.41 | 11.9 | 164 x 87 | 77% | 60% |

  The screen is near white (mean 241-250 of 255 inside, 115-138 in a ring around it) in
  every brightness setting tried: auto brightness already saturates these cameras. The
  takes called "near" and "far" came out at similar distances (0.40-0.51 m median); the
  user held the phone where it was comfortable.
- **Size:** in light-max-far the bright outline measured 162 x 78 mm (p10-p90 160-165 x
  77.6-80.9 mm). That is larger than the computed active area (158.4 x 72.9 mm) and close
  to the published body (163.4 x 78.0 mm). **Unverified why:** bloom of a saturated
  screen widening the outline is the likely cause (phone-screen learns such a "glow"
  margin per camera). The minimum-area rectangle also ignores the rounded corners.
- **Size alone does not tell the phone apart.** The same rule found a pair in 91% of the
  "nophone" take's sets and 97% of the "away" take's (screen off, then turned away).
  Looking at 16 of them: parts of a laptop screen, a bright sleeve, and the phone
  itself. **Correction (later the same day):** these crops were first read as the phone's
  bright back with its camera cut-out. Rectified crops of the tracked rectangle
  (`tools/crops.py`) show the lit home screen instead: the same icons and widgets as in
  the light takes, the Dynamic Island, a finger on the glass. The "away" take's screen
  was on for much of the take, and the "cut-out" was a dark widget. How the back looks
  (orange phone, green TechWoven case, the user, 2026-12-12) is **not measured**: no
  crop of it has been seen yet. The "nophone" take
  also turned out to contain the phone (dark screen) in some sets; its `labels.json`
  says so.
- **Dark-screen takes** (session 1, black image): the rule found a pair in 80% of
  auto-near sets but in only 5% of auto-far; saturated share median 12% and 0%. A black
  screen is not reliably a bright quad.

## Session 3 (2026-12-12 17:44, phone lying still on the desk, 30 sets/s, no dark frames)

- **still-headstill** (15 s, head still): 451 sets, none dropped.
- **still-headmove** (30 s planned): SteamVR's compositor was killed with **SIGXCPU again**
  at 17:45:54, about 20 s (599 sets) into the take. The take holds those 20 s.
- **What the two crashes share:** both came while recording at about 83 MB/s straight to
  disk (session 1: 15 sets/s with dark frames; session 3: 30 sets/s without). Session 2 at
  about 28 MB/s ran 7 takes without one. vrcompositor's RenderThread runs SCHED_RR 80 with
  `RLIMIT_RTTIME` 100 ms soft / 200 ms hard (prlimit, 17:47): the kernel sends SIGXCPU
  when such a thread runs 100 ms without blocking. `vm.dirty_background_ratio` is 10
  (of 15.6 GB RAM, about 1.5 GB), which 83 MB/s fills in about 18-20 s, when this crash
  came. **Hypothesis, not proven:** the kernel's bulk writeback starting then stalls the
  compositor's frame path. `frame/record.sh` now stages takes in /dev/shm (no writeback
  while recording) and moves them to disk afterwards with direct I/O at idle priority.
  Whether that prevents the crash is **unverified** until a full-rate take is tried.
- **The phone lying flat is not a saturated quad:** at about 0.7 m and seen at a grazing
  angle, its screen shows its content (icons) at mid grey, about 70 px long. The survey's
  bright-patch finder (one global threshold) breaks it into pieces, so no stereo
  measurement of the still phone yet; it waits for the real detector. It also means
  screen content survives when the screen is not saturated.

## Live path (2026-12-12 evening, headset not worn)

- **AirPlay receiver can't announce itself.** `localhost/uxplay-frame:latest` (UxPlay
  1.71), started like `~/Applications/airplay-frame.sh` (and with our video sink), exits
  at start with "No DNS-SD Server found (DNSServiceRegister call returned
  kDNSServiceErr_Unknown)". D-Bus to avahi works from the container (`dbus-send ...
  GetVersionString` answered "avahi 0.9-rc5"); `/etc/avahi/avahi-daemon.conf` has
  `disable-publishing=yes` and `disable-user-service-publishing=yes`. The file is dated
  2026-10-09, `/etc/avahi/` 2026-12-01, and the system is SteamOS 0.5.11 build
  20261201.6121205. **Likely, unverified:** the update reset an earlier change.
- **Frame transport:** UxPlay builds its pipeline as `... ! videoconvert name=... !
  <our -vs string> sync=true`, so a sink string works. `shmsink` needs `--ipc=host` and
  still fails for a reader that connects late ("Received a buffer without first
  receiving caps": GDP sends caps once). `gdppay ! tcpserversink` on loopback repeats
  the stream header to every new client: two readers connected one after another both
  got 480x1040 RGBA caps and frames; the Python reader (`fip.airplay`) got 30.0 fps from
  a 30 fps test source.
- **The overlay program** (`frame/live.sh --no-mirror`): starts, creates the overlay,
  imports the test card through shared DMA-BUFs without an error, reads ft-camd's ring
  (28 sets in the first 5 s with the cameras idling, none with a phone) and stops
  cleanly on SIGINT, leaving no ft-camd running. Tracker steps there took 63 ms median
  (78 ms p90, from its status line);
  after the half-size search, offline steps take 24-31 ms median on the Frame
  (light-auto-near and nophone cuts; p90 39-61 ms).
- After the half-size search and the vectorised edges, the same smoke test (cameras
  idling, no phone) ran tracker steps at 14.8 ms median, 29.7 ms p90 (was 63 / 78).
- **Not tried yet:** the overlay with the phone in hand, its placement, its lag
  (docs/live-test.md).

## Live test 1 (2026-12-13 afternoon, headset worn, test card)

Run as in docs/live-test.md step 1; logs in `~/frame-iphone-live/` on the Frame (`t1`-`t6`,
`--log` and, from `t3`, `--head-log`). Lamp-lit desk, evening.

- **Placement:** the card sat on the screen with the yellow band at the Dynamic Island
  (the wearer's report). Re-projected into both side cameras, the fitted outline lay on the
  lit screen's edges (phone on the desk, 0.53 m).
- **What the detector needs:** a lit screen. A dark home screen or Control Centre (dark,
  a few light tiles) gave no candidate of the phone in one camera and a small one in the
  other; a white note at full brightness was found at once.
- **A phone lying on the desk is not acquired:** at about 0.5 m, seen at a grazing angle,
  stereo pairs it (scale 0.91, rms 1 mrad) but the island test sees nothing (score 0 in
  150 sets), and acquiring needs the island. Once acquired in the hand it was held on the
  desk (stereo in 100% of sets).
- **The card wanders when the head turns.** With the phone still on the desk its world
  position moved with the head's angular speed (correlation 0.96 against yaw rate), up to
  17 mm at about 90 deg/s; with the head still, 0.3-0.6 mm (p90 per 5 s). Refitted from the
  head log (`tools/time_shift.py`, 250 Hz head poses), moving each frame's head pose by
  -14 ms lowered it only a little (three turning stretches: best -20 to -14 ms; p90 16.4
  -> 14.0, 9.8 -> 9.6, 5.1 -> 4.8 mm). After each head movement the still phone also
  settled 0.5-1 cm elsewhere, depending on where the head pointed. **Unverified:** a
  calibration (extrinsics or lens model) error; to be measured. The wearer: with -14 ms and
  no prediction (`--lead 0`) it still wanders a little.
- **Latency:** capture to logged result 42 ms median, 81 ms p90 (`t2`, steps 30 ms median).
- **In the hand it was lost** (and, from the desk, not found again). Images saved while
  lost (`--dump-lost`, `~/frame-iphone-live/lost-t6`) and a 40 s recording of the same
  (`~/frame-iphone-rec/20261213-161537-inhand-desk`, 20 sets/s) show why: held low over
  the lamp-lit desk, the IR-lit hand around the phone is nearly as bright as the screen
  (about 200-235 against a saturated 255), so at levels up to 220 the screen merges with
  the hand and the desk and the fitted quad is wrong (stereo rms 38-81 mrad, rejected).
  Also every tenth set was lost: the periodic whole-image search replaced the window
  search and at half size missed the phone. docs/detection.md has the fixes.
- **CPU:** with Frametop's desktop stopped, its plasmashell stayed behind at 100% of a core;
  the tracker's whole-image search (while lost) took about 1.5 cores and 100-150 ms a step.
  Frame temperatures read 73-93 degC.

## Live test 2 (2026-12-13 evening, headset worn, test card)

Same setup as live test 1, with the two in-hand fixes deployed (`t7`; images saved while
lost in `~/frame-iphone-live/lost-t7`). The wearer: in the hand it doesn't work again.

- **What the saved images show** (120 sets, about one every 0.5 s while lost): the phone
  lying on the desk with a white note, seen in both cameras and paired by stereo in 43 of
  them (scale 0.92, 0.55 m, rms about 1 mrad) but never with the island (score 0: the screen
  is saturated edge to edge, the island is a couple of pixels there and gone); and in the
  hand, the home screen or Control Centre: the phone's patch at threshold 100 had solidity
  0.78 (needed 0.80), and where a wider closing let it through, the corners fitted 2-4 px
  off and the stereo pair missed the ray fit (rms 7 mrad against 4). Not fixed yet: no take
  of the phone in the hand with ordinary content exists (below).
- **Two takes, 20 sets/s, 40 s each:** `20261213-181118-inhand-content` was meant to be the
  phone in the hand with the home screen, but the wearer could not read the instructions
  (the chat is not visible in the headset with Frametop's desktop stopped): it is the
  phone lying on the desk with a white note while the wearer types, a lit wall TV and the
  monitors in view. `20261213-181222-desk-pickup`: a white note at full brightness, lying
  on the desk, picked up, put down, picked up.
- **The cameras deliver nothing while the headset is not worn** (ft-camd: 0.0 fps from
  18:03, back to 30 fps when worn).

## Live test 3 (2026-12-13 night, headset worn, test card, the screen network alone)

`fip.live --net models/screen.onnx --no-lit` (network v4, docs/network.md), on the couch
(not the desk the network's data came from); logs `t9-net.*`, lost images `lost-t9`. The
wearer: "much better".

- Over the 29 five-second windows with frames (the headset worn): 3178 sets, 49% posed
  (46% stereo, 3% one camera); in the windows where the phone was held in view, mostly
  85-100%. Step 38 ms (median of the windows' medians), 42 ms median on posed sets.
  Capture to logged result: 76 ms median, 103 ms p90 (live test 1: 42 ms; this run's
  `--time-shift -14` alone adds 14 ms to it; the rest is not broken down).
- For comparison only, live test 2 (lit-quad detector, the phone mostly on the desk,
  `t7`): 8% posed. Not the same activity, so not an A/B.
- Of the 126 sets saved while lost, 95 had no network candidate in either camera. Several
  show a saturated white screen held about 0.4 m away (the lit-quad detector finds it in
  both cameras there, stereo scale 0.91 in one of the four checked): the network, trained
  at the desk only, misses that look in a new room. 8 had candidates in both cameras but
  no stereo pose.

## Pose filter replay (2026-12-15, pose logs of live tests t13 and t14)

`tools/filter_sim.py` on the `fip.live --pose-log` files of t13 (4048 results: 974 stereo,
776 mono, 3530 scored render ticks) and t14 (11237 results: 6243 stereo, 681 mono, 17856
ticks); lead 30 ms, error at display time (+20 ms) against the raw poses smoothed with
sigma 50 ms, shake = corner second difference per 90 Hz tick (docstring of the tool).
Not yet tried in the headset: whether the lower number looks steadier is unverified.

- **Measurement noise** (robust MAD of each stereo pose against a local quadratic fit of its
  neighbours within 120 ms, screen frame): in-plane 0.5-0.6 / 0.3 mm (t13 / t14), along the
  normal 1.7 / 0.8 mm, tilt 1.3-1.9 / 0.5-0.6 deg, spin 0.4 / 0.2 deg. Mono poses about 2x
  by the plain std, from only 21 / 75 mono poses with enough neighbours.
- **`KalmanPoseFilter`** (`fip/filter.py`, `--filter-class kalman`): constant-velocity
  Kalman on position and rotation with that noise (anisotropic, x2 for mono), prediction
  gated by how far the velocity estimate stands out of its uncertainty, and each update's
  jump blended out over the next 33 ms (`blend`, one tracker frame) instead of landing on
  one render tick. Its parameters were picked on a grid over **t14 only** (accel, ang_accel,
  gate_v, blend, max_ahead: least shake p90 with err p90 at most the One Euro default's);
  t13 was held out. The sigmas were not tuned.
- The blend works for the One Euro filter too (`blend=0.033`); listed for a fair comparison.

err and shake in mm, median / p90:

| variant | t13 err | t13 shake | t14 err | t14 shake |
|---|---|---|---|---|
| One Euro, default | 5.23 / 12.75 | 0.36 / 8.84 | 2.35 / 9.99 | 0.29 / 4.07 |
| One Euro, `d_cutoff=0.7 max_ahead=0.05 rot_beta=1` | 3.82 / 14.17 | 0.00 / 3.33 | 2.04 / 13.25 | 0.13 / 1.81 |
| One Euro, default + `blend=0.033` | 5.25 / 12.77 | 0.18 / 3.60 | 2.35 / 10.54 | 0.05 / 1.43 |
| One Euro, `d_cutoff=0.7 max_ahead=0.05 rot_beta=1 blend=0.033` | 3.89 / 15.23 | 0.02 / 1.00 | 2.09 / 14.12 | 0.02 / 0.43 |
| Kalman, `gate_v=0 blend=0` | 4.57 / 10.57 | 0.00 / 6.23 | 2.11 / 8.48 | 0.48 / 3.64 |
| Kalman, `blend=0` | 3.92 / 10.35 | 0.00 / 4.43 | 1.79 / 8.83 | 0.32 / 2.52 |
| **Kalman, default** | 3.96 / 10.88 | 0.03 / 1.39 | 1.84 / 9.68 | 0.02 / 0.67 |
| Kalman, isotropic (`depth_sigma=0.0006 spin_sigma=1.5`) | 4.12 / 11.01 | 0.04 / 1.73 | 1.88 / 9.58 | 0.02 / 0.74 |
| Kalman, `mono_scale=1` | 3.97 / 10.82 | 0.04 / 1.50 | 1.85 / 9.69 | 0.02 / 0.68 |

Against the setting that was the best One Euro one before this (`d_cutoff=0.7
max_ahead=0.05 rot_beta=1`, shake p90 3.33 / 1.81), the Kalman default shakes less and has
a lower p90 error than the One Euro default (12.75 / 9.99) on both logs; no One Euro row
does both. The least shake overall is that One Euro setting with the blend (1.00 / 0.43),
at the highest p90 error (15.23 / 14.12). The velocity gate and the blend do most of the
Kalman filter's gain; the anisotropic noise and the mono weight lower shake p90 on t13
(many mono poses, a noisier session: 1.39 against 1.73 and 1.50) and hardly change t14. A Kalman filter without either keeps the One Euro
filter's trade-off: with a fixed process noise it smooths less at rest (`accel=0.5`, no
prediction: translation shake p90 4.8 mm against the One Euro filter's 1.6 on t13). A process noise raised with the innovations
(a manoeuvre detector) lowered p90 error before the blend and the gate were in, and not
after; it was dropped. The tracker's flipped poses (residuals of 66 and 135 deg seen) drove the
angular velocity to thousands of deg/s once the process noise was high; a residual over
45 deg (or 0.15 m) now restarts that half of the filter.

# Screen detection and pose: design (phase 1, step 2)

Based on docs/measurements.md (sessions 1 and 2, 2026-12-12). Where a choice rests on
something not measured yet, it says so.

## What the measurements say

1. The lit screen is a near-white quad in the side cameras at every brightness tried
   (mean 241-250 of 255, 77-90% of its pixels saturated), about 120-170 px long at
   0.4-0.5 m. A stereo pair of patches with phone-like size was there in 81-100% of the
   sets of the four "hold and turn" takes.
2. Stereo works: centre rays of the same patch in slam_left and slam_right meet within
   0.3-0.5 mm (median) when the phone is held still-ish. So the two side cameras alone can
   give a metric 6DoF pose. The upper pair is unusable through Frametop 0.4.0 today
   (both ring slots carry the same camera).
3. Brightness and size do not identify the phone: parts of laptop screens, a bright
   sleeve and blurred bright blobs (a lamp, a window) pass a size test. (An earlier
   version of this line said the phone's back is as white as the screen; that was a
   misreading, see docs/measurements.md.)
4. A black screen is not a bright quad (5% at arm's length). Dark content is out of scope
   for the first detector; it falls back to the hand (see below).
5. The bright outline is about 162 x 78 mm, larger than the computed active area
   158.4 x 72.9 mm; probably bloom (**unverified**).

## Pipeline (per frame set)

```
CameraSource ──► candidates per camera ──► stereo pairing ──► corner fit ──► joint pose fit
                     ▲ search window                               │
   (filter's prediction, optional hand)                            ▼
                                            identity & orientation checks ──► filter ──► pose
```

1. **Candidates per camera.** Threshold at a high level (the screen is near saturation;
   start at 200 and adapt to the camera's own level), connected components, keep convex,
   solid, filled ones (session 2 phone: solidity median 0.84-0.96, fill 0.77-0.89; false
   positives seen: 0.6 and 0.48). Search the whole lens circle at low rate, and every set
   in a window around the filter's predicted pose projected into the camera. If ft-hands
   publishes a hand, its projected palm adds a window; without it nothing changes.
2. **Stereo pairing.** Pair candidates whose centre rays meet within a few mm at
   0.12-1.0 m, with consistent apparent size. This rejects most of the room (laptop and
   monitor screens are further and bigger).
3. **Corners.** Fit four lines to the straight parts of each outline (edge points with
   sub-pixel gradient positions, rounded corners left out) and intersect them. That
   gives the tangent rectangle of the rounded screen outline, the same model in every
   view. A quad that is cut off by another object (a thumb) keeps the sides it has.
4. **Joint pose fit.** Adapt phone-screen's `solve.fit` (MIT): one Gauss-Newton fit of
   rotation, position and (while learning) scale over every corner ray of both
   cameras, each from its own camera centre and moment. With two cameras the scale is
   observable, which is how the outline size (and the bloom margin) gets measured
   instead of assumed. One camera only: IPPE PnP with the learned size, its planar flip
   resolved by the filter's prediction.
5. **Identity and orientation.** A rectangle has four symmetric poses and the back
   looks like the front. Three cues, in order of what is expected to work:
   - *Dynamic Island*: a dark pill near one short edge of the lit screen gives the top
     and says "front". **Unverified** that it is visible through the saturation.
   - *Camera plateau*: the back shows a dark cut-out in one corner (seen in the "away"
     take): reject.
   - *AirPlay content*: warp the camera crop to the screen rectangle and compare with
     recent mirror frames. **Risk:** with 80-90% of the screen saturated, little content
     may survive. It needs recordings with mirroring on (below).
   Continuity from the previous pose keeps the orientation between cues.
6. **Filter.** In the world frame (head pose from `fip.source.PoseHistory` at each
   frame's time): constant-velocity prediction for gating and the search window, One-Euro
   smoothing of position and rotation for display. When the cameras lose the phone, hold
   briefly, then follow the hand if ft-hands is available, else fade out.

## Offline evaluation (`tools/replay` to come, like phone-screen's replay.py)

Runs the whole pipeline over a recording, twice where it matters: with and without the
ft-hands input. Reports per take:

- detection rate (sets with a pose) and stereo rate (both cameras);
- false poses on negative material (screen off, phone turned away, no phone);
- corner reprojection rms and the fitted size against the stereo-measured one;
- jitter: frame-to-frame motion while the phone lies still (needs take A below);
- prediction error: the filter's pose for time t against the next stereo fit at t
  (phone-screen's "drawn error").

Ground truth beyond self-consistency: a small set of hand-checked corner labels from the
existing takes, and take A.

## Recordings still needed

- **A, still phone:** phone lying on the desk, screen lit, while the head moves and turns.
  Gives jitter, and shows stale frames (the 0-250 ms problem phone-screen's camd patch
  fixed) as world-frame wander that follows head motion.
- **B, with AirPlay:** mirroring on, with the mirrored frames captured with timestamps on
  the Frame (needs a capture path from UxPlay; not built yet). Settles whether content
  matching works through the saturation.
- **C, light content with real use** beyond the home screen; later.

## Status (2026-12-12, first offline version)

Implemented: `fip/detect.py` (multi-level candidates, quad fit, half-level edge
refinement), `fip/pose.py` (stereo pose with scale, one-camera IPPE), `fip/tracker.py`
(prediction window, stereo choice, orientation by continuity), `tools/replay.py`. The
second and third passes below add stereo through the other camera's edges and the
Dynamic Island. Not yet: AirPlay matching, the One-Euro filter, ft-hands input, the live
overlay.

`tools/replay.py` on cuts of the recordings (every 3rd set; every 6th for the still
takes), run on the Frame:

| take | stereo | one camera | none | outline (mm, median) | world spread (mm, median / p90) |
|---|---|---|---|---|---|
| light-auto-near | 94% | 1% | 4% | 143 x 69 | 20.8 / 43.4 (held in hand) |
| light-auto-far | 55% | 1% | 43% | 143 x 69 | 27.0 / 80.9 (held) |
| light-max-near | 60% | 10% | 30% | 145 x 70 | 5.7 / 104 (held) |
| light-max-far | 78% | 3% | 19% | 141 x 68 | 1.2 / 171 (held) |
| use-thumb | 30% | 1% | 69% | 150 x 72 | 3.5 / 72 (held) |
| landscape | 0% | 0% | 100% | - | - |
| away (screen off, back turned) | 0% | 0% | 100% | - | - |
| nophone (dark screen) | 0% | 0% | 100% | - | - |
| black-screen takes (session 1) | 0% | 0% | 100% | - | - |
| still-headstill (phone on desk) | 66% | 22% | 12% | 149 x 72 | **1.1 / 3.3** |
| still-headmove (20 s) | 2% | 2% | 96% | 151 x 73 | - |

No pose jumped more than 5 cm between poses under 100 ms apart in any take, and no pose
was reported in the takes without a lit screen.

What the numbers say:

- **Jitter of a still phone with a still head: 1.1 mm median, 3.3 mm p90** in the world
  frame. Good enough to draw on.
- **Outline size depends on how the screen looks.** Not saturated: 149-151 x 72-73 mm;
  the short side matches the computed 72.9 mm, the long side is 7-9 mm short of 158.4 mm
  (dark status bar or dock at the ends, **unverified**). Saturated: 141-145 x 68-70 mm,
  smaller still, most likely because the bright case around the screen raises the
  "outside" level of the half-level crossing (**unverified**). Drawing will need the
  physical screen placed by the detected centre and axes, not the detected size.
- **Failures:** a dim, distant screen with dark widgets (still-headmove) breaks into
  pieces and merges with a bright wall behind it, so it is never acquired; a thumb across
  the screen breaks its outline (use-thumb). Both need edge-based quad detection (the
  screen's dark border), not more thresholds. The landscape take shows the screen (the
  user held it facing them, home screen); its dark widgets break it up.
- Held-in-hand world spread is the hand's own motion, not noise; jitter while held needs
  a filter and the per-camera timing check (take A with the head moving).

### Second pass: stereo through the other camera's edges (same day)

When one side camera has a whole candidate and the other sees the screen broken up (dark
widgets, a hand across an end), the tracker now makes a one-camera hypothesis with the
learned size, projects it into the other camera, and accepts it only if that camera shows
a real step from screen to surroundings on all four sides (12 of 16 profiles per side,
at least 40 grey levels; `fip.detect.find_edges`). The two cameras' corners then go into
the normal stereo fit. A first version that accepted the projected corners when no edges
were found confirmed its own hypothesis (fitted size stuck at the starting 0.900) and
produced poses up to 1.3 m off in takes without a lit screen; requiring the edges removed
them.

| take | stereo (first pass → now) | world spread median / p90 (mm) |
|---|---|---|
| light-auto-near | 94% → 94% | 20.8 / 43.4 |
| light-auto-far | 55% → 91% | 72.3 / 191 |
| light-max-near | 60% → 75% | 9.8 / 140 |
| light-max-far | 78% → 79% | 1.2 / 171 |
| use-thumb | 30% → 43% | 10.0 / 228 |
| landscape (screen to the user, home screen) | 0% → 12% | 2.1 / 2.4 |
| away (screen off, back turned) | 0% → 39% | 1.3 / 2.4 |
| nophone, auto-near (session 1, dark screen) | 0% → 0% | - |
| auto-far (session 1, black image) | 0% → 4% | 2.8 / 506 |
| still-headstill | 66% → 66% | 1.1 / 3.3 |
| still-headmove | 2% → 3% | 16.6 / 774 |

- **"away" is the lit screen, not the back** (a first reading said the back; the
  rectified crops show the home screen with the Dynamic Island and a finger on it).
- **The false poses** (session 1 auto-far, one set in still-headmove, up to 1.3 m off)
  are blurred, saturated blobs without a sharp outline or any island: a lamp or window.

### Third pass: the Dynamic Island (same day)

`fip/identity.py` rectifies each side camera's view of the fitted rectangle to an upright
1 px/mm crop and looks for the island: near each short end, the rows' darkest values dip
in the middle with bright rows on both sides. Over the cuts, before using it:

| take | views with the island at one end (+x / -x / neither) |
|---|---|
| light-auto-near | 109 / 0 / 12 |
| light-auto-far | 103 / 0 / 21 |
| light-max-near | 97 / 0 / 11 |
| light-max-far | 103 / 0 / 2 |
| use-thumb | 22 / 40 / 12 (the tracker had turned the phone 180° after losing it) |
| landscape | 22 / 0 / 0 |
| away | 33 / 0 / 7 |
| still-headstill | 57 / 7 / 70 (one camera ambiguous: dark content at the other end) |
| false blobs (auto-far, one still-headmove set) | 1 / 0 / 15, dip at most 57 grey levels against 126-168 on screens |

The tracker now sums the evidence over both cameras (+ at the +x end) and needs at least
80 with a dip of 100 grey levels in one view. **Acquiring a pose requires the island**;
while tracking it does not (a thumb may cover it). When seen, the island's end is the
pose's +x end: the top. Result over the cuts: the false poses are gone (auto-far 4% → 0%),
every other take's detection rate is unchanged, and the island was seen in 98-100% of the
posed sets of the light takes (72% still-headstill, 50% still-headmove). While tracking,
the island never disagreed with the orientation continuity would have kept (0 sets over
all takes; `tools/replay.py` counts them). The 180° turn seen in use-thumb before (the
table above) came at a re-acquisition, where the island now sets the top. The cost: a
screen showing only black is never acquired.


### Speed, and the live version (same evening)

The whole-image search now runs at half size (4x fewer pixels; full size every third set
while nothing is tracked, since a phone ~0.7 m away is too small at half size) and the
edge profiles of a side are computed in one go. Offline on the Frame: 24 ms median per
set while tracking, 31 ms while searching (was 31 and 37). Detection over the cuts stayed
the same or rose (light-max-near 75% → 87% stereo); still-headstill is 47% stereo + 24%
one camera (was 66% + 22%), world spread unchanged (1.2 / 3.8 mm).

`fip/live.py` (README) puts it together: head poses at 250 Hz, the tracker in its own
thread, `fip/filter.py` (One Euro on position and rotation; in tests: still noise down to
under a third, under 12 mm lag at 0.5 m/s), and the overlay at about 90 Hz drawn at the
filtered pose predicted 30 ms past now (`--lead`, at most 80 ms past the last capture).
The overlay is the physical screen's size (158.4 x 72.9 mm, computed) at the detected
centre and axes; the picture's up is the island's end, or for a landscape mirror the
short side that points more up.

Left for later, and why:

- **AirPlay content matching** (design step 5): the island already decides front and top
  in every recorded take; matching needs recordings with the mirror captured (`fip.airplay`
  keeps thumbnails for it) and avahi publishing. Since 2026-12-16 takes can record the
  mirror (`FIP_MIRROR=1`), and `tools/mirror_labels.py` scores each set's content agreement
  with its pose and with the pose turned 180 degrees (docs/recording.md; separated on
  synthetic takes, not yet on a real one).
- **ft-hands as input:** wired in later the same evening (`fip/hands.py`, optional):
  while nothing is tracked the tracker also searches at full size around each palm, and
  when the phone is lost the drawn screen follows the palm of the hand that held it for
  up to `--hand-hold` (1.5 s), position only. Tested on synthetic files and a rendered
  scene; **not tried live** (ft-hands wasn't running).
- **Dim distant screens while the head moves** (still-headmove 1-3%): the phone lying
  ~0.7 m away is small and smears when the head turns. Edge-based quad detection (the
  screen's dark border) is the next thing to try.

- **Camera timing** (the delay between a frame's timestamp and its exposure, and whether
  ft-camd's frames can be older than their stamps): needs a still phone with the head
  moving; `fip.live --log` records what the live tracker sees for it.

### A thumb across the outline (same evening)

A thumb across the screen notches the bright patch, and the patch failed the solidity
test (0.88) although its convex hull is still a clean quad and the side lines are fitted
only from outline points on the sides. Over the cuts, `MIN_SOLIDITY` 0.80 against 0.72:
identical but for use-thumb (82% / 85% stereo); 0.80 is kept.

| take | stereo, solidity 0.88 → 0.80 | jumps > 5 cm | world spread median / p90 (mm) |
|---|---|---|---|
| use-thumb | 44% → 82% | 0 of 73 | 5.8 / 230 (held) |
| away | 25% → 84% | 0 of 42 | 1.9 / 3.6 |
| landscape | 13% → 36% | 0 of 28 | 1.8 / 3.6 |
| still-headstill | 47% → 54% (+32% one camera) | 0 of 64 | 1.6 / 3.7 |
| light takes | unchanged (81-94%) | 0 | |
| no lit screen (nophone, session 1) | 0% → 0% | | |

Rectified crops of use-thumb and landscape (`tools/crops.py`) show the screen with the
thumb over it in every posed set, island at the +x end.

### Where to draw: anchored to the island (same evening)

The detected outline is 141-151 mm long against the display's 158.4 mm, and its centre
is therefore not the display's. `tools/island_position.py` measures the island's centre
below the detected top (+x) edge (`fip.identity.island_from_edge`, exact fisheye
rectification at 4 px/mm):

| take | island centre below the detected top edge (mm, p10 / median / p90) | outline length |
|---|---|---|
| light-auto-near | 6.3 / 6.7 / 7.0 | 143.5 |
| light-auto-far | 5.8 / 6.2 / 6.6 | 146.0 |
| light-max-near | 5.4 / 6.1 / 6.3 | 145.0 |
| light-max-far | 6.9 / 7.1 / 7.3 (5 views) | 141.6 |
| use-thumb | 5.5 / 5.9 / 6.3 | 146.6 |
| landscape | 5.7 / 5.9 / 6.1 | 146.0 |
| away | 5.6 / 5.8 / 6.1 | 145.9 |

From iOS's layout the island's centre is about 4.9 mm below the display's top edge
(**unverified** for this model, `ISLAND_FROM_TOP_MM`). Then the detected top edge sits
about 1-2 mm inside the display's, as the sides do (short side 69-72.8 mm against 72.9),
and the rest of the shortfall, 8-14 mm, is at the bottom (a darker dock, **unverified**).
`fip.live` therefore places the display's top edge 4.9 mm above the island (running
median of the tracker's measurements, every 5th posed set) and hangs the full 158.4 mm
below it, instead of centring on the outline. `--island-from-top` and `--nudge` adjust
it in the live test.

An earlier version of these crops used a homography from the four corners; in the side
cameras that bends the inside by about a millimetre (the island measured 1.1 mm off in
a rendered test), so `rectify` now projects every crop pixel through the fisheye model.

### First live test: the phone in a hand (2026-12-13)

The live test (docs/measurements.md, "Live test 1") lost the phone in the hand. Two fixes,
measured on the in-hand recording `20261213-161537-inhand-desk` (601 sets) and on the
earlier cuts:

- The periodic whole-image search now adds its candidates to the window's instead of
  replacing them (every tenth set was lost before): stereo 73% -> 82%, none 19% -> 10%.
- A fifth threshold level, 245: a saturated screen separates from an IR-lit hand that is
  nearly as bright. In-hand: stereo 82% -> 96%, mono 8% -> 4%, none 10% -> 0%, no jumps.
  Earlier cuts: landscape 36% -> 49%, use-thumb 83% -> 86%, light-auto-far 91% -> 94%,
  the rest unchanged; still no pose in the takes without a lit screen.

### Acquiring without the island (2026-12-13 evening)

A saturated screen lying on the desk at 0.5-0.7 m is paired by stereo with the right size
and a good ray fit, but its island is gone (live test 2, docs/measurements.md), so it was
never acquired. `PhoneTracker._steady` now also acquires a stereo pose without the island
when its size is the screen's (scale 0.85-1.0: the detected outline measures 0.88-0.92 of
the model in every take) and it has stayed within 15 mm in the world for 6 of the sets of
the last second. The top is then guessed (the long axis's end that points up) until the
island is seen. Over every recording (`tools/replay.py`):

| take | posed before | posed after | acquired without the island |
|---|---|---|---|
| inhand-content (phone on the desk, wall TV and monitors in view) | 5% | 99% | 1 |
| desk-pickup | 65% | 97% | 1 |
| nophone, auto-near/far, max-near/far, max-dark (no lit screen) | 0% | 0% | 0 |
| every other take | unchanged | unchanged | 0 |

The overlay sheets show the fitted outline on the phone on the mouse pad in both takes;
the world position's spread around its median in them is 3.4 and 3.7 mm (median). The
risk it brings: something phone-sized, flat, lit and still (a small lit panel) could now
be acquired; none was in these takes.

Still open: the phone in the hand with ordinary (home screen, dark) content (no take of it
yet), the card wandering 1-2 cm with head turns (docs/measurements.md), and dark screens.

### Refining the network's corners side by side (2026-12-15, not enabled)

The drawn overlay tilts and shakes; the tracker's poses jitter 1.4-3 degrees frame to frame,
mostly tilt, and with a 6 cm baseline half a pixel of corner error is about 3 degrees.
`HybridScreenNet` / `ScreenNet` move a network quad onto the screen's edges only when all four
sides show a bright-to-dark step (`find_edges`, 40 grey levels in 10 of 16 profiles). Tried:
refine each side that shows it on its own and keep the network's line for the others
(`fip.detect.refine_sides`, `edges='partial'`). All numbers below are measured on the Frame
(net v4 + `corners-v7-peaks-large`, `lit=false`), positive takes of `bench/takes.json`.

**How often the old rule applies** (`tools/edge_stats.py`, every set, per candidate; mask =
the segmentation network's quads, corner = CornerNet's):

| take | mask: all four sides | corner: all four sides | sides refinable on their own (corner, 0/1/2/3/4) |
|---|---|---|---|
| real-content | 65% | 20% | 51 / 112 / 75 / 11 / 62 |
| flash (>= 1100) | 50% | 23% | 27 / 30 / 12 / 1 / 21 |
| inhand-desk (>= 300) | 91% | 100% | - |
| free-apps 2314 | 35% | 4% | 307 / 70 / 9 / 0 / 18 |
| free-apps 0118 | 73% | 71% | 10 / 19 / 14 / 3 / 111 |

**Which edge** (profiles across every side of 2907 candidates, every 2nd set): of the 2735
sides that fail the step, 144 show a weaker but straight bright-to-dark line and 26 a
dark-to-bright one (the phone's IR-lit body outside a dark bezel); the rest show no straight
edge at all (finger, content up to the edge). So the polarity-agnostic edge adds almost
nothing, and `refine_sides` keeps `find_edges`' edge (and its result where all four sides
pass), which keeps the refined sides consistent with the all-four ones. On candidates where
all four pass, the network's sides are 1.3 px (corner) and 2.2 px (mask) rms from the edge,
and refining 1/2/3 of the four sides (the others from the network) brings the corners to
1.65/1.17/0.59 px (corner, from 2.03) and 1.45/1.02/0.52 px (mask, from 1.80) of the
all-four result. Guard: a side's line is kept only with 10 crossings within 1 px, rms under
0.5 px and both ends within 4 px of the network's side; 4-8% of the sides' ends on all-four
candidates move further than that. Synthetic tests (`tests/test_refine_sides.py`): dark UI
end, finger across a side, glare, and a finger lying along a side (never taken beyond 4 px).

**Raw pose noise** (`fip.pose_noise`, no labels: each pose against a Gaussian-weighted
straight-line fit of its neighbours, sigma 50 ms; `edge_stats.py --compare`, over the sets
every variant posed; median / p90):

| take | residual mm: all four / partial / partial, no mask shift / corner quads only | tilt deg (same order) |
|---|---|---|
| real-content | 2.91/8.57, 2.87/7.27, 2.88/8.11, 2.77/7.94 | 1.54/5.49, 1.58/5.01, 1.59/5.21, 1.62/5.09 |
| flash | 2.97/14.5, 2.46/10.3, 2.63/9.13, 2.53/8.70 | 1.64/11.5, 1.46/6.20, 1.57/6.92, 1.44/4.92 |
| inhand-desk | 1.53/4.81, 1.53/4.87, 1.52/4.82, 1.53/4.81 | 1.04/3.25, 1.06/3.46, 1.06/3.28, 1.04/3.25 |
| free-apps 2314 | 4.36/11.5, 3.86/10.1, 3.71/9.77, 4.13/11.1 | 2.53/9.13, 2.45/7.42, 2.46/7.22, 2.50/8.10 |
| free-apps 0118 | 1.48/4.26, 1.47/4.66, 1.48/4.27, 1.45/4.26 | 1.00/3.35, 0.99/3.62, 0.96/3.50, 0.98/3.37 |

Frame-to-frame normal change hardly moves (pooled median 1.42 -> 1.31-1.34 deg). "Partial"
first moved the mask's unrefined sides 0.9 px inwards (the mask's median offset from the
edge); that made free-apps 0118 worse (p90 4.26 -> 4.66 mm, 31 sets fewer posed), and without
it 0118 is back where it was, so the shift is gone. Against the takes' labels (lit moments
only), the raw poses' corner error is the same or a little lower (real-content median / p90
1.32 / 4.43 mm all four, 1.19 / 4.21 mm partial without the shift; other takes within
0.1 mm).

**Overlay benchmark** (`tools/bench.py --set net=models/screen.onnx --corners
models/corners-v7-peaks-large.onnx --set lit=false --set live.hold=0.8`, Kalman filter):

| variant | score | real-content | flash | inhand-desk | free-apps 2314 | free-apps 0118 (shown) | shake p90 | flips |
|---|---|---|---|---|---|---|---|---|
| all four (today), run 1 / run 2 | **17.71 / 17.71** | 19.3 / 19.2 | 27.2 / 27.2 | 16.4 / 16.5 | 13.8 / 13.8 | 12.6 / 12.4 (95.7%) | 1.36 | 0 |
| partial, mask shift 0.9 px | 18.22 | 20.2 | 26.8 | 16.8 | 12.6 | 13.5 (94.1%) | 1.32 | 4 |
| partial, no mask shift | 18.16 | 20.1 | 27.2 | 16.7 | 13.3 | 12.6 (95.7%) | 1.34 | 2 |
| partial for the corner quads only | 18.06 | 19.8 | 27.6 | 16.4 | 14.0 | 13.1 (95.7%) | 1.31 | 0 |
| `--step-ms 30`: all four / partial with shift | 18.34 / 18.79 | 20.4 / 21.1 | 27.2 / 27.2 | 16.5 / 16.8 | 14.0 / 12.8 | 12.8 / 14.4 | 1.42 / 1.37 | 0 / 4 |

(miss % per take; 0 false shows in every run.) The repeat of today's code gave the same score
to 0.01, so the 0.35-0.5 points are real; with a fixed step time the gap stays (0.45), so it
is not the refinement's time. The refinement call itself took 0.7-1.2 ms median per
candidate with the old rule and 1.0-1.2 ms with partial refinement without the shift (in the
tracker's two-camera thread pool, which inflates both); the bench's median step time moved
by 0-6 ms per take (free-apps 2314 most), which the `--step-ms 30` runs take out.

**Decision**: not enabled (`edges='all4'` stays the default in `ScreenNet`, `HybridScreenNet`,
so `fip.live` and the bench are unchanged). Partial refinement lowers the raw poses' noise
where the old rule fails (flash p90 residual -29-40%, tilt p90 -40-57%; free-apps 2314
-4-15%) and does not hurt them against the labels, yet every variant misses more on the
benchmark and two produced flips. Why is open (**unverified**): the poses it changes are
mostly where there is no truth (dark or covered screens), so the cost shows up through the
Kalman filter's state at the labelled moments, or through the tracker accepting poses it
refused before (free-apps 2314: 438 -> 495-512 posed sets). Worth checking before trying it
again: which ticks become misses (`fip.bench` per-tick output), and the flips' sets.
`tools/edge_stats.py --edges partial` and `--mask-edges` reproduce the measurements; the
`--step-ms 30` runs of the two variants without the mask shift were lost when the Frame went
offline.

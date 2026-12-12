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
3. Brightness and size do not identify the phone: the **back of the phone is as white**
   (its green woven-fabric case reflects the IR),
   and parts of laptop screens and a bright sleeve pass a size test.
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
(prediction window, stereo choice, orientation by continuity), `tools/replay.py`. Not yet:
front/back identity, Dynamic Island orientation, AirPlay matching, the One-Euro filter,
ft-hands input, the live overlay.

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
  screen's dark border), not more thresholds. The landscape take is unclear: what both
  cameras see looks like the back of the phone with its camera plateau; to be checked.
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

- **"away" is the phone's back.** The overlays show the bright case with the camera
  plateau; the pose is the phone's, with the normal on the wrong side. This is the
  front/back identity check of step 5, now needed: without it a turned-away phone gets a
  screen drawn on its back.
- **Not explained yet:** session 1's auto-far (black image) gives 4% stereo with a large
  spread, and still-headmove stays at 3% with outliers to 1.3 m. Both need a look at the
  overlays before the next change.

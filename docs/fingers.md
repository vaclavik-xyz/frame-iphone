# Fingers over the overlay

The overlay (`fip.live`) draws the AirPlay mirror over the real phone, and so over the
thumb that touches the glass. `--finger-cutout MODEL` (off by default) makes the overlay
transparent where a finger covers the screen, so that the passthrough shows the real
finger. Code: `fip/fingers.py`; offline: `tools/finger_mask.py`; training:
`tools/finger_data.py`, `tools/finger_train.py`. Everything below was measured on
recordings (2026-12-16); **nothing of it has been seen in the headset yet**.

## How

Per tracked set and side camera, the tracker's screen rectangle is sampled on a 224 x 96
grid in the phone's own frame (about 0.65 mm a cell; every cell projected through the
camera's fisheye model, `plane_maps`). The camera's view warped onto that grid goes
through the finger net (`GridNet`), which says per cell whether something covers the
glass. The two cameras are combined (union: a cell either camera sees covered), smoothed
over time (exponential, newest weight 0.6, reset after 0.25 s without a pose) and cleaned
(`holes_to_alpha`: holes under 40 mm2 dropped; holes only within 5 mm of the outline
dropped; holes along an edge, shallower than 10 mm and longer than 30 mm, dropped as
strips; what is left grown by 2 mm and feathered by 1 mm; a cut-out covering more than 35%
of the screen is not drawn). The result is an alpha mask in screen coordinates; `fip.live`
multiplies it into the alpha of the picture inside the bezel whenever a new mask or a new
mirror frame arrives (flat overlay only, not `--model3d`). A worker thread computes it, so
the tracker never waits for it.

One mask serves both eyes: a finger touches the glass, so its shadow on the screen moves
little between the cameras and the eyes. Measured from the tracked poses and the Frame's
eye positions (`getEyeToHeadTransform`: x = +-31.8 mm), the shadow of a point h above the
screen's centre, seen from an eye, against the mean of the two cameras' shadows (median
over all posed sets; phone 0.27-0.43 m away):

| h | eye vs cameras | left eye vs right eye |
|---|---|---|
| 10 mm | 1.1-1.5 mm | 1.7-2.5 mm |
| 20 mm | 2.3-3.2 mm | 3.5-5.1 mm |
| 30 mm | 3.5-5.1 mm | 5.5-8.0 mm |

The 2 mm grow covers a fingertip; the thumb's body, 2-3 cm above the glass, can show a
sliver of a few mm of picture on one side and of real screen on the other. A hole a bit
too large is cheap: what shows through is the real phone showing the same picture.

## Why not the tracker's segmentation network

The plan was to read the fingers off the screen network the tracker already runs
(`screen-d2`, trained with `--finger-occl`). It does the opposite: `occlude_fingers`
paints fingers over the screen and **keeps the whole screen as the target**, so the
network learnt to complete the screen under a finger. On real footage it marks the thumb
as screen, lit or dark (sheets: Frame `~/fip-finger-out/inhand-d2/`, GB10
`~/fip-finger/out/twohands-d2/`). Hence networks of their own:

1. `screen-f1/f2` (`tools/nn_train.py --modal`): the screen network fine-tuned with the
   synthetic fingers taken out of the target. Real fingers in the recordings are labelled
   as screen, so on takes where fingers may cover the screen the loss leaves something
   out: f1 left out the whole inside and learnt that dark-mode content is not screen
   (53-97% false holes on the held-out dark takes); f2 leaves out only finger-like pixels
   (smooth mid-grey) and works (`--finger-kind window`).
2. `fingers-g1/g2` (`tools/finger_train.py`): a small network on the screen grid itself.
   Its training views are the screen network's labelled views warped to the grid; f2's
   holes give a bank of 3762 real finger crops (seen by both cameras, coming in from an
   edge) and 1739 clean backgrounds; samples paste real fingers onto backgrounds, add
   shaded synthetic fingers, use real views with their pseudo-labels (the outline band and
   sets where the cameras disagree left out) and hard negatives (white pills, glare, dark
   buttons, text). g2 is a second round whose pseudo-labels came from g1 at width 24.
   Width 8 (126k parameters) is what the Frame can afford.

Held out of all training: inhand-desk sets >= 300, flash sets >= 1100, the three
2026-12-15 dark takes sets >= 600, real-content, the free-apps and no-phone takes
(`models/fingers-*.json`). All numbers below are on those.

## Results

**Lit truth** (`tools/finger_mask.py --lit-truth`): on a saturated white view a finger is
simply the pixels darker than 200 that reach the screen's edge band (the island's zone and
edge strips not judged). This is ground truth only on a plain white page: inhand-desk (a
white note) is the trustworthy one; on real-content and flash the flash page's grey
squares and bars near the edge count as "fingers" too (looked at: most views the grid nets
"miss" there are such squares), so their recall is a lower bound. Per camera view, after
cleanup, Frame, `d2 + d1, blob + unlit` tracker:

| mask | inhand-desk >= 300 (602 views): IoU median / precision / recall / missed / false | real-content (1022): IoU / P / R | flash >= 1100 (291): IoU / P / R | ms per set |
|---|---|---|---|---|
| screen-f2, window, mean, thresh 0.6 | 0.78 / 0.94 / 0.78 / 5 / 7 | 0.68 / 0.86 / 0.62 | 0.70 / 0.74 / 0.60 | 13.1-14.8 |
| fingers-g1-w8, grid, union | 0.82 / 0.84 / 0.99 / 3 / 7 | 0.95 / 0.94 / 0.80 | 0.97 / 0.98 / 0.75 | 7.6-7.9 |
| **fingers-g2-w8**, grid, union | 0.75 / 0.75 / 1.00 / 3 / 7 | 0.95 / 0.94 / 0.82 | 0.91 / 0.86 / 0.75 | 7.7-7.8 |
| fingers-g2-w12 | 0.74 / 0.75 / 0.99 / 4 / 7 | 0.95 / 0.95 / 0.81 | 0.94 / 0.88 / 0.74 | 13.4 |

(missed: a finger in the truth and no hole on it; false: a hole and no finger.) g2's holes
on lit screens are larger than the finger (precision 0.75 against g1's 0.84), not
elsewhere.

**Dark mode** has no truth; judged on sheets of the held-out dark sets (GB10
`~/fip-finger/out/d-g1-w8/`, `d-g2-w8/`, with an mp4 per take; f2:
`~/fip-finger/out/final/`). Sets with a hole (of ~301 per take) / hole size median, p90
(% of the screen):

| mask | twohands | dark-content | still-desk-type |
|---|---|---|---|
| screen-f2, mean, 0.6 | 301 / 8.6, 14.7 | 293 / 10.8, 15.7 | 302 / 9.4, 12.6 |
| fingers-g1-w8, union | 300 / 9.1, 20.3 | 299 / 10.2, 15.9 | 281 / 8.8, 13.0 |
| fingers-g2-w8, union | 294 / 8.9, 21.9 | 296 / 12.3, 18.6 | 289 / 12.4, 17.7 |

On the sheets, both grid nets cut thumbs and fingers on dark-mode screens with sharp
outlines; g2 covers the flat-lying fingers of still-desk more completely (g1 leaves parts,
and one set with a whole hand flat over the screen gets no hole). f2 is blurrier, misses
dark fingers lying flat at its old threshold 0.5, made a false hole at a white UI pill and
at glare. With mean fusion a thumb seen by one camera only (parallax) was lost; union
fixed that.

**Hence the default `models/fingers-g2-w8.onnx`** (dark mode is where the overlay is
needed most and a hole too large only shows the real screen); `fingers-g1-w8` is the
tighter one on lit screens.

### Failure cases seen

- A pose off the phone (mostly one-camera poses): the rectangle shows the hand or the
  desk, 67-100% "holes"; `max_hole` draws none above 35%.
- The tracked rectangle a few mm off the screen in one camera: the bezel shows as a strip
  along an edge (real-content, white screens): the strip rule drops it, unless it joins a
  real finger's hole (then it is kept with it).
- Glare on a white screen (real-content 410: 21% hole), occasional small holes at dark
  widgets with f2.
- A hand lying flat over most of a dark screen can get no hole at all (g1, still-desk).
- The Dynamic Island can read as not screen (f1 on the in-hand take).

**What `max_hole` drops** (g2-w8, union, `max_hole=1.0` so nothing is dropped, Frame
replay of the three held-out dark-period takes; the sheets were looked at):

| take | posed sets | hole > 0 | 0-35% | 35-50% | 50-67% | > 67% |
|---|---|---|---|---|---|---|
| twohands-light | 900 | 826 | 776 | 23 | 6 | 21 |
| dark-content | 901 | 559 | 556 | 3 | 0 | 0 |
| still-desk-type | 902 | 709 | 709 | 0 | 0 | 0 |

- **> 67% (twohands 26-47):** not a pose off the phone. The pose is on the phone, but it
  shows a dark page with one big white pill, and the net reads the dark content as finger.
  Dropping these is right.
- **35-67% (twohands 48-75):** a real thumb, plus false holes in the dark gaps between the
  bright round buttons of a keypad-like page. Neither drawing them nor dropping them is
  right.
- **35-36% (dark-content 655, 656, 658):** a real thumb across a dark screen and nothing
  else. The guard drops it while its neighbours 654 and 657 (33-35%) are drawn, so the
  cut-out blinks off for single sets.

What fixes this is training, not the threshold: hard negatives of dark gaps between bright
UI shapes. Live, `--finger max_hole=0.5` trades the blink for the keypad's false holes.

## Cost and lag

Frame, cool (37-53 C), per posed set: the grid net's cut-out 7.6-7.9 ms median, 9-9.4 ms
p90 (both cameras on two threads; per camera the warp takes 0.03 ms and the width-8 net 1.6
ms, the rest, projection, lens check, fusion, cleanup and threads, is not broken down); f2's
window path 11-15 ms (its network 4.3 ms a camera on a 200 px window); `fingers-g1-w16` 14.3
ms (its net 5.0 ms a camera).
Putting a new mask into the 480 x 1040 picture: 1.2 ms median, 2.8-4.3 ms p90 in the main
loop (bezel 0.75 ms besides). Lag (estimated, not measured live): a mask is ready about one
cut-out (8 ms) after the tracker's result, i.e. the tracker's capture-to-result latency
(43 ms in the bench at `--step-ms 33`, more in wall time on a hot Frame, docs/bench.md and
docs/network.md) plus about 8 ms, and is shown at the next render tick (11 ms); a finger sliding at
20-50 cm/s is about 1-4 cm ahead of its hole then. How the worker thread's 8 ms of CPU per
set slows the tracker on the 4-core Frame is not measured.

The benchmark with the flag off: 22.18 (miss 17.73%, false 32/7200, `--step-ms 33`, d2 +
d1 + blob + unlit, defaults), the same as before the change; the tracker and the bench
don't run any of this code.

## Seen in the headset (2026-12-16 evening)

With the mirror running and `--finger-cutout`, the wearer reported "the thumb in the hole
is visible": the passthrough does show under transparent overlay pixels. The session as a
whole was unusable because of the tracking shake, so nothing more about the cut-out (its
fit, flicker, lag) was judged or measured.

## Not verified

- Anything else about the look in the headset: alignment for each eye, flicker, lag.
- A live smoke test (2026-12-16, headset not worn, test card): `fip.live --finger-cutout`
  started, loaded the model, tracked, and exited cleanly; no phone was in view, so no
  cut-out was drawn.

## Live test

```sh
frame/airplay.sh &
frame/live.sh --net models/screen-d2.onnx --corners models/corners-d1.onnx \
  --hybrid blob_corners=true --hybrid corners_when_unlit=true --no-lit --hold 0.8 \
  --finger-cutout models/fingers-g2-w8.onnx
```

The status line adds `cut-outs N (last X ms, hole Y%)`. Try: thumb on a white screen; a
dark-mode app with one and two thumbs typing; a finger lying flat; swipes (lag); the phone
in landscape. Note per case whether the real finger shows, whether a strip of picture
stays on it (which eye), flicker, holes with no finger. Then the same with
`--finger-cutout models/fingers-g1-w8.onnx`. Knobs: `--finger thresh=0.4` (fewer holes),
`--finger grow=3` (larger), `--finger ema=1` (no smoothing, less lag), `--finger-every 2`
(half the cost), `--finger-fuse mean` (only what both cameras see).

Synthetic training data with exact finger cells (rendered hands, `fip/synth`): docs/network.md,
"Synthetic renderer". It removes the false holes in dark gaps of dark-mode text and covers
flat-lying fingers better on the held-out dark takes, but not the white-pill page, and makes
holes on lit screens larger (lit-truth IoU 0.65 against 0.75); not the default.

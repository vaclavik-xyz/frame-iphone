# The screen detector network

Why: the lit-quad detector (`fip/detect.py`) finds the screen by thresholding its
brightness. It works for a bright screen (a white note, the light home screen) and fails
for what the phone really shows in use: a dark home screen, Control Centre, dark apps, a
screen broken up by icons at the edge (live tests 1 and 2, docs/measurements.md). Tuning
thresholds further did not help on the saved images (a wider closing found the phone's
patch but its corners were 2-4 px off, docs/measurements.md). Decided 2026-12-13 (the
user): a small segmentation network that marks the display's pixels whatever they show;
the geometry after it (stereo, pose, island, filter) stays as it is.

Not a language model: a vision LLM answers in hundreds of milliseconds to seconds, off the
headset, and gives no sub-pixel corners. The tracker needs both cameras about 30 times a
second and corners to about a pixel.

## Pieces

| step | where | what |
|---|---|---|
| recording | Frame | `frame/record.sh`, or guided multi-step sessions with `frame/collect.sh` ([docs/collect.md](collect.md)); for training takes the phone shows `frame/flash/` (or the collect phone page): full white for 200 ms, then 300 ms of random content (black, greys, a home-screen-like grid, text, photo-like blobs, widgets) |
| labels | Frame | `tools/nn_labels.py`: the tracker's sure stereo poses ("anchors": rms under 2 mrad, the screen's size, a lit screen in both cameras) and, between anchors at most 0.35 s apart, the pose interpolated in the world frame (cubic position, geodesic rotation; gaps with a sudden movement skipped). The outline is projected into each side camera with that set's head pose. `tools/nn_check.py` draws them for checking. |
| export | Frame | `tools/nn_export.py`: views with the whole outline in the image (positives) or wholly off it (negatives), plus every n-th set of takes without a phone (`--negatives`); full-size JPEG (quality 95, recompressed to 85 for the transfer off the headset) |
| training | development machine | `tools/nn_train.py` (PyTorch, the `train` dependency group): a small U-Net (8/16/32/48/64 channels down to 1/32 with a dilated block, 272 k parameters), logits at half the input's size; 256 px crops at a random scale 0.22-1; a third of the positives get the screen darkened and painted over; validation on takes (or a take's later sets) held out. Exported to ONNX. |
| inference | Frame | `fip/screen_net.py` through OpenCV's DNN module (no new dependency on the headset): the whole image at quarter size, then a full-size window around each patch; each patch's outline fitted with `fit_quad`, moved onto the screen's edges where they are a clear step (`find_edges`), and handed to the tracker as a `Candidate`. `PhoneTracker(net=...)`, `tools/replay.py --net`, `fip.live --net` add them to the lit-quad detector's. |
| evaluation | Frame | `tools/nn_eval.py`: against the labels, how often a candidate matches the screen (centre within a third of its short side), the corner error, extra candidates, time |

## Measured so far

Speed on the Frame's CPU (OpenCV 5.1, 4 threads): the 272 k-parameter network takes 4 ms
for 256 x 256, 10 ms for 256 x 288 (the whole image at quarter size), 17 ms for 512 x 544.
A whole-image search (both passes) took 5-14 ms a camera (median).

Labels: the outlines drawn on use-thumb (anchors) and still-headstill (interpolated) sets
lie on the screen's edges (`tools/nn_check.py`).

First data (2026-12-13): the 12 recordings with a lit screen, every other labelled set
(1733 views with the screen, 208 without from the no-phone take). Against
`tools/nn_eval.py`, every 5th-10th labelled set:

| network | trained on | in-hand-desk held out: found / corner error median, p90 / extra | no-phone take |
|---|---|---|---|
| lit-quad detector (half size) | - | 99% / 0.9, 1.4 px / 2.0 per view | - |
| v1: 4 levels, 58 k parameters | all but in-hand-desk | 34% / 8.0, 27 px / 0.14 | - |
| v2: 5 levels, 272 k | all but in-hand-desk | 2% / 27 px / 0.10 | 0 candidates |
| v3: as v2 | also in-hand-desk's first half (sets < 300) | 90% / 1.66, 2.21 px / 0.00 (1.15, 1.96 px with `find_edges`) | 0 candidates |

What it says: without a single take of a saturated screen in a bright, IR-lit hand the
network never learnt that look (v1 and v2 on in-hand-desk), and with half of one such take
it finds 90% of the other half with no false candidates. The data, not the architecture, is
what limits it now. v1's probability maps also showed holes in large saturated screens at
half size (whether v2/v3 still have them is not looked at). No network has yet seen a dark
screen (the flash take is needed for that): v2 found nothing in session 1's auto-near take
(a dark screen in view).

### With the flash take (2026-12-13 night)

Two takes, 20 sets/s: `20261213-212306-flash` (90 s: the flash page in the hand, then on
the desk) and `20261213-212441-real-content` (60 s, meant to be the home screen and apps,
but the lit-quad timeline keeps the page's 200/300 ms rhythm through most of it: mostly
the flash page again, in the hand). In the flash take the tracker loses the phone in every
content phase and rarely acquires it again within a 200 ms white phase, so its labels come
from `nn_labels.py --flash`: every set on its own (lit-quad candidates, stereo, the screen's
size, rms up to 4 mrad; a pose counts when another lies within 5 cm in 0.6 s), gaps up to
0.45 s interpolated: 306 anchors and 166 interpolated sets of 1351 (943 views). Drawn, the
anchors lie on the screen; some interpolated outlines are a few pixels off (the phone was
moved fast).

v4 = v3's data plus the flash take (sets < 1100; 2430 positive views), 60 epochs. Results
(real-content held out entirely):

| | lit-quad detector | v4 |
|---|---|---|
| real-content, labelled views (lit moments only, `nn_eval.py`): found / corners median, p90 / extra | 92% / 1.09, 3.97 px / 1.02 | 84% / 1.29, 3.50 px / 0.07 |
| in-hand-desk, sets >= 300: found / corners | 99% / 0.91 px | 95% / 1.21 px |
| real-content through the tracker (`replay.py`): stereo / mono / none | 52% / 7% / 41% | lit + net: 57% / 17% / 26%; net alone: 60% / 21% / 19% |
| jumps over 5 cm between poses < 100 ms apart | 0 of 533 | 0 of 664 (lit + net), 0 of 733 (net alone) |
| no-phone take, auto-near take: candidates | - | 0 |

The network alone keeps the phone through the content phases that the lit-quad detector
loses (dark screens, text, the home-screen grid). Where the screen is lit, the lit-quad
detector still finds a few percent more and puts the corners 0.1-0.3 px closer. Not yet
shown: a real home screen and real apps over a longer stretch, and the live overlay with
the network. `models/screen.onnx` is v4 (1.1 MB); its training manifest (`models/screen.json`,
written after the fact) records the takes and set ranges trained on so `tools/bench.py` can
refuse overlapping benchmark takes.

### Guided session `20261213-2314-base` and pretrained MobileNetV3-Small (2026-12-14)

A 6-step guided collection session (`frame/collect.sh`, 4506 sets) added 1995 training views
(`flash-hand`, `flash-thumb`, `flash-landscape`, `flash-desk`) and two new benchmark takes:
`free-apps` (60 s of real apps with fingers over the display in 86/91 Qwen-tagged samples)
and `no-phone` (40 s room/TV/face-down phone negative).

Benchmarked on the Frame (`tools/bench.py`, `--set lit=false --set hold=0.8`, 5 takes):

| model | val IoU | pooled score (miss %) | false (`no-phone`) | `free-apps` posed | `real-content` step / lat |
|---|---|---|---|---|---|
| v4 (272k U-Net, `models/screen.onnx`) | ~0.90 | **23.92** (23.92%) | 0 / 3600 | **146 / 901** | **34.9 / 45.4 ms** |
| v5 (272k U-Net + new data + 35% finger occl) | 0.925 | 26.49 (26.49%) | 0 / 3600 | 137 / 901 | 35.4 / 46.3 ms |
| MobileNetV3-Small U-Net (959k, ImageNet) | **0.950** | 24.08 (24.08%) | 0 / 3600 | 143 / 901 | 53.8 / 66.9 ms |

Measured CPU speed on the Frame (OpenCV 5.1 DNN, 20 runs): `screen_v4` 5.0 ms (256x288) /
4.5 ms (256x256); `mobilenetv3_unet` 7.6 ms / 6.6 ms; `yolo11n_pose` 29.3 ms (320x320, too
slow for stereo).

What the benchmark shows:
- `MobileNetV3-Small` substantially improves raw mask quality (`val IoU` 0.950, `flash`
  median error 5.47 → 3.76 mm, `posed` 90 → 102) with zero false positives, but full-res
  fine crops on the Frame add ~19–21 ms of latency per step, hurting moving error (21.6 →
  27.0 mm) and cancelling the gain in pooled score.
- All three segmentation models plateau at ~143–146 / 901 posed frames on `free-apps`
  despite `val IoU` rising from 0.90 to 0.95. Diagnostics on `free-apps` showed v4 sees the
  phone in 97% of frames at coarse scale, so the bottleneck under fingers is no longer mask
  segmentation — it is `fit_quad` rejecting finger-indented contours and requiring clean
  4-sided outlines. Next lever: direct 4-corner keypoint regression (e.g. a fast
  `MobileNetV3-Small` corner head without `fit_quad`) or occlusion-tolerant quad fitting.

### Direct 4-corner keypoint regressor (`CornerNet`, 2026-12-14)

`fip/corner_net.py` + `tools/corner_train.py` implement a fixed `256x256` crop regressor
(pretrained MobileNetV3 backbone → 4-channel 64x64 heatmap + DSNT 2D soft-argmax + presence
logit, trained with a 180°-invariant Smooth-L1 corner loss and 40% synthetic finger occlusion).
Measured CPU speed on the Frame (OpenCV 5.1 DNN, 20 runs): `mbv3_small` 6.5 ms, `mbv3_large`
12.3 ms, `resnet18` 70.9 ms (too slow).

A second guided session in front of two monitors (`20261214-0118-base`, 1254 training views +
held-out `free-apps` and `no-phone` takes) plus a 60 s interactive touch-target session
(`20261214-013136-touch`, 68 views) brought the training set to 5955 views (5747 positive).
`CornerNet v3-large` (`mbv3_large`, 80 epochs, batch 64, BF16) was trained on NVIDIA GB10.

In `HybridScreenNet` cascade mode (`cascade=True`, `whole_image_fallback=False`, `min_conf=0.95`),
`v4` handles clean acquisition and sharp mask fitting, while `CornerNet v3-large` steps in on
the tracking ROI whenever fingers or occlusions break `fit_quad`.

Benchmarked on the Frame (`tools/bench.py`, `--set lit=false --set hold=0.8`):

| suite / model | pooled score (miss %) | false (`no-phone`) | `free-apps` posed | `real-content` err / mov p90 | `inhand-desk` miss / err |
|---|---|---|---|---|---|
| **5 takes:** v4 alone (`models/screen.onnx`) | 23.92 (23.92%) | 0 / 3600 | 146 / 901 | 3.59 / 41.52 mm | 28.1% / 2.79 mm |
| **5 takes:** v4 + `CornerNet v1` (no cascade, conf 0.5) | 58.88 (31.10%) | 100 / 3600 | 338 / 895 | 5.64 / 42.82 mm | 29.5% / 3.34 mm |
| **5 takes:** **v4 + `CornerNet v3-large` (ROI cascade, conf 0.95)** | **22.76 (22.76%)** | **0 / 3600** | **253 / 895 (+73%)** | **3.43 / 33.23 mm (-8.3 mm)** | **24.6% / 2.53 mm** |
| **2 monitor takes:** v4 alone | 15.99 (15.99%) | 0 / 3600 | 485 / 892 (shown 93.7%) | — | — |
| **2 monitor takes:** **v4 + `CornerNet v3-large` (ROI cascade)** | **14.41 (14.41%)** | **0 / 3600** | **510 / 870 (shown 95.5%)** | — | — |

The ROI cascade beats v4 on every suite while keeping 0/3600 false positives on both room/TV
and dual-monitor `no-phone` takes (`step_ms` 10.9 ms idle, 28.2–38.7 ms tracking).

## Distilled `CornerNet v4` (`mbv3_small`) and offline stress test (2026-12-14)

To halve `CornerNet` CPU cost on the Frame (~6.5 ms vs 12.3 ms) without losing accuracy under
motion blur and finger occlusion, `corners-v4-distill.onnx` (`MobileNetV3-Small`, 64×64 DSNT,
3.95 MB ONNX) was distilled on NVIDIA GB10 from the `corner-v3-large` teacher (heatmap MSE +
corner L1 + presence BCE, 80 epochs × 250 steps, batch 64, BF16, 40% finger occlusion, 25%
directional motion blur; best `val_med = 1.27 px`, `pres_acc = 1.000`).

Offline stress test on the held-out `val` split (`tools/corner_eval.py`, 246 positive + 235
negative crops, `min_conf = 0.95`, measured on Mac CPU):

| model | size | clean med/p90 (rec) | fingers med/p90 (rec) | blur med/p90 (rec) | dark_ui med/p90 (rec) | rot 45° (rec) | FP | Mac ms |
|---|---:|---|---|---|---|---|---|---:|
| `corners.onnx` (`v3-large`, 4-ch) | 12.0 MB | 1.69 / 2.41 px (100%) | 2.24 / 3.30 px (100%) | 1.94 / 2.82 px (100%) | 2.21 / 7.35 px (100%) | 304 px (**0%**) | 0 / 235 | 5.72 |
| `corners-v4-distill.onnx` (`v4-small`, 4-ch) | 3.95 MB | 1.62 / 3.03 px (100%) | 2.30 / 3.73 px (100%) | 1.84 / 2.89 px (100%) | 2.86 / 4.88 px (90%) | — | 0 / 235 | 3.08 |
| `corners-v5-ui-hardneg.onnx` (`v5-small`, 4-ch) | 3.95 MB | 1.93 / 3.21 px (100%) | 2.49 / 3.90 px (100%) | 2.02 / 3.13 px (100%) | 1.63 / 3.39 px (100%) | — | 0 / 235 | 3.30 |
| `corners-v7-peaks-large.onnx` (`v7-large`, 1-ch 4-peak) | 12.0 MB | **1.17 / 1.92 px** (100%) | **1.43 / 2.37 px** (100%) | **1.36 / 2.03 px** (100%) | **1.06 / 1.52 px** (100%) | **1.42 px (100%)** | 0 / 235 | 6.43 |
| `corners-v7-peaks-small.onnx` (`v7-small`, 1-ch 4-peak) | 3.95 MB | **1.58 / 2.25 px** (100%) | **1.92 / 2.77 px** (100%) | **1.63 / 2.28 px** (100%) | **1.42 / 2.55 px** (100%) | **1.53 px (100%)** | 0 / 235 | **3.07** |

Replacing 4 ordered channels (which suffered a 180° topological branch cut under 360° rotation)
with a 1-channel 4-peak Gaussian heatmap (`decode_4peaks_numpy`, 3×3 NMS + 5×5 sub-pixel centroid)
trained with exact 1-step 360° affine warps lifts 45° wrist-tilt recall from 0% to 100% while
beating `v3-large` in every single regime — even in the 2× faster `mbv3_small` student (`3.07 ms`).
### On the Frame (2026-12-14 evening, code at 993e1f9)

`tools/bench.py --set lit=false --set live.hold=0.8`, the 7 takes of `bench/takes.json`
(results in `~/frame-iphone-bench/v7ab/` on the Frame). Pooled miss %; two variants were
run twice to see the run-to-run noise.

| screen net | corner net (ROI cascade) | pooled miss % | `inhand-desk` miss | `free-apps` posed (2314 / 0118) |
|---|---|---|---|---|
| v4 | none | 21.58 | 21.0% | 195 / 662 |
| v4 | v3-large | 21.60, 21.54 | 20.3%, 19.9% | 497 / 653 |
| v4 | v7-peaks-small | 21.94 | 21.9% | 504 / 657 |
| v4 | **v7-peaks-large** | **21.23, 21.27** | **17.0%, 16.9%** | 424 / 662 |
| v6 | none | 25.75 | 32.4% | 187 / 656 |
| v6 | v7-peaks-small | 22.76 | 23.0% | 325 / 822 |

0 false shows in every run (no-phone takes, 7200 ticks). Repeats differ by 0.04-0.06
points, so v7-large's 0.3 points over v3-large is real but small; screen-v6 is worse than
v4 on its own (the flash take misses 45% against 31%) and is not used.

**Why the corner nets hardly move the score**: the bench has truth only where the lit-quad
detector's labels are, and on the `free-apps` takes that is 429 and 444 of 5400 render
ticks (8%), the moments with the screen uncovered. The corner nets roughly double the
posed sets there (195 to ~500), but those extra poses fall where there is no truth to
score them. Neither the 45-degree recall of v7 nor finger occlusion is measured by this
bench; it needs truth for the covered moments (live test, or ground truth from the phone).

## Dark-mode phone in front of a laptop (2026-12-15 night)

Live test 15: "as soon as the screen isn't white it stops working" and the overlay
"dances" in two hands. Three takes with the phone in **dark mode** (white text on black),
the user half-lying with the laptop and monitors (also dark text) behind the phone:
`20261215-011622-twohands-light` (both hands, landscape and portrait),
`20261215-011807-dark-content` (dark app or video, one hand then two),
`20261215-011908-still-desk-type` (phone still on the lap/desk, typing). Replayed with
v4 + `corners-v7-peaks-large` (every 2nd set, /tmp/fip_stage.py-style stage counts):

| segmentation | twohands posed | dark-content posed | still posed |
|---|---|---|---|
| v4 (`screen.onnx`) | 31 / 901 | 0 / 901 | 0 / 902 |
| v6, v5, MobileNetV3 | 31-53 / 901 | 0 / 901 | 0 / 902 |
| v6 + CornerNet corners on unlit candidates (`corners_when_unlit`) | 41 / 451 | 40 / 451 | 0 / 451 |

Where it fails, stage by stage (v6): the mask finds the phone in one or both cameras in
40-55% of sets (v4 hardly ever: its probability maps miss the dark-mode phone, v5/v6/
MobileNetV3 segment it), but the quads in the two cameras don't match: ray miss 10-34 mm,
stereo rms 26-64 mrad (gate 4 mrad), scale 0.7-0.8, because the phone overlaps the
laptop's dark-text screen in the image and the quad takes part of the phone or both. The
lit-quad edge refinement needs a bright screen, so the corners stay the mask's.
`corners_when_unlit` (CornerNet's quad for candidates whose edges are not found) is in
`HybridScreenNet` but off: on the 7-take bench it scored 19.95 against 17.65 (more posed
sets, 2777 vs 2451, but real-content 24.3% vs 19.3% miss and +10 ms), and with v6 it made
false poses on the no-phone takes (score 192). The lever is training data of this scene:
a dark-mode phone over dark-text screens, two hands, and no-phone negatives with the
laptop and monitors showing dark text.

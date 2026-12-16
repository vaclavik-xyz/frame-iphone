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
v4 + `corners-v7-peaks-large` (all sets; the last row every 2nd set):

| segmentation | twohands posed | dark-content posed | still posed |
|---|---|---|---|
| v4 (`screen.onnx`) | 31 / 901 | 0 / 901 | 0 / 902 |
| v6 / v5 / MobileNetV3 | 67 / 30 / 53 of 901 | 0 / 901 | 0 / 902 |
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

### Training for the dark-mode scene (2026-12-15/16)

**Synthetic data alone does not do it.** `tools/dark_synth.py` paints dark-mode content
(white text on black, keyboards, video blocks) on the phone's display in labelled views,
pastes dark-text laptop/monitor screens behind it (the phone stays in front) and adds two
thumbs; on phone-free views the pasted screens are hard negatives. Fine-tuned on GB10 at
50% of views (`nn_train.py --dark-synth`, `corner_train.py --dark-synth`, `--init` from the
current models): `screen-s1` (from v6, val IoU 0.886), `screen-s2` (from v4, 0.875),
`corners-s1` (from v7-peaks-large, val_med 1.20 px). Offline (`tools/corner_eval.py`, its new
`dark_scene` regime, its own random stream so the other regimes match the table above)
corners-s1 is as good as v7-large or better everywhere (clean 1.15 / 1.67 px, dark scene
1.20 / 1.81 px, 100%, against 2.59 / 6.10 px, 91%; false positives 0/235 and 0/235 with
pasted dark screens, v7-large 1/235), but replayed on
the Frame (`tools/dark_eval.py`, all sets, network alone, cascade) nothing poses:

| seg + corners | twohands | dark-content | still-desk | all 2704 |
|---|---|---|---|---|
| v4 + v7-large | 31 | 0 | 0 | 31 |
| v6 + v7-large | 67 | 0 | 0 | 67 |
| s1 / s2 + v7-large | 38 / 49 | 0 | 0 | 38 / 49 |
| v4 / s1 / s2 + corners-s1 | 42 / 45 / 37 | 0 | 0 | 42 / 45 / 37 |

Bench (`bench/takes.json`, Kalman, `lit=false live.hold=0.8`) with v4 + corners-s1: 18.08
against 17.65 (false 0/7200, shake p90 1.28 mm, flips 0, posed 2511 vs 2451; inhand-desk
17.4% vs 16.2% miss, the rest within 0.4 points).

**Why**: looked at full size, the dark phone's text lines and the laptop's look alike, and
every segmentation model's probability is about 0 on the phone (no proposal, so nothing
downstream runs). CornerNet given a box around the phone finds it (corners-s1: presence
0.96 / 0.54, stereo rms 2.1 mrad, scale 0.87, 29 cm; the quads on the phone).

**Pseudo-labels** (`tools/dark_labels.py`, on GB10 from JPEG copies of the side views,
`tools/views_export.py` + `fip/sources/views.py`): CornerNet corners-s1 over a grid of
240/340/480 px windows (GPU, batched) plus the segmentation quads; a stereo pose counts
when rms <= 3 mrad, scale 0.85-1.0 and two sets within 0.25 s agree (2 cm, 12 deg); then
propagated from those anchors with CornerNet in the predicted window, and interpolated.
twohands 641 anchors + 77 interpolated of 901 sets, dark-content 503 + 24, still-desk
898 + 4 (scale 0.896-0.908). Sheets of 64 random labels (`tools/views_check.py`) all lie on
the phone, a few propagated ones a few px off; `tools/views_manifest.py` drops sets more
than 15 mm from their neighbours' midpoint (42 sets, e.g. still-desk 190 slid along the
phone). Where the old tracker posed (v6 + v7, twohands), its outline is 1.53 / 2.23 px
(median / p90) from the label. In the repo: `bench/labels-dark/`, `bench/takes-dark.json`
(sets >= 600 held out). Caveat: the corners are CornerNet corners-s1's, so the error columns
below favour CornerNet-like corners.

**Training on them**: sets < 600 of the three takes (2600 positive views) at sampling weight
2 with the 5955 earlier views, 30% synthetic dark scene: `screen-d1` (from s1, val IoU 0.882),
`screen-d2` (from v4, 0.865), `corners-d1` (from cs1, val_med 1.22 px; `corner_eval.py`
clean 1.23 / 1.84 px, fingers 1.56 / 2.34, dark scene 1.24 / 2.01, false 0 + 0). The coarse mask then
covers the phone (median 0.93-0.97 of its outline at quarter size against 0.23-0.65 for v6),
but `fit_quad` turns that 15 x 35 px blob into a quad in only 16 of 40 still-desk views. Hence
`HybridScreenNet(blob_corners=True)`: CornerNet on the box of each coarse patch without a
candidate (its quad kept when confident and centred in the patch). With it and
`corners_when_unlit` (CornerNet corners for unlit mask quads, whose outline corners don't fit
stereo), held-out sets >= 600 replayed on GB10 from the JPEG views (`dark_eval.py`, whole
tracker; step times are GB10's, not the Frame's; the same replay of v6 + v7 posed 66 of the
Frame's 67 on twohands):

| seg + corners, flags | posed of 904 | stereo | label error twohands / dark / still (px, median) | noise p90 (mm) | flips |
|---|---|---|---|---|---|
| v4 / v6 + v7-large, s1 + cs1 (any flags) | 0 | 0% | - | - | 0 |
| d1 + cs1, no flags | 0 | 0% | - | - | 0 |
| d1 + cs1, blob | 693 (77%) | 37% | 4.1 / 3.4 / 2.9 | 12-37 | 0 |
| d1 + d1, blob | 862 (95%) | 61% | 2.8 / 3.7 / 2.8 | 10-31 | 0 |
| d2 + d1, blob | 889 (98%) | 71% | 2.8 / 3.6 / 2.9 | 5-36 | 0 |
| d1 + cs1, blob + unlit | 748 (83%) | 52% | 3.9 / 3.2 / 2.1 | 12-23 | 0 |
| **d1 + d1, blob + unlit** | **904 (100%)** | **93%** | **2.8 / 3.6 / 1.8** | **7-10** | 1 |
| **d2 + d1, blob + unlit** | **904 (100%)** | **92%** | **2.7 / 3.6 / 1.9** | **5-11** | 0 |

No posed set > 20 px from its label; the 82 dark-content sets posed without a label
(sheets checked) are on the phone. Not yet measured (needs the Frame): the bench on
`bench/takes.json`. Offline proxies on the old held-out views (inhand-desk >= 300, flash
>= 1100, whole-image HybridScreenNet):

| seg + corners, flags | inhand-desk found / corner err / extra | flash found / err | candidates on 52 views of the 2026-12-12 no-phone take |
|---|---|---|---|
| v4 + v7-large, none | 189/198, 1.24 px, 0 | 46/48, 1.26 px | 0 |
| v4 + v7-large, blob + unlit | 198/198, 1.20 px, 0 | 48/48, 1.28 px | 0 |
| d1 + d1, blob + unlit | 197/198, 1.16 px, 1 | 47/48, 1.70 px | 14 |
| d2 + d1, blob + unlit | 187/198, 1.14 px, 22 | 48/48, 1.46 px | 12 |

The candidates in the no-phone views are a bright, nearly square object in the hand (seen
by d1/d2 with the flags or without); whether stereo's scale gate keeps them from posing is
what the bench's false count (hard requirement 0/7200) will tell. Model files:
`screen-{s1,s2,d1,d2}.onnx`, `corners-{s1,d1}.onnx` (+ `.pt`) on GB10 in `~/fip-dark/models`.

### On the Frame bench, and the phone's dark side (2026-12-16)

`tools/bench.py --step-ms 33` (deterministic: the Frame was throttled), the default
`lit=true live.hold=0.4` unless noted, Kalman filter; the dark-take truth is
`bench/takes-dark.json` (pseudo-labels, sets >= 600 held out of training):

| seg + corners, HybridScreenNet options | takes.json score (miss %, false /7200) | flips | takes-dark miss % (posed /904) |
|---|---|---|---|
| v4 + v7-large | 22.22 (17.78, 32) | 0 | 100 (0) |
| v4 + v7-large, blob + unlit | 34.39 (18.00, 118) | - | 96.56 (217) |
| d1 + d1, blob + unlit | 229.88 (17.65, 1528) | - | 67.88 (900) |
| d2 + d1, blob + unlit | 62.73 (17.73, 324) | 2 | 66.26 (898) |
| **d2 + d1, blob + unlit, acquisition content gate** | **22.18 (17.73, 32)** | 2 | **66.26 (898)**; smoothed truth 53.96 |
| v4 + v7-large, gate | 22.22 (17.78, 32) | 0 | - |

(Rows 1-4 measured by the orchestrating session from `~/frame-iphone`, the rest from
`~/fip-dark2` with the same models and code apart from the gate.) The 32 false ticks are one
set of the 0118 no-phone take, acquired through the lit-quad path; with `lit=false
live.hold=0.8` the gate removes them as well (d2 + d1: false 0/7200 on both no-phone takes,
v4 + v7: 18.34, false 0).

**The false shows** of d2 + d1 (292 ticks, 39 posed sets: 2314 no-phone take, sets 0-6 and
392-424) are a phone held in two hands with its dark glass to the cameras: at full size
edge-to-edge black glass with rounded corners, glare across it and short reflections along one
short end, no camera plateau, so most likely the front with the screen off (stereo rms
0.8-2.3 mrad, scale 0.87-0.94: geometrically it is the phone). An OLED showing black looks the
same as a switched-off one, and the flash takes trained on as screens contain black phases, so
no detector of the outline can tell them apart. Hence a gate in the tracker
(`PhoneTracker(acquire_content=(70, 40))`, default on): acquiring without the island
(`_by_net`, `_steady`), every chosen view must show a lit screen (median grey >= 70 inside the
quad, rectified to 32 x 64 and shrunk to 84%) or content (90th percentile - median >= 40).
Tracking is not gated: a screen going black keeps its pose by continuity. It passes 99.6% of
the labelled dark-mode views and 96.2% of the lit/flash ones (the rest: the flash page's black
phases); on the held-out dark sets the GB10 replay still poses 904/904. No footage of the
phone's back exists outside the two bench no-phone takes (the 2026-12-12 no-phone take shows a
glass in the hand), so a learnt screen-vs-back verifier was not trained; the gate needs no
negatives.

**The 4-7 mm on the dark takes** (still-desk: phone lying still) is mostly the truth's own
noise: every pseudo-labelled set is a stereo fit on its own, and from one set to the next the
labels turn 2.5 deg / move 4.5 mm along the normal (median) where the tracker's raw poses
turn 1.5 deg / 2.2 mm. `tools/smooth_labels.py` (straight-line position fit and chordal-mean
rotation over +-3 sets; `bench/labels-dark-smooth/`, `bench/takes-dark-smooth.json`) brings the
labels to 0.4-0.5 deg / 0.5-0.8 mm; against them the raw-pose corner error falls from 5.75 to
4.45 mm (still-desk) and 4.63 to 3.24 mm (twohands), and the bench's dark miss from 66.26% to
53.96%. What remains on still-desk is a constant offset of about 3 mm (-1.7 mm along the long
side, +1.2 across, +2.4 along the normal) between corners-d1's corners and corners-s1's (which
made the labels) plus the tracker's jitter: corner placement, not a gross tracker bias, and
not a screen-vs-bezel offset (that would show as a scale difference: 0.895 against 0.902).

**Step time** (wall time, Frame cool at 45-51 C, default `lit=true live.hold=0.4`, gate on,
two interleaved runs each): v4 + v7-large scores 22.21 / 21.82 (false 0), d2 + d1 + blob +
unlit 24.08 / 23.08 (false 0, flips 2 / 0). Median / p90 step per take, ms:

| take | v4 + v7-large | d2 + d1, blob + unlit |
|---|---|---|
| real-content | 62-63 / 100-107 | 74-77 / 119-122 |
| flash | 91-92 / 133-134 | 104-108 / 156-163 |
| inhand-desk | 69 / 82-84 | 72-76 / 86-91 |
| free-apps (2314, 0118) | 72, 83-87 / 115-142 | 98, 91-100 / 157-166 |
| no-phone (2314, 0118) | 51-52, 63-64 / 69-99 | 76, 80-81 / 103-121 |

The options cost 3-26 ms a step, most while searching (no-phone +24 ms: CornerNet on every
coarse patch) and on the free-apps takes; the 1-2 points of score they lose in wall time come
from that (fewer sets processed: 3246-3268 against 3776-3822 results). Not yet tried: running
`blob_corners` only every few sets while nothing is tracked, or CornerNet v7-small for it.

## Synthetic renderer (2026-12-16)

Why: every real view is one person's hands in one room, labelled by the tracker or by
CornerNet pseudo-labels, and nothing labels where fingers cover the screen. `fip/synth`
renders stereo views with exact labels: an iPhone 17 Pro Max slab (rounded body, display
158.4 x 72.9 mm with rounded corners and the Dynamic Island, black bezel, metal band, back
glass, full-width camera plateau with three lenses) held by articulated hands, ray-traced
through each side camera's own KB4 model (`fip.camera.Camera.unproject` per pixel, so the
picture bends exactly as `Camera.project` puts the labels), over real background pairs.

**Hands.** A procedural articulated hand (`fip/synth/hand.py`): palm, four fingers with
three phalanges, a thumb with a two-angle base and its own flexion axis, a forearm bare or
in a sleeve, all tapered capsules joined per hand by a smooth minimum; size 0.82-1.18 of an
adult hand, finger thickness 0.85-1.2, IR albedo 0.3-0.75. No third-party data or model:
MANO (the usual parametric hand) is licensed for non-commercial research only and needs a
registration, and no openly licensed articulated hand mesh was needed for capsule-level
silhouettes. No public hand dataset, texture or video is used. Grasps
(`fip/synth/scene.py`): one hand with the thumb on or over the screen; two-hand portrait
typing; landscape (hands at the ends); a card pinch (thumb on the glass, index under the
back); a pointing finger over the screen (the other hand holding the phone half the time);
the phone alone; any of them shown from the back (15%). Thumb and finger poses are
sampled from each digit's own reachable set (a digit tip touching the glass or hovering up
to 3 cm, or wrapping the far edge / resting on the back) and kept out of the phone (deepest
sinking <= 4 mm); forearms point towards an elbow below the head. 8% of scenes add a pen.

**Look.** A headlight at the camera (the side cameras' IR illumination, 1/(r^2 + 0.12^2))
and a room ambient; skin with wrapped Lambert and a faint specular; the display emitting
500-2500 DN for white (saturated) with a glow, or dark mode; glass glints and an optional
glare streak; content kinds white (with a browser toolbar half the time), light app, dark
mode, home screen, video, black (OLED on), off, keypad (bright round buttons with dark gaps)
and pill (dark page with big white pills; the last two are the finger net's failure cases,
docs/fingers.md); an auto-exposure-like gain (log-normal, sigma 0.25) and gamma on the
whole image, lens blur, read and shot noise, motion blur (a smear along the phone's image
motion, 40% of scenes), JPEG 85-95. Backgrounds: both cameras of one set of a recording
without a phone, turned about the principal point half the time; only the 2026-12-12
no-phone take (104 sets) is available on GB10, so the room is the real data's room
(other rooms are not covered by this).

**Labels** (`fip/synth/labels.py`, `tools/synth_render.py`), per view in
`tools/nn_export.py`'s manifest format, so `nn_train.py` / `corner_train.py` read synthetic
directories as they are: `corners` (null for the back and for views without the phone),
`outline` (the same four points whatever the facing), `display_corners`, `island`, `front`,
`pose` and `label_pose` (4 x 4, head frame), and `mask`, a PNG of classes (display, island,
bezel, frame, back, plateau, skin, sleeve/pen). The labelled rectangle is the tracker's, not
the display: 0.90 x `DEFAULT_SIZE` (the real labels' scale 0.88-0.92) with its +x edge
6.2 mm above the island's centre, as measured on real views (docs/detection.md, "Where to
draw"); a first version that put it 1.5 mm inside the display's edge left the island 3 mm
too close to the edge on a sheet next to real views. Seen on synthetic views, the networks
trained on real data follow the lit area's edges (the full 158.4 mm display) where the
label ends 13 mm short: on the real phone the lit area itself ends there (a toolbar or dock
at the bottom of the flash page and the notes), so on lit screens the real labels and the
lit area coincide and only synthetic views separate the two. `tests/test_synth.py` covers
the geometry, kinematics and labels without torch; `tests/test_synth_render.py` checks
that the traced display matches the projected outline (IoU > 0.97 in both cameras).
`tools/synth_grid.py` samples synthetic views on the finger net's grid (`plane_maps` with the
label's pose, as live) with exact finger cells; `tools/finger_train.py --synth` mixes them
in. Sheets: `tools/synth_sheet.py`.

**Render throughput** (GB10, torch CUDA in `~/fip-synth/.venv`, the GPU shared with a resident
LLM server): one process 0.1-0.3 s per view without blur, about 1 view/s with scene sampling
and file writing; six processes 3.5-5 views/s together (CPU-bound per process). The training
set, 6000 scenes = 11862 views (10052 with a label, 1810 backs), took 56 min. A first version
(2 x 2 rays everywhere, sub-frame motion blur, the whole image traced whenever an arm left
the field of view) managed 1 view/s in all.

### Does it help? A/B on held-out real takes (2026-12-16)

Every arm fine-tuned the current models the same way on GB10 (20 epochs, lr 5e-4 for the
screen and corner nets, 30% dark-synth, the real data of screen-d2 / corners-d1 with the dark
takes at weight 2), with (**y1**) or without (**r1**, the control) the synthetic views at
weight 0.5 (about 35% of samples). Held out of everything: the dark takes' sets >= 600,
inhand-desk >= 300, flash >= 1100, the bench takes. Offline on GB10 (`tools/dark_eval.py`
whole tracker with blob + unlit; `tools/views_eval.py` whole-image search):

| seg + corners | dark >= 600: posed / stereo / flips | label err twohands / dark / still (px, median) | noise p90 twohands / dark / still (mm) | inhand-desk found / err (px) | flash err (px) | synthetic val found (dark / white) |
|---|---|---|---|---|---|---|
| d2 + d1 (current) | 904 / 92.3% / 0 | 2.74 / 3.62 / 1.89 | 4.87 / 10.91 / 11.33 | 93.9% / 1.14 | 1.46 | 44% / - |
| r1 + r1 (real only) | 904 / 92.1% / 1 | 2.53 / 3.22 / 1.83 | 5.32 / 9.48 / 9.82 | 95.5% / 1.10 | 1.43 | 47% / 60% |
| y1 + y1 (real + synthetic) | 902 / 93.9% / 0 | 2.85 / 3.27 / 1.97 | 6.97 / 8.99 / 11.41 | 97.5% / 1.17 | 1.98 | 74% / 78% |
| d2 + y1 | 904 / 90.6% / 0 | 2.82 / 3.35 / 1.93 | 7.44 / 10.34 / 11.61 | 93.9% / 1.15 | 1.93 | 60% / - |
| y1 + d1 | 902 / 91.3% / 0 | 2.72 / 3.55 / 1.91 | 6.47 / 9.75 / 11.38 | 97.5% / 1.20 | 1.59 | 53% / - |

The synthetic corner net (corners-y1) places real corners worse (flash 1.46 -> 1.93 px,
more noise on twohands): on synthetic lit screens the lit area runs 13 mm past the label's
end, on real ones it does not (above), so it learns to rely on geometry the real views
rarely contradict. The synthetic screen net (screen-y1) finds more of the held-out
inhand-desk views (93.9 -> 97.5%) at the same corner error, and leaves 2 dark-content sets
unposed. False candidates on the 2026-12-12 no-phone views fell from 0.23 to 0.14 per view
with screen-y1, but those views are the synthetic backgrounds, so that number is not a
held-out one. On the synthetic val shard (509 views, own seed) the y1 nets are far better,
as expected in their own domain; the current nets find only 20-60% of synthetic phones and
put their corners 7-10 px off, mostly on the lit display's edge instead of the label's.

**Frame bench** of screen-y1 + corners-d1 (blob + unlit, gate on, `--step-ms 33`, models in
the Frame's `~/fip-synth-models`, results in `~/fip-synth-bench/`): `bench/takes.json` score
**22.10** (miss 17.65%, false 32/7200, flips 0) against 22.18 for d2 + d1 (17.73%, 32, flips
2): real-content 21.1 vs 21.3% miss, flips 0 vs 2, posed 841 vs 832; free-apps posed 799 /
712 vs 787 / 702; inhand-desk and flash miss unchanged. Within the run-to-run noise of
earlier repeats (0.04-0.06) plus a little. `bench/takes-dark.json`: 66.71% miss against
66.26% (twohands 52.3 vs 54.7%, dark-content 89.1 vs 87.7%, still-desk 64.5 vs 61.9%).

**Verdict for the tracker's nets:** with these renders, synthetic data does not measurably
improve the tracker on held-out real takes. screen-y1 is at best a small gain (more posed
sets, fewer flips on real-content, more inhand-desk views found), corners-y1 a small loss;
neither is made the default. Not measured: other hands and rooms (no such footage exists),
which is where synthetic data should matter most.

**Finger net** (`fingers-g2-w8`, the live default, fine-tuned 20 epochs at lr 1e-3 on its
own data: r1 without, y1 with 10017 synthetic grid views at 35% of samples, y2 also with
2032 views of a shard of dark / black / keypad / pill pages with mid-grey pill pages).
Synthetic val (`tools/finger_grid_eval.py`, 418 views with a finger, 91 without): IoU 0.35
(g2), 0.35 (r1), 0.82 (y1), 0.82 (y2); views without a finger that get a hole 55, 55, 15, 17.
Real, held-out dark takes (`tools/finger_mask.py`, tracker d2 + d1, union, `max_hole=1.0`;
sets with a hole of 0-35 / 35-50 / 50-67 / > 67% of the screen):

| net | twohands sets 26-75 (keypad and pill pages; trained on by every net) | dark-content >= 600 | still-desk >= 600 |
|---|---|---|---|
| g2-w8 | 2 / 11 / 13 / 21 | 296 / 5 / 0 / 0 | 289 / 0 / 0 / 0 |
| r1-w8 | 6 / 11 / 9 / 21 | 297 / 4 / 0 / 0 | 287 / 0 / 0 / 0 |
| y1-w8 | 19 / 7 / 2 / 19 | 301 / 0 / 0 / 0 | 298 / 3 / 0 / 0 |
| y2-w8 | 18 / 9 / 1 / 19 | 300 / 0 / 0 / 0 | 301 / 1 / 0 / 0 |

Sheets (`out/synth/pick-*` in this worktree, GB10 `~/fip-synth/eval/pick-*`): on dark-content
655-656 g2's hole includes a false patch in the dark gap under the text (37-41%, dropped by
the 35% guard: the blink of docs/fingers.md) and y1's is the thumb alone (27%); on still-desk
752-755 y1 covers the whole hand where g2 leaves parts of the fingers uncovered (hence larger
holes, 35-38%); on keypad pages y1 cuts mostly the thumb (39% vs 53%, 33% vs 42%) but still
a strip of the dark gap between the key columns; **the dark page with one big white pill
(twohands 26-47) is not fixed** by y1 or y2 (88-94% hole). Lit truth (Frame, inhand-desk >=
300, 602 views, union): g2 IoU 0.75 / precision 0.75 / recall 0.996, y1 0.65 / 0.64 / 0.999:
y1's holes on a white screen are larger than the finger. So for the finger net synthetic
data helps on dark screens (the visible gain of this work) and costs precision on lit ones;
`fingers-g2-w8` stays the default until a live test decides.

Models (gitignored; manifests in `models/` for screen-{r1,y1}, corners-{r1,y1} and fingers-y1-w8, none for fingers-r1-w8 and fingers-y2-w8): GB10 `~/fip-synth/models` (`screen-{r1,y1}`,
`corners-{r1,y1}`, `fingers-{r1,y1,y2}-w8`, `.onnx` + `.pt`); data `~/fip-synth/data`
(`synth-a0..a5` training, `synth-val`, `synth-b0..b3` the dark/keypad/pill shard,
`grid-*`); evaluations `~/fip-synth/eval`. Sheets of renders next to real views:
`out/synth/sheet2-crops.jpg` (`tools/synth_sheet.py`, synthetic rows first).

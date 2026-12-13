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
| recording | Frame | `frame/record.sh`; for training takes the phone shows `frame/flash/` (served by `frame/flash.sh`): full white for 200 ms, then 300 ms of random content (black, greys, a home-screen-like grid, text, photo-like blobs, widgets) |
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

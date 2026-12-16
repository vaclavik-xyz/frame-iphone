# Recording on the Frame

Recordings are what the offline evaluation runs on (`fip.sources.recording`). They show
your room and hands: they stay on the headset in `~/frame-iphone-rec` (mode 0700) unless
moved.

## Setup (once)

```sh
rsync -a --exclude .git --exclude .venv ./ frame:frame-iphone/      # from a checkout
ssh frame 'cd ~/frame-iphone/frame/poselog && ~/.local/share/frametop/releases/current/scripts/in-box make'
```

The pose logger builds in Frametop's container (it has g++) against SteamVR's own
`libopenvr_api.so`, with Valve's `openvr.h` fetched at a pinned tag and SHA-256.
Nothing is installed and no capability is changed: ft-camd already has its file
capabilities from Frametop's installer (`cap_dac_read_search,cap_sys_ptrace,cap_perfmon`,
read with `getcap` 2026-12-12). framevision's SECURITY.md advises against
`CAP_DAC_READ_SEARCH`; that grant is Frametop's, not ours, and our own camera reader
(source 3 in docs/plan.md) will not need it.

## A take

```sh
frame/record.sh NAME SECONDS [NOTE...]
FIP_RECORD_HZ=10 frame/record.sh ...        # at most 10 sets a second
FIP_DARK=1 frame/record.sh ...              # also the near-black exposures (twice the data)
FIP_STAGE=0 frame/record.sh ...             # write straight to disk (default: stage in /dev/shm)
FIP_MIRROR=1 frame/record.sh ...            # also the AirPlay mirror (frame/airplay.sh running), below
FIP_IMU=1 frame/record.sh ...               # also the phone's IMU (FrameMotion app), imu.bin: docs/imu.md
frame/record-session.sh frame/takes/screen-survey.txt [FIRST]
```

`record.sh` starts ft-camd as a transient user unit (`fip-camd`), with `--with-dark`
only when `FIP_DARK=1` (the dark frames showed nothing of the phone in session 1,
docs/measurements.md), unless Frametop's own `frametop-camd.service` already runs;
meta.json says which. The take is written to /dev/shm first and moved to disk afterwards
with direct I/O at idle priority (two compositor crashes while writing 83 MB/s straight
to disk, docs/measurements.md session 3); Frametop's container shares the host's
/dev/shm (checked 2026-12-12). It runs `fip-poselog` and `ft-hands --record-only` in
Frametop's container. With the headset off the cameras idle (0 fps measured
2026-12-12), so `ft-hands --record-for` would never end: after SECONDS + 15 s it is
stopped through its pidfile and meta.json gets `ft_hands_rc: 124`.

`record-session.sh` runs the takes of a list in a row. Before each: a notification with
the instruction, a chime, three ticks, the shutter sound at the start, "complete" at
the end. **The notifications do not reach the headset:** in session 1 Steam's
notification daemon failed to forward every one ("cannot execute binary file",
2026-12-12), so the person wearing the headset heard the sounds but saw no
instruction. Give each take's instruction where they can read it (the chat) before
starting it; the sounds still mark start and end.

## What a take holds

| File | |
|---|---|
| `sets.bin` | Frametop FHSET01 frame sets (`hands/track/record.h`): every camera's frame, plus `<name>_dk` dark exposures with `FIP_DARK=1` |
| `poses.jsonl` | head pose, 250 Hz, `{"t": CLOCK_MONOTONIC ns, "hmd": {"m": 3x4, "r", "ok"}}` |
| `xrservice.json`, `device_config.json` | copies of the factory calibration in `/persist` |
| `meta.json` | `raw_minus_mono_ns` at start and end, start/end times, note, camd source, rate |
| `ft-hands.log`, `ft-camd.log`, `poselog.log`, `sides.json` | the tools' own output |
| `mirror.bin`, `mirror.json`, `mirror.log` | with `FIP_MIRROR=1`: the AirPlay mirror's frames, grey, and the recorder's summary (below) |

Mono camera timestamps are `CLOCK_MONOTONIC_RAW`; poses are `CLOCK_MONOTONIC`. The
difference between the two clocks moved 1.0 ms in a 20 s dry run (2026-12-12), so
`RecordingSource` interpolates it between the start and end readings.

## The AirPlay mirror in a take (`FIP_MIRROR=1`)

With `FIP_MIRROR=1`, `record.sh` also runs `fip/mirror_rec.py` (the venv's Python, on the
host, not in Frametop's container) until ft-hands has ended (at most SECONDS + 20 s). It
connects to `frame/airplay.sh`'s loopback port (`FIP_MIRROR_PORT`, 38790) as a second
client, as `fip.airplay` does, so it doesn't disturb a running `fip.live`; `record.sh`
refuses to start when nothing listens there. Every decoded frame is shrunk to `FIP_MIRROR_LONG` px on its long side (320) by
area averaging, made grey (luma) and appended to `mirror.bin` in the take's directory,
which is staged in /dev/shm and moved to disk with the rest (the writeback problem
above). The recorder is stopped by its own pid; on SIGINT it writes `mirror.json`
(frames, sizes seen, rate, MB/s, per-frame work).

`mirror.bin` (`fip/sources/mirror.py`): per frame a header (`t_ns` on CLOCK_MONOTONIC when
the frame reached the recorder, the GStreamer pts, a frame counter, stored and source
size) and the grey pixels. `RecordingSource.mirror_at(t_ns, latency_ns)` gives the newest
frame received by `t_ns + latency_ns` (iOS sends a new frame when the picture changes, so
that is what the screen showed: **unverified** for this phone); `mirror_nearest` the
closest.

`tools/mini_take.py` cuts chosen sets (and cameras) of a take into a small take of their
own, with the head poses and mirror frames near them, for moving a sample off the headset
(`--tar` streams it without leaving anything there).

**Size and cost** (2026-12-16, on the Frame, `fip/mirror_rec.py` against a
`videotestsrc ! gdppay ! tcpserversink` test stream on another port, not a phone):

| source stream (RGBA) | stored | MB/s | Frame CPU | work per frame, median / p99 |
|---|---|---|---|---|
| 888 x 1920, 60 fps | 60.1 fps, 148 x 320 | 2.85 | 0.61 core (5.3 s in 8.7 s) | 3.1 / 17 ms |
| 1320 x 2868, 30 fps | 30.0 fps, 147 x 320 | 1.42 | 0.91 core (7.9 s in 8.6 s) | 15 / 41 ms |

Against the 83 MB/s of the camera sets that is 2-3% more data. Most of the CPU is
receiving uncompressed RGBA over loopback (about 400 MB/s at 888 x 1920, 60 fps), which
UxPlay's sink in `frame/airplay.sh` sends; converting to grey in GStreamer before
shrinking cost 0.74 core (6.4 s in 8.7 s) at 888 x 1920, 60 fps, so the recorder shrinks first. What size
and rate the iPhone 17 Pro Max actually sends through UxPlay is **not measured** (no
phone was mirroring). Connecting to the real receiver (`fip-uxplay`, port 38790) worked:
one connection, 0 frames in 3 s, as nothing was mirrored. A 4 s `record.sh` take with
`FIP_MIRROR=1` from a temporary copy, against the 888 x 1920 test stream (headset not
worn, so ft-hands stopped at its timeout, exit 124): `mirror.bin`, `mirror.json` and
`mirror.log` landed on disk with the take, 1136 frames at 60.0 fps from 0.28 s after the
take's start until record.sh stopped the recorder 0.07 s before its end, nothing left in
/dev/shm or running.

### Timing: the mirror against the cameras

All three time bases are CLOCK_MONOTONIC on the headset: the sets' `t_ns` (ft-camd's
CLOCK_MONOTONIC_RAW capture stamps converted with meta.json's offsets), the head poses,
and the mirror's arrival times. The mirror frame the phone showed at a set's time arrived
later by the **mirror latency**: AirPlay's encode, network and decode, plus UxPlay's
buffering (its sink runs with `sync=true`, docs/measurements.md "Live path"). That latency
is not known and not assumed: `tools/mirror_labels.py` estimates it per take by shifting
the mirror against the cameras and keeping the shift where their content agrees best (a
take needs some scrolling or other motion for that). Any error in the cameras' own stamps
(the frames older than their stamps) is folded into the same estimate, which is the
quantity the labels need.

`fip.live --time-shift -14` is a different correction: it moves the head-pose lookup
against the camera stamps (docs/measurements.md, `tools/time_shift.py`) and does not
involve the mirror. `RecordingSource` applies no time shift; labels made from world poses
(tools/nn_labels.py) are interpolated and projected with the head pose at the set's own
time, as recorded.


## Labels from the mirror (`tools/mirror_labels.py`)

```sh
uv run python tools/mirror_labels.py REC --labels bench/labels-x/TAKE.jsonl --out out/mirror-TAKE [--sheets 8]
uv run python tools/mirror_labels.py REC --out out/mirror-TAKE      # poses from the lit-quad tracker
```

Per set with a pose, each side camera's view of the tracked rectangle is sampled on the
screen grid of the finger cut-out (224 x 96 cells, long side horizontal, column 0 at the
-x end, row 0 at +y: `fip.fingers` on branch `t3/finger-occlusion-overlay-mask`), and the
mirror frame the phone showed then is placed on the same grid as `fip.display` draws it
(`fip/mirror_match.py` has the details). From the take itself, on up to `--sample` sets:

1. the mirror latency, by the correlation of camera and mirror over -100..500 ms (5 ms,
   then 2 ms steps);
2. the picture's placement on the rectangle (centre along +x and +y, size, blur), as the
   detected outline is shorter than the display and not centred on it;
3. a monotone map from the mirror's light (grey linearised with gamma 2.2, since the
   optics blur light) to camera grey, from per-bin medians made monotone and refitted
   without the outliers. It is flat where the screen saturates.

Then for every view: the mirror is shifted (up to 2.5 mm) and blurred (per view: the
cameras' blur on the grid changes with distance and angle) to fit best, the exposure's
gain and offset are fitted, and a cell disagrees when the camera falls outside the
prediction's local range by more than 3 robust sigmas (at least 14 and at most 45 grey
levels), or when the prediction has texture there that the camera lacks (a smooth finger
over text). Disagreeing patches that reach the outline are **occluders**: a finger comes
in from off the screen. Small bright patches (saturated, or isolated) are **glare**.
Specks and unattached strips are **unknown**.

Output (`--out`), readable by `tools/finger_train.py`'s data loader (sibling branch):
`views.npz` with `img` (the camera on the grid) and `prob` (255 screen or glare, 0
occluder, 128 unknown, as `tools/finger_data.py`'s screen probability), plus `cls`,
`pred` and `mirror`; `meta.json` (per view: take, set, camera, the content agreement with
the pose and with it turned 180 degrees, gain, shift, blur; the views usable as
backgrounds; the estimates); empty `fingers.npz` / `fingers.json`; `sets.jsonl` (per set
agreement and its flip). About 0.5-0.7 s a set on jupiter.

**Content agreement** (`agree`: share of valid cells that agree; `ncc`: correlation of
camera and prediction) is computed for the pose and for it turned 180 degrees (the same
rectangle, the other end up). `sets.jsonl` has both, for telling the top and the front
and catching the live tracker's flips. It is only informative where the predicted screen
varies: a white page that saturates the cameras looks the same either way up.

### Validation on synthetic takes

No take has the mirror yet. `tools/mirror_synth.py` paints a known picture into real
recorded views at their labelled poses (18 sets cut with `tools/mini_take.py` from
twohands-light, dark-content and still-desk-type, labels from bench/labels-dark), with an
assumed camera response (the display's light linear in grey^2.2, white three times the
sensor's saturation, blurred by the optics before clipping), a gain per set of 0.85-1.15,
a scrolling light or dark picture sent at 60 fps while it moves, a known latency, the
display's top edge 1.5 mm beyond the outline's, 0-2 thumbs from a long side or the bottom
2-10 mm above the glass, and glare blobs in a quarter of the sets. The labels are the true
pose plus 1 mm / 0.3 degree noise. Every number below rests on these assumptions; none is
a measurement on a real mirror take (2026-12-16, `tools/mirror_labels.py --truth`):

| synthetic take | sets | latency true -> found (ms) | top edge error (mm) | IoU of occluders, median / p10 | precision / recall (cells) | thumbs missed | false views | glare cells marked occluder |
|---|---|---|---|---|---|---|---|---|
| light, 110 ms | 110 | 110 -> 111 | 0.5 | 0.914 / 0.834 | 0.967 / 0.933 | 0 of 142 | 5 of 78 | 0 of 2774 |
| dark, 180 ms | 110 | 180 -> 180 | 0.5 | 0.865 / 0.805 | 0.930 / 0.914 | 0 of 148 | 4 of 72 | 545 of 6237 |
| dark, 40 ms | 84 | 40 -> 46 | 0.5 | 0.893 / 0.816 | 0.937 / 0.944 | 0 of 110 | 2 of 58 | 463 of 3743 |
| dark, 300 ms | 84 | 300 -> 303 | 0.5 | 0.885 / 0.675 | 0.940 / 0.883 | 0 of 116 | 0 of 52 | 185 of 3531 |
| light, 250 ms (near phone) | 84 | 250 -> 253 | 0.5 | 0.951 / 0.927 | 0.989 / 0.959 | 0 of 124 | 0 of 44 | 2 of 5491 |

(false views: views without a thumb that got an occluder of at least 25 mm^2; IoU over
views whose thumbs cover at least that.) In dark mode glare next to a thumb tends to be
joined to it. **Flip separation** (correlation with the pose against the pose turned 180
degrees, sets whose prediction varies): dark 110 of 110 informative, the right way up
better in 110 (margin median 0.79, p10 0.66); light 18 of 110 informative (a saturated
white page shows the cameras little), right in 18 (margin median 0.13, p10 0.08); light
with the phone nearer 84 of 84, right in 84. On real takes these numbers are
**unverified** until the takes below exist.

Not covered by the synthetic takes: landscape (the picture's up is taken from the world's
up through the head pose, as `fip.display` does; **untested**), the real camera response
and blur, real glare, and real AirPlay timing jitter.

## Recording protocol: takes with the mirror

For tools/mirror_labels.py. Once per session on the Frame: `frame/airplay.sh` running (a
`fip-uxplay` container), avahi publishing enabled (it was on 2026-12-16), and on the
iPhone Control Centre -> Screen Mirroring -> "Steam Frame iPhone". Before each take, check
the mirror arrives: `mirror.json` of the previous take has `frames` > 0, or run a 3 s take.
Every take starts with 2 s of the phone held still and then a quick flick-scroll (the
latency estimate needs the picture to move), and keeps the phone's screen in view of both
side cameras. Tell the wearer each take's instructions before it starts (the
notifications don't reach the headset).

```sh
FIP_MIRROR=1 frame/record.sh mirror-light-type-1hand 30 "room lit, light mode, Notes, one hand, right thumb types"
```

| take | room and light | mode, app | hands | what to do (30 s) |
|---|---|---|---|---|
| mirror-light-type-1hand | room lights on | light, Notes | one hand holds, its thumb types | flick-scroll, then type a few lines, pause, type again |
| mirror-light-scroll-2hands | room lights on, a lamp or window behind the wearer (glare) | light, Safari article | two hands, portrait | scroll with fast flicks and stops, tap links; 5 s turned to landscape |
| mirror-dark-type-2hands | room lights on | dark, Messages | two thumbs typing | type with both thumbs, scroll the thread |
| mirror-dark-scroll-dim | room lights off or dim (screen and headset light only) | dark, Settings list | one hand | scroll up and down, open and close a page |
| mirror-other-hands | room lights on | light, Photos | a second person's hands hold and swipe (if someone is there) | swipe photos, pinch-zoom; the wearer's own hands out of view |
| mirror-desk-tap | room lights on, different spot or room | light then dark (switch in Control Centre mid-take) | phone on the desk, index finger taps | head moving slowly; tap, scroll, switch the mode |

Then, off the headset (cut a part with `tools/mini_take.py`, or run on GB10/the Frame
where the take is): poses from labels (`tools/nn_labels.py` or `tools/dark_labels.py`) or
the tracker, `tools/mirror_labels.py REC --labels ... --out ... --sheets 8`, and look at
the sheets before using the labels.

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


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

Mono camera timestamps are `CLOCK_MONOTONIC_RAW`; poses are `CLOCK_MONOTONIC`. The
difference between the two clocks moved 1.0 ms in a 20 s dry run (2026-12-12), so
`RecordingSource` interpolates it between the start and end readings.

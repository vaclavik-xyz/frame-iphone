# Collect: guided data sessions on the Frame

Approved approach (the user, 2026-12-13): **B**, a panel in the headset plus the phone.
Implementation by Gemini 4 Neon subagents.

## Why

The screen network and the benchmark (docs/network.md,
docs/superpowers/specs/2026-12-13-bench-design.md) need more and more varied recordings:
other rooms, light, angles, fingers over the screen, landscape, real apps. Today a take
needs the chat, `frame/record.sh` by hand and the flash page started by hand, and two takes
were lost because the wearer could not read the instructions. The user is willing to
record more data, about 5 minutes a session, or a targeted session whenever the benchmark
shows a weak case. The user also wants the hands (Frametop's hand tracking) in it.

## Goals

- One command on the Frame starts a session from a scenario file; the wearer does the rest
  in the headset with the phone in hand.
- A panel in the headset always shows: the step (n of m), its instruction (Czech, large),
  a countdown, a recording indicator.
- The phone is the input and the content: between steps it shows the instruction and a
  big "Start" (and "Opakovat", "Konec"); during a step it shows what the step needs
  (full white, the flash cycle, dark content, or nothing: the wearer's own apps).
- Each recording step is a normal take (`frame/record.sh` format), named after the
  session and step, plus a `session.json` with the scenario, the steps' times and the
  phone's content timeline.
- After the session: labels (`tools/nn_labels.py`, `--flash` for flash steps), the label
  check sheets (`tools/nn_check.py`) and an export (`tools/nn_export.py --quality 85`) run
  on the Frame by themselves, at idle priority, with a summary at the end.
- Scenarios are small JSON files; a new one for a weak case is a few lines.
- Hands: each take also gets the hands' tracking (palm and finger points over time) when
  it can be had without slowing the take (see Hands).

## Non-goals

- Gesture control (a pinch for "next"): later.
- Training on the Frame: training stays on the development machine (docs/network.md).
- Running at the same time as the live overlay (`fip.live`): the session refuses to start
  while it runs (camera ring and compositor load, docs/measurements.md).

## Anti-goals

- A take that starts without the wearer being ready, or whose instruction they can't see.
- Recording load that crashes the compositor: keep `FIP_RECORD_HZ=20` and the RAM staging
  of `record.sh` (two compositor crashes came with 83 MB/s recordings).
- Anything installed globally on the Frame; capabilities only as Frametop's installer
  already set them.

## Approaches considered

- A. Everything on the phone (the flash page as the UI): simplest, but the instruction is
  not visible during a take.
- **B. A panel in the headset plus the phone (chosen):** the instruction and countdown are
  always in view; the phone is a natural button and shows the step's content.
- C. Headset only, gestures: no touching the phone, but gestures are unreliable and the
  phone is in the hand anyway.

## Parts

1. **Session server** (`frame/collect/`, Python in the project venv): an HTTP server on the
   Frame's home-network address (like `frame/flash.sh`, default port 8765, which it
   replaces). Endpoints: the phone page; `GET /state` (step, phase, phone mode, countdown,
   seconds left); `POST /action` (`start`, `repeat`, `end`); `POST /phone-log` (the page's
   content changes with its own timestamps). The phone log is a coarse record (which mode
   and content when, to within about 0.1 s after a simple offset from the request round
   trip), for people and for splitting a take by content later; labels never depend on it
   (the integrator's call: per-set white/content is found from the images, as
   `nn_labels.py --flash` does). It walks the scenario: a step's phases are
   `ready` (waiting for Start), `countdown` (3 s), `recording` (runs `record.sh
   <session>-<step-id> <duration>` and waits for it), `review` (the take's result: sets
   recorded, or a failure such as `record.sh`'s "no end" when the headset wasn't worn; the
   buttons "Další" keeps it, "Opakovat" marks it discarded in `session.json` and records
   the step again, "Konec"), `done`; non-recording steps (instructions only) just wait for
   Start. A discarded take stays on disk; processing skips it (the integrator's call:
   nothing is deleted by the app).
2. **Phone page** (`frame/collect/web/`): polls `/state` (about 5 times a second); in
   `ready` shows the instruction and the buttons; in `countdown` the number; in
   `recording` the step's phone mode: `white`, `flash` (the current `frame/flash/` cycle:
   200 ms white, 300 ms random content), `flash-dark` (the same cycle with dark content
   only in the content phase: still labelled from the white phases), `free` (a note to
   switch to own apps; the page is left), `none`. There is no all-dark mode: nothing could
   label it (the integrator's call). Full screen when added to the home
   screen.
3. **Headset panel** (`fip/collect_panel.py`): an OpenVR overlay (as `fip.live` makes
   one, `fip.sharedtex`), about 0.6 m in front and slightly below the eyes, following the
   head with a lag so it doesn't hide the phone; drawn from `/state`: the step line, the
   instruction, the countdown or a red "REC" with the seconds left. Text with Czech
   diacritics (OpenCV's putText has none: Pillow in the project venv, or pre-rendered).
4. **After the session** (`frame/collect/process.py`): for every take of the session,
   labels, check sheets and export as above, `nice`/`ionice` idle; writes a summary (sets,
   anchors, interpolated, positive views per take) into `session.json` and prints it.
5. **Scenarios** (`frame/collect/scenarios/*.json`): `{"name", "steps": [{"id",
   "instruction", "phone": "white|flash|flash-dark|free|none", "seconds", "record": bool,
   "labels": "flash|tracker|none", "role": "train|bench|negative"}]}`. The role (the
   integrator's call) decides processing: `train` takes are labelled and exported for
   training; `bench` takes are labelled but never exported (the session prints the
   `bench/takes.json` entries to add); `negative` takes (no phone in view) are not labelled
   and are offered as benchmark negatives. `free` steps default to `labels: tracker`,
   `role: bench` (real content is what the benchmark should measure). A first `base.json`, about 5 minutes: flash in the
   hand moved around; flash with the thumb across the screen as if typing; flash in
   landscape; flash lying on the desk, picked up and put down; own apps in the hand
   (home screen, Settings, Safari, typing, scrolling); no phone in view (phone face down
   or behind the back, looking around the room: a negative take for the benchmark).

## Who tests what

The implementing agents have no access to the Frame or to someone wearing it: everything
is built and unit-tested on the development machine. The integrator then runs one session
on the Frame with the user (the panel, the phone page, `record.sh`, processing) and does
the hands check below on the Frame. Hands are an optional branch: nothing else waits for
them.

## Hands

`record.sh` runs Frametop's `ft-hands --record-only`, which records frames without tracking
("so it can run beside a tracking ft-hands", its `--help`, read 2026-12-13 on the Frame). Options for the integrator to check on the Frame, in order: a tracking `ft-hands` from a
recording afterwards (its `--ring` takes "ft-camd's, or ft-ringplay's": a replayed ring;
then hands are added offline in part 4, at no cost during the take); else a tracking
`ft-hands` beside the take, its published hands (`fip.hands.HandsReader`) logged by the
session, if CPU and the take's set rate allow (on the NPU if `ft-npud` is installed);
else hands are left out and the session says so. For the agents: the session server
gets an optional hands logger (a `HandsReader` polled during recording steps into the
take's `hands.jsonl`), off by default. The result is
`hands.jsonl` in the take: per frame time, per hand, the palm and the 21 points in the
world frame.

## Constraints

- The Frame: SteamOS, the project venv (`~/frame-iphone/.venv`), the host's python3 only
  for stdlib scripts; nothing global; Frametop's binaries used as `record.sh` uses them.
- The phone and the Frame on the same home Wi-Fi; the phone reaches the Frame's LAN address.
- Czech text in everything the wearer sees.
- Tests on the development machine without the Frame: the server's step machine, the
  scenario parsing, the panel's text layout as an image.

## Left to the builder

Polling vs server-sent events for the page, the panel's exact look and placement,
how `record.sh` is supervised (subprocess, its exit codes), file layout inside the parts.

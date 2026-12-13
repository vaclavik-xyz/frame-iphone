# Guided data collection on the Frame

`frame/collect.sh` runs a guided recording session on the Steam Frame: a headset overlay
panel shows the current step, Czech instructions and countdown, while the iPhone acts as
the Start / Další / Opakovat / Konec button and displays the step's screen content.

## Running a session

Make sure `fip.live` is not running (the server refuses to start while it is active) and
SteamVR is up, then start a session on the Frame:

```sh
frame/collect.sh frame/collect/scenarios/base.json
```

Options forwarded to `fip.collect.server`:

- `--port 8765` (default): HTTP port on the Frame's home-network IPv4 address (non-Tailscale).
- `--out ~/frame-iphone-sessions`: where `session.json` and `phone-log.jsonl` are written.
- `--hands`: poll Frametop's shared-memory hand output (`fip.hands.HandsReader`) into each
  take's `hands.jsonl` while recording (off by default).
- `--no-panel`: run without the OpenVR headset panel.
- `--fake-recorder`: dry-run without `frame/record.sh` (for testing on a development machine).

Open the printed `http://<frame-ip>:8765/` URL on the iPhone (same home Wi-Fi; add to the
home screen for full-screen display). Each recording step runs `FIP_RECORD_HZ=20
frame/record.sh <session>-<step-id> <seconds> "<instruction>"` and lands in
`~/frame-iphone-rec/`.

After each take, the server enters `review`:

- **Další** keeps the take and moves to the next step.
- **Opakovat** marks the take `discarded: true` in `session.json` (the files stay on disk,
  never deleted) and returns to `ready` for the same step.
- **Konec** ends the session.

If `record.sh` fails (non-zero exit, `ft-hands` non-zero, or `"no end after"` when the
headset wasn't worn), the step stays in `review` with `ok: false` and the error message.

## Scenarios

Scenarios live in `frame/collect/scenarios/*.json` (starting with `base.json`, ~5 minutes):

```json
{
  "name": "base",
  "steps": [
    {
      "id": "flash-hand",
      "instruction": "Czech text shown to the wearer",
      "phone": "flash",
      "seconds": 60,
      "record": true,
      "labels": "flash",
      "role": "train"
    }
  ]
}
```

Fields per step:

- `phone`: `white` | `flash` (200 ms white / 300 ms random content) | `flash-dark` (200 ms
  white / 300 ms dark content) | `free` (wearer switches to their own apps) | `none`.
- `record`: boolean (default `true`). Non-recording steps show the instruction and advance
  on **Další**.
- `labels`: `flash` (`nn_labels.py --flash`) | `tracker` (`nn_labels.py`) | `none` (skip).
  Defaults: `flash` for `flash`/`flash-dark`, `tracker` for `free`, `none` otherwise.
- `role`: `train` | `bench` | `negative`. Defaults: `bench` for `free`, `negative` for
  `phone: "none"` with `record: true`, `train` otherwise.

## Roles and post-session processing

After the session finishes, process it on the Frame at idle priority (`nice -n 19 ionice -c 3`):

```sh
.venv/bin/python -m fip.collect.process ~/frame-iphone-sessions/<session>/session.json
```

For every kept (`ok: true`, `discarded: false`) take:

- `train`: runs `tools/nn_labels.py` (with `--flash` for `labels: "flash"`), generates
  `<take>/check.jpg` (`tools/nn_check.py`), and exports JPEG quality 85 views to
  `~/fip-nn/<session>` (`tools/nn_export.py --quality 85`).
- `bench`: labels and generates `<take>/check.jpg`, never exported for training; printed as
  a `positive` entry for `bench/takes.json`.
- `negative`: skips labelling and export; printed as a `negative` entry for `bench/takes.json`.

Discarded and failed takes are always skipped. Per-take counts (`anchors`, `interpolated`,
`views`) are written back into `session.json` and printed at the end.

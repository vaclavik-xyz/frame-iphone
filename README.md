# frame-iphone

The real iPhone in your hand, shown inside SteamVR on the Valve Steam Frame. The headset's
own cameras track the phone in 6DoF. The phone's screen arrives over AirPlay and is drawn
as an overlay exactly over the physical phone. You touch the real glass, so there is no
input to forward.

> **Status: paused (December 2026).** Everything below runs end to end on a real Frame
> with a real iPhone 17 Pro Max, but it is **not good enough to use**. On a white screen
> it tracks reasonably. On a dark screen it often loses the phone or drifts. See
> [Where it stands](#where-it-stands) for the measured numbers and
> [What would help next](#what-would-help-next) for where to pick it up. It is
> published as a record of the approach, the tooling and the measurements.

<p align="center">
  <img src="docs/img/camera-view.jpg" width="49%" alt="A Frame side camera's view: the phone in hand, its screen outline found (green/magenta)">
  <img src="docs/img/test-card.jpg" width="23%" alt="Offline preview render of the 3D iPhone model with a mock screen">
</p>

*Left: one of the Frame's side tracking cameras (infrared, fisheye) with the phone's
screen found and posed in stereo. Right: an offline preview of the 3D phone model the
overlay can draw (`--model3d`), with a mock screen.*

## How it works

```
 Frame side cameras ──► screen detection ──► stereo pose ──► tracker ──► filter ──► OpenVR overlay
 (ft-camd ring)          (lit-quad detector    (both cameras  (identity,   (Kalman, or    (the AirPlay mirror
                          + neural nets)         at once)      Dynamic      ESKF fused     drawn at the
                                                               Island)      with phone     predicted pose)
                                                                            IMU)
 iPhone ── AirPlay ──► UxPlay (podman) ──► decoded frames ──────────────────────────────────┘
 iPhone ── FrameMotion app ── UDP 100 Hz IMU ──► fusion
```

1. **Cameras.** The two side tracking cameras (`og01a1bx`, IR, fisheye) are read through
   a camera-source interface (`fip/source.py`). Today the backend is Frametop's `ft-camd`
   ring, and recordings replay through the same interface. Each frame carries its
   timestamp, the factory calibration and the head pose at capture.
2. **Detection** (`fip/detect.py`, `fip/screen_net.py`, `fip/corner_net.py`). A lit screen shows as a bright quad, and a
   classic detector finds it with sub-pixel edges. Dark screens and partly covered ones
   need learnt models (run with OpenCV's DNN module): a small segmentation net finds the phone's region (`screen-*.onnx`)
   and a corner net places its four corners (`corners-*.onnx`).
3. **Pose** (`fip/pose.py`). The screen rectangle (known size, 158.4 x 72.9 mm) is fitted
   to both cameras at once. With only one camera it falls back to a mono pose.
4. **Tracker** (`fip/tracker.py`). It keeps the phone between frames, searches near the
   prediction, and uses the Dynamic Island (`fip/identity.py`) to know which end is up.
5. **Filter.** Either a camera-only Kalman filter (`fip/filter.py`), or an error-state
   Kalman filter that fuses the camera poses with the phone's own IMU (`fip/fusion.py`).
   The IMU streams at 100 Hz from the companion iOS app [FrameMotion](ios/FrameMotion).
   The drawn pose is then as fresh as the newest IMU sample instead of the 50-100 ms old
   camera result.
6. **Overlay** (`fip/live.py`). UxPlay (AirPlay receiver, run in podman by
   `frame/airplay.sh`) hands decoded frames over loopback. `fip.live` draws them as an
   OpenVR overlay at the predicted pose. Optionally a finger net (`--finger-cutout`) cuts
   the overlay where your thumb covers the glass, so the passthrough shows the real thumb.

### Training data without labelling by hand

<p align="center"><img src="docs/img/synthetic.jpg" width="90%" alt="Synthetic training views (with masks) next to real ones"></p>

*Synthetic views from `fip/synth` next to real ones: a ray-traced iPhone model held by
procedural hands, rendered through each camera's own fisheye model, with exact labels.*

- **Real recordings** come from guided sessions on the headset (`frame/collect.sh`,
  [docs/collect.md](docs/collect.md)). They are labelled by the classic detector where the
  screen is lit and by pseudo-labels elsewhere.
- **Synthetic views** cover what nothing labels for real: fingers over the glass, dark
  screens, the phone seen from the back. See [docs/network.md](docs/network.md).

<p align="center"><img src="docs/img/tracked-crops.jpg" width="90%" alt="Rectified crops of the tracked screen over a minute of thumb use"></p>

*What the tracker sees over a minute of use, rectified to the screen.*

<p align="center"><img src="docs/img/fingers.jpg" width="95%" alt="Finger net: camera crops, per-camera predictions, combined mask, final cut-out"></p>

*Finger cut-out: both cameras' views of the screen, the finger net's output per camera,
the combined mask and the hole drawn into the overlay.*

## Where it stands

Measured in the headset on 2026-12-17 and 2026-12-20. The details are in
[docs/imu.md](docs/imu.md), [docs/network.md](docs/network.md) and
[docs/measurements.md](docs/measurements.md).

| | white / lit screen | dark screen |
|---|---|---|
| phone not found (moving) | 0-2% of sets | 33-71% of sets |
| tracker rate on the Frame's CPU | 13-17 poses/s | ~10 poses/s |
| lying still | "floats a little", trembles less | trembles and floats |
| moving | "tracks fairly well" | sticks in place, sometimes turned round |

- **The IMU link is solid.** FrameMotion delivered 99.5 Hz with no packet loss and a 4-6 ms
  round trip. With fusion the drawn pose's lag against the camera fell from about 160 ms to
  about 0-20 ms in replay.
- **Still-phone jitter** dropped from 2.25 to 0.84 mm rms in replay once a still phone's
  camera poses were trusted less.
- **Open problem:** a still phone still floats 5-10 mm off where the camera sees it. The
  fusion causes this, not the camera. An optional zero-velocity update (`zupt_sigma`, with
  `still_scale=3`) cuts the median offset by about 44% in replay but does not remove it
  (docs/imu.md, "2026-12-20").
- **The finger cut-out shows the real thumb** through the hole in the headset
  (2026-12-16; its fit and lag weren't judged, docs/fingers.md).

### Why it is hard

- **A dark OLED screen is black glass to an IR camera.** It looks the same as a phone that
  is switched off, so dark mode has only the outline to go by.
- **The detection nets run on the Frame's CPU** at 50-110 ms a step, next to SteamVR's own
  tracking. That gives roughly 10-15 camera poses a second, which is too few for fast
  motion.
- **iOS allows little help from the phone side.** An app can't draw markers over other
  apps ([docs/plan.md](docs/plan.md)). Background IMU is limited too: FrameMotion keeps
  streaming while another app is in front through a location-mode workaround, but how
  reliably is unverified ([ios/FrameMotion/README.md](ios/FrameMotion/README.md)).

## What would help next

1. **Passive markers.** A few retroreflective squares on the case's front lip, with an
   asymmetric layout so the top is unambiguous. The headset's IR illumination should make
   them bright blobs whatever the screen shows. This is unverified: test it with any
   reflective sticker first. If it works, blob detection is far cheaper than the nets and
   independent of screen content. This is in principle how the Steam controllers are
   tracked.
2. **Inference off the CPU.** Running the nets on the Frame's GPU or NPU, or on smaller
   models, to get to 30 poses a second.
3. **The fusion's still-phone offset.** Use `tools/imu_replay.py` on the recorded live
   sessions, and look at the accelerometer bias, the device-to-screen lever arm and the
   frame convention.

## Running it

On the Frame (SteamOS, developer mode, ssh). Nothing is installed globally: the venv, the
builds and the recordings stay in the checkout.

```sh
rsync -a --exclude .git --exclude .venv ./ frame:frame-iphone/   # from a checkout
ssh frame
cd ~/frame-iphone
frame/setup.sh                 # once: .venv (numpy, OpenCV, pyopenvr), pose logger
frame/airplay.sh &             # the AirPlay receiver "Steam Frame iPhone" (needs avahi publishing, below)
frame/live.sh --test-pattern   # the overlay with a test card instead of the mirror
frame/live.sh \                # the setup used in the last live tests (dark-capable nets + IMU)
  --net models/screen-d2.onnx --corners models/corners-d1.onnx \
  --hybrid blob_corners=true --hybrid corners_when_unlit=true --no-lit --hold 0.8 \
  --time-shift -14 --imu
.venv/bin/python tools/imu_check.py   # is the phone's IMU arriving? (rate, loss, clock)
```

- **Frame side.** It needs Frametop's `ft-camd` for camera access. `ft-camd` runs as a
  transient user unit with the capabilities Frametop's installer gave it.
- **AirPlay needs avahi to publish.** SteamOS ships `/etc/avahi/avahi-daemon.conf` with
  `disable-publishing=yes` and `disable-user-service-publishing=yes`, and UxPlay then exits
  with "No DNS-SD Server found". `frame/airplay.sh` checks this and tells you what to
  change. It doesn't change that system file itself.
- **iPhone side.** Mirror to "Steam Frame iPhone" from Control Centre. For `--imu`, build
  FrameMotion with your own signing team ([ios/FrameMotion/README.md](ios/FrameMotion/README.md))
  and stream to "Steam Frame IMU".

The step-by-step headset test is in [docs/live-test.md](docs/live-test.md).

### Offline (any machine)

```sh
uv sync && uv run pytest                                  # ~300 tests
frame/record.sh NAME SECONDS                              # on the Frame: a recording (docs/recording.md)
python tools/replay.py REC... [--sheets K --out DIR]      # the tracker over recordings, with numbers
python tools/bench.py --set net=models/screen.onnx ...    # the overlay benchmark (docs/bench.md)
python tools/imu_replay.py POSES.jsonl IMU.bin            # a live session's poses + IMU through the filters
```

## Repository

| path | what |
|---|---|
| `fip/` | the tracker, detection, pose, filters, IMU fusion, live overlay, synthetic renderer (`fip/synth`) |
| `frame/` | scripts that run on the Frame: setup, live, AirPlay, recording, guided collection, the pose logger (C++) |
| `ios/FrameMotion/` | the iOS companion app that streams the phone's IMU (Swift, SwiftUI) |
| `tools/` | replay, benchmarks, training and evaluation of the nets, IMU calibration and replay |
| `models/` | the exported nets (ONNX) the live setup uses, with their training metadata (`.json`) |
| `bench/` | benchmark takes and labels |
| `docs/` | design notes and every measurement, dated (start with [plan](docs/plan.md), [detection](docs/detection.md), [network](docs/network.md), [imu](docs/imu.md)) |

Recordings and most trained weights are not in the repository: they are large, and the
recordings show a private home.

## Credits

Built on code and formats from [Frametop](https://github.com/DeeJanuz/frametop),
[MrDarkMoon/phone-screen](https://github.com/MrDarkMoon/phone-screen) and
[OpenVR](https://github.com/ValveSoftware/openvr), plus UxPlay for AirPlay. Details and
licences are in [THIRD_PARTY.md](THIRD_PARTY.md).

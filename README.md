# frame-iphone

The real iPhone in your hand, shown inside SteamVR on the Steam Frame: the headset
tracks the phone, and the AirPlay mirror of its screen is drawn exactly over the
physical phone. You touch the real glass, so input needs no forwarding.

Status: phase 1 (6DoF tracking of the phone screen from the headset cameras). Offline
tracking works on recordings; the live overlay runs but has not been tried with the
phone in hand yet. See [docs/plan.md](docs/plan.md), [docs/detection.md](docs/detection.md)
(design, results) and [docs/measurements.md](docs/measurements.md) (what was measured).

## How it works

1. The Frame's two side tracking cameras (through a camera source: Frametop's `ft-camd`
   today) see the lit screen as a bright quad. `fip/detect.py` finds quad candidates and
   their edges; `fip/pose.py` fits the screen's pose to both cameras at once.
2. `fip/tracker.py` keeps the phone: it searches near its prediction, makes stereo through
   one camera's whole view and the other's edges when the screen is broken up, and needs
   the Dynamic Island (`fip/identity.py`) to acquire a new pose and to know the top.
3. `fip/filter.py` smooths the world pose; `fip/live.py` draws the AirPlay mirror (UxPlay,
   `fip/airplay.py`) as an OpenVR overlay at the predicted pose.

## On the Frame

```sh
rsync -a --exclude .git --exclude .venv ./ frame:frame-iphone/   # from a checkout
ssh frame
cd ~/frame-iphone
frame/setup.sh                 # once: .venv (numpy, OpenCV, pyopenvr; sees system gi), pose logger
frame/airplay.sh &             # the AirPlay receiver (needs avahi publishing, see below)
frame/live.sh                  # the overlay; --no-mirror or --test-pattern for a test card
frame/live.sh --imu            # ... fused with the phone's IMU (FrameMotion app, docs/imu.md)
.venv/bin/python tools/imu_check.py   # is the phone's IMU arriving? (rate, loss, clock)
```

Everything stays in the checkout: the venv, the build, recordings (`~/frame-iphone-rec`).
`ft-camd` runs as a transient user unit with the capabilities Frametop's installer gave it.

**AirPlay needs avahi to publish.** On SteamOS 0.5.11 (build 20261201)
`/etc/avahi/avahi-daemon.conf` has `disable-publishing=yes` and
`disable-user-service-publishing=yes`, and UxPlay exits with "No DNS-SD Server found".
`frame/airplay.sh` checks this and says what to change (a system file; it doesn't change
it itself).

## Offline

```sh
uv sync && uv run pytest                 # tests, on any machine
frame/record.sh NAME SECONDS             # on the Frame: a recording (docs/recording.md)
python tools/replay.py REC... [--sheets K --out DIR]   # tracker over recordings, with numbers
python tools/crops.py REC... --out DIR   # rectified crops of what it tracked
```

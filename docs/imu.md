# The phone's IMU

The overlay drawn from the cameras alone lags the real phone and steps at the tracker's
rate. Steam's controllers feel solid because they fuse a fast IMU with optical fixes. This
does the same with the iPhone's own motion sensors: the FrameMotion app (`ios/FrameMotion/`)
streams CoreMotion over UDP, the Frame receives it (`fip/imu.py`) and fuses it with the
camera poses (`fip/fusion.py`).

## Why: what the live logs show

`tools/render_lag.py POSES.jsonl RENDER.jsonl` scores a live session's render ticks
against the tracker's own poses smoothed non-causally (so it sees what the filter and the
prediction add, not detection errors). The display time is tick + 20 ms (**unverified**).
Lag is the delay at which the drawn pose best matches the motion, over ticks where the
phone moved faster than 0.1 m/s. Measured 2026-12-16 on the logs in `~/frame-iphone-live`:

| run | tracker | capture to result, median / p90 | moving ticks | lag | error at lag 0 / at best lag | shake drawn / motion, median (p90 drawn) |
|---|---|---|---|---|---|---|
| t15 (47 min) | 30 Hz | 51 / 85 ms | 276 | **82 ms** | 12.5 / 4.3 mm | 0.07 / 0.05 mm (0.76) |
| t15, moving > 0.05 m/s | | | 626 | 86 ms | 9.8 / 3.5 mm | |
| t16 (34 s) | 30 Hz | 51 / 80 ms | 52 | 140 ms | 11.3 / 3.8 mm | 0.05 / 0.04 mm (0.37) |
| t16 (3 min, `--finger-cutout`) | **15 Hz** | 105 / 157 ms | 9 (too few) | | | 0.03 / 0.02 mm |
| t18 (2 min, `--finger-cutout --finger-every 3`) | 30 Hz | 82 / 124 ms | 2 (too few) | | | 0.03 / 0.02 mm |

So the hypothesis holds: at rest the drawn pose scatters about as little as the smoothed
motion itself (0.03-0.07 mm per tick), but in motion the overlay is drawn where the phone
was **80-140 ms earlier**, a 10-12 mm miss at ordinary hand speeds that the best
time-shift would cut to about 4 mm. The cause is the chain capture -> result (51 ms median
at 30 Hz, 82-105 ms with the finger cut-out, which also halved the rate in t16) -> the
Kalman filter's gated, capped extrapolation (`max_ahead` 50 ms, none at all while the
velocity is within 3 sigma of zero) -> 33 ms blend -> display. The p90 shake (0.4-0.8 mm,
10x the median) is the 30 Hz steps the blend does not fully hide. The phone moved slowly
for most of these sessions (speed p90 0.06-0.15 m/s, angular speed p90 54-79 deg/s from
the pose logs).

## Wire protocol v1 (the spec)

Both sides follow this exactly. `fip/imu_proto.py` is the only Python code that packs or
unpacks these bytes; `tests/data/imu_v1_vectors.json` holds golden packets (exact hex and
the decoded fields, edge cases included: 16 samples, flags set, seq 0xFFFFFFFF, a
non-ASCII name, a name cut at 32 bytes, and invalid packets that must be dropped). The
Python tests (`tests/test_imu_proto.py`) and the app's tests decode and re-encode the same
vectors. A protocol change bumps `version`, updates this section with a version note, the
vectors (`tests/data/make_imu_v1_vectors.py`) and both sides together.

- **Transport:** UDP. The Frame listens on port **38800**, all interfaces.
- **Discovery:** the Frame publishes the mDNS service **`_fipimu._udp`** on 38800 with the
  `avahi-publish` binary that SteamOS ships (through the system avahi daemon; no root, no
  install). The app also accepts a host typed in.
- **Header**, 12 bytes, all integers little-endian:

  | offset | field | type | |
  |---|---|---|---|
  | 0 | magic | 4 bytes | `FMIM` |
  | 4 | version | u8 | 1 |
  | 5 | type | u8 | 1 SAMPLES, 2 PING, 3 PONG, 4 HELLO |
  | 6 | count | u8 | samples in a SAMPLES packet (1..16); 0 on the other types, and ignored there |
  | 7 | flags | u8 | bit0: synthetic motion (SAMPLES, HELLO); other bits 0, ignored when read |
  | 8 | seq | u32 | one counter per sender over all its packets, +1 each, wraps to 0 |

- **SAMPLES** (type 1, phone -> Frame): header, then `count` samples of 60 bytes:
  `t` f64 (CMDeviceMotion.timestamp, seconds since phone boot), `rotationRate` x, y, z f32
  (rad/s, bias-corrected, device frame), `gravity` x, y, z f32 (g), `userAcceleration`
  x, y, z f32 (g), attitude quaternion x, y, z, w f32 (reference frame
  `xArbitraryCorrectedZVertical`).
- **PING** (type 2, Frame -> phone): header + `frame_t0` i64 (CLOCK_MONOTONIC ns), 20 bytes.
  About 10 a second while SAMPLES arrived in the last 2 s, to the source address and port
  of the latest SAMPLES: the phone receives on the socket it sends from.
- **PONG** (type 3, phone -> Frame, sent at once): header + `frame_t0` i64 echoed +
  `phone_rx` f64 + `phone_tx` f64 (both `ProcessInfo.systemUptime`, the clock of
  CMDeviceMotion.timestamp), 36 bytes.
- **HELLO** (type 4, phone -> Frame, once a second): header + `rate_hz` f32 (the requested
  motion rate) + `name` 32 bytes UTF-8, zero-padded, cut on a character boundary;
  48 bytes. The cut is decided by the first byte that does not fit: when byte 32 continues
  a character, the name ends before that character's first byte, otherwise all 32 bytes are
  kept. A reader strips trailing zero bytes and decodes with replacement.
- **Device frame:** CoreMotion's: x to the right of the screen, y up along the long side,
  z out of the screen.
- A packet with a bad magic, another version, an unknown type or a length that does not
  match its type and count is dropped silently.

Version history: v1 (2026-12-16), agreed between the Frame side and the app. Same day, no
version change: the name cut above was clarified (a character ending exactly at byte 32 is
kept; vector `hello_name_two_byte_ends_at_32`), as the Python encoder had dropped it.

**Compatibility, measured 2026-12-16.** The app's tests pass all golden vectors (its agent's
report: 11 valid, 8 invalid). Its Swift sender (synthetic motion, 100 Hz, built for macOS
from the app's sources because this Mac has no simulator runtime) streamed for 60 s to
`tools/imu_check.py` on the Frame over the tailnet: the sender sent 6660 packets (6001
SAMPLES, 60 HELLO, 599 PONG); the Frame received 6660, 0 lost, 0 duplicate, 0 bad, 599
pings answered, 100.0 Hz, largest gap 10 ms, |gravity| 1.000 g. The same through
`tools/fake_phone.py`: 3659 of 3659 packets, 100.0 Hz.

## The Frame side

| file | |
|---|---|
| `fip/imu_proto.py` | the wire protocol, the only packer/unpacker |
| `fip/imu.py` | `ImuReceiver` (UDP thread, pings, statistics), `fit_clock` (the clock sync), `ImuBuffer` (samples in Frame time), `RawLog`, the mDNS `Advertiser`, `python -m fip.imu record` |
| `fip/imu_frame.py` | the device, screen and world frames, gravity and acceleration conventions: the only place for them |
| `fip/fusion.py` | `ImuPoseFilter`, the error-state Kalman filter (below) |
| `fip/imu_calib.py` | time offset and convention checks against the cameras |
| `fip/sources/imu.py` | `ImuLog`: a recorded `imu.bin` read back, clock refitted over the whole log |
| `fip/imu_synth.py` | synthetic motion and IMU readings (fake phone, simulation) |
| `tools/imu_check.py` | live diagnostic |
| `tools/fake_phone.py` | the phone side in Python: synthetic motion or a replayed pose log |
| `tools/imu_sim.py` | camera-only against fused, on recorded motion |
| `tools/imu_calib.py` | time offset and conventions from a pose log and an IMU log |
| `tools/render_lag.py` | lag and shake of a live session's drawn overlay |

### Clock sync

The phone stamps samples with CoreMotion's clock (seconds since boot); the Frame works in
CLOCK_MONOTONIC. The receiver pings the phone about 10 times a second; each PONG is one
NTP-style reading: offset = mid(t1, t4) - mid(t2, t3), round trip = (t4 - t1) - (t3 - t2).
`fip.imu.fit_clock` keeps the reading with the shortest round trip of each 2 s bin (Wi-Fi
only ever adds delay), drops bins whose shortest round trip is more than max(1 ms, the
overall shortest) above the overall shortest, and fits a line (offset and drift) through
the rest once they span 10 s (drift clamped to ±500 ppm); before that, the median offset
and no drift. Live it uses the last 60 s; `ImuLog` uses the whole take. A reading is wrong
by at most half its round trip, and in fact by half the difference between the two
directions' delays, which no ping can see (tests: an uplink 6 ms slower puts the samples
3 ms late). That residual, and any difference between when CoreMotion stamps a sample and
when the cameras stamp a frame, is what `--imu-shift` corrects (Timing, below).

Measured 2026-12-16:

| path | rate | loss | shortest RTT | scatter of the kept readings | clock error against truth |
|---|---|---|---|---|---|
| jupiter loopback, fake_phone (2% packets dropped on purpose) | 97 Hz | 30 of 1216, all counted | 0.1 ms | <0.01 ms | under 0.1 ms after 5 s |
| Frame loopback, fake_phone (same) | 97 Hz | 46 of 1797 counted | 0.1 ms | 0.01 ms | max 0.07 ms after 5 s, 29 readings |
| jupiter -> Frame, tailnet via DERP relay, fake_phone | 100.0 Hz | 0 of 3659 | 32.7 ms | 0.52 ms | unknown (two machines); bounded by ±16 ms |
| jupiter -> Frame, same path, the app's Swift sender | 100.0 Hz | 0 of 6660 | 32.2 ms | 0.45 ms | unknown; bounded by ±16 ms |

The truth comparisons ran the fake phone on the same machine with a known offset and
drift (`fake_phone.py --clock-offset 1000 --clock-drift 20`, `imu_check.py --truth-offset
1000 --truth-drift 20`); the drift came out at -20.0 to -20.3 ppm. **Not measured:** the
phone on the Frame's Wi-Fi (no phone was available); the RTT there should be a few ms, not
33 ms, which tightens the bound accordingly.

The receiver used 0.83 s of CPU in 31 s on the Frame at 100 samples/s (about 3% of one of
its four cores; `/proc/PID/stat`, fake phone at 100 Hz, batches of 2).

### Discovery

The receiver runs `avahi-publish -s "Steam Frame IMU" _fipimu._udp PORT` (SteamOS ships it;
it talks to the running avahi daemon, which is also what UxPlay needs, docs/live-test.md
step 0) and stops it when it closes; on Linux the child is also told to die with its
parent (`PR_SET_PDEATHSIG`), as a killed receiver once left one running. Checked on the Frame
2026-12-16: `avahi-browse -rtp _fipimu._udp` listed the service on the `wlanap` and
`tailscale0` interfaces (and the app's Bonjour browser found `imu_check.py`'s advertisement
on this Mac, through `dns-sd`). Whether the phone sees it on the Frame's Wi-Fi is **not
measured**; the app also takes a typed host.

### Frames and conventions (`fip/imu_frame.py`)

- Device frame (CoreMotion): x right, y up along the long side (the Dynamic Island end),
  z out of the screen. Screen frame (`fip.pose`, the tracker's poses): +x along the long
  side towards the island, +y along the short side, +z out of the screen. So screen x =
  device y, screen y = -device x, screen z = device z (`SCREEN_FROM_DEVICE`).
- Gravity is the earth's pull in g, (0, 0, -1) face-up; the world is SteamVR's standing
  universe, +y up.
- User acceleration: the accelerometer reads -1 g on z face-up at rest (Apple's documented
  reading), i.e. minus the specific force, so the user acceleration (total minus gravity) is
  taken as minus the physical acceleration: a_world = -9.81 * R_world_device @ u.

All of this follows Apple's documentation and the tracker's code; **none of it is verified
on this phone yet.** `tools/imu_calib.py` measures each from a take (move the phone about
all three axes and back and forth for 20-30 s in view): the fitted screen_from_device and
its angle to the convention (near 0 if it holds, near 180 if device x and y are the other
way), gravity turned into the world against world down, and the slope of the cameras'
acceleration against the IMU's (about -1 if the sign holds). On synthetic data with known
answers it recovers a 12 ms offset within 3 ms, the frames within 2 degrees, a device frame
turned 180 degrees, and the sign (tests/test_imu_calib.py). If a check fails on the real
phone, change `fip/imu_frame.py` (or pass `--imu-filter acc_sign=1`) and nothing else.

### Fusion (`fip/fusion.py`)

An error-state Kalman filter with the same interface as the camera filters. Nominal state:
position and velocity (world), world_from_device rotation, gyro bias and accelerometer bias
(device frame); 15-dimensional error state.

- **Propagation** through every IMU sample, each held until the next: the rotation turns by
  the bias-corrected rotation rate, velocity and position follow the user acceleration
  turned into the world.
- **Correction** by each camera pose (rotation turned into world_from_device, position),
  with KalmanPoseFilter's anisotropic noise (in-plane 0.6 mm, depth 1.5 mm, tilt 1.5 deg,
  spin 0.5 deg; x2 for mono poses); it corrects all five parts.
- **Late poses**: a pose is ready 50-100 ms after its capture. The filter keeps its
  posterior at the last capture time (the anchor); a new pose is fused there after
  propagating through the IMU samples between the two capture times. The drawn pose is the
  anchor carried through every newer sample (the head), then extrapolated to the render time
  with the newest rotation rate, the velocity and the acceleration smoothed over 30 ms.
- **Smoothness**: the step each correction makes in the drawn pose is spread over `blend`
  (0.1 s), and so is the step when newly arrived samples move the head away from where the
  extrapolation had it (`head_blend`, 0.1 s): without the latter the drawn position jumped
  at every packet (simulation below).
- **Still phone**: when the IMU says the phone is (nearly) still, a camera pose is trusted
  less: its noise sigmas are multiplied by `still_scale` (8) when the rms rotation rate over
  the last `motion_s` (0.25 s) stays under `still_dps` (6 deg/s) and the user acceleration
  under `still_g` (0.03 g), by 1 from `move_dps` (40 deg/s) or `move_g` (0.15 g) up, and
  geometrically in between. The gyro then holds the rotation and the drawn pose averages
  many camera poses, while a moving phone follows the camera as before. Why and how much:
  the real phone, below.
- **Outliers**: a pose more than 45 degrees or 0.15 m from the prediction (a flipped
  identity, a misfit) is not fused; after 5 in a row the filter starts over from the camera.
  The biases survive a restart.
- **Fallback**: the camera-only filter (KalmanPoseFilter, `--filter-class`) always runs too.
  With no IMU sample for 0.15 s, or no camera pose for 0.5 s, the overlay draws the camera
  filter's pose; switching either way fades over 0.15 s.

Process noise defaults (`--imu-filter K=V`): gyro 0.002 rad/s/sqrt(Hz), gyro bias walk 2e-4,
acceleration 0.03 m/s^2/sqrt(Hz), its bias walk 0.001, initial acceleration bias 0.05 m/s^2.
They were tuned in the simulation below, whose IMU noise is an assumption (0.15 deg/s and
0.01 g per sample, biases 0.3 deg/s and 0.01 g), not this phone's.

### Timing

Three clocks meet: the cameras' stamps (ft-camd's CLOCK_MONOTONIC_RAW, converted; live
moves them by `--time-shift`, -14 ms in the sessions so far, to match the head poses), the
head poses (CLOCK_MONOTONIC) and the IMU (the phone's clock through the sync). The sync
leaves half the path asymmetry; CoreMotion's own timestamp may mark another point of a
sample's interval than the fusion assumes (it holds a sample from its time until the
next); and the camera stamps may differ from the true exposure time by whatever
`--time-shift` did not catch. Their sum is one residual offset between IMU and camera
times, which `--imu-shift MS` adds to the IMU times. `tools/imu_calib.py` measures it by
cross-correlating the angular speed |gyro| with the cameras' (independent of the frames).
On the real phone the replay favours 0 to -20 ms (The real phone, below); a dedicated
calibration take is still to do. In the simulation (t15, synth camera
poses, uplink symmetric) a deliberately wrong shift of 8 ms gave a moving error of
2.76 / 4.68 mm against 2.79 / 4.78 mm for the default run: no measurable harm on that
mostly slow motion, which says more about the motion than about the real phone.

## Simulation: camera-only against fused

`tools/imu_sim.py` replays real phone motion from live pose logs (the tracker's poses
smoothed non-causally, sigma 30 ms) with the logs' real capture and ready times, a
simulated IMU at 100 Hz (noise and bias as above, a phone clock 20 ppm off), batches of 2
samples, Wi-Fi delay 3 ms + exponential 4 ms with 1% of packets 50 ms late, 2% loss, the
uplink 2 ms slower (a 1 ms sync bias), and a clock synced through `fit_clock`. Render at
90 Hz; camera-only draws KalmanPoseFilter at tick + 30 ms (live's `--lead`), fused at tick +
20 ms; both are scored against the motion at tick + 20 ms (display delay, **unverified**).
`--camera synth` gives the camera poses KalmanPoseFilter's noise around the smooth motion;
`--camera real` uses the logs' raw poses (real noise, but the truth is made of them).
Corner error in mm (median / p90), lag in ms, shake = corner second difference per tick in
mm (median / p90). 2026-12-16, 20 stretches of 1-15 s each:

| log | camera poses | filter | error | moving error | lag | shake |
|---|---|---|---|---|---|---|
| t15 (mostly slow) | synth | camera-only | 1.80 / 3.13 | 4.88 / 15.35 | 116 | 0.017 / 0.83 |
| | | fused | 1.95 / 3.34 | **2.79 / 4.78** | **15** | 0.145 / **0.46** |
| t15 | real | camera-only | 0.77 / 2.30 | 4.86 / 15.93 | 120 | 0.022 / 0.32 |
| | | fused | 1.34 / 2.62 | **2.47 / 4.62** | **22** | 0.094 / 0.37 |
| t13, t14, t16 (more motion) | synth | camera-only | 2.98 / 9.66 | 4.30 / 13.78 | 117 | 0.026 / 1.06 |
| | | fused | **2.41 / 4.80** | **2.80 / 5.64** | **17** | 0.275 / **0.87** |
| t13, t14, t16 | real | camera-only | 2.57 / 9.97 | 4.06 / 13.90 | 116 | 0.023 / 0.90 |
| | | fused | **1.97 / 4.37** | **2.43 / 5.46** | **20** | 0.220 / **0.86** |

Variations on t15 (synth camera poses), fused: 50 Hz unbatched IMU: moving 3.35 / 5.36,
lag 20; a poor network (10% loss, 15 ms delay tail, uplink 8 ms slower, batches of 4):
moving 5.87 / 10.77, lag 19, overall 2.78 / 6.65 (camera-only 1.77 / 3.16): on a bad link
the IMU barely helps.

What it says: the IMU takes the overlay's lag from about 116 ms to 15-22 ms and cuts the
error in motion by 2-3x at the p90. At rest the camera-only filter is steadier tick to tick
(median shake 0.02 mm against 0.1-0.3 mm: it hardly moves at all, which is also why it
lags), while the fused overlay's worst steps are no larger than the camera's 30 Hz steps.
Whether the remaining 0.1-0.3 mm per tick is visible, and how a real hand and the real
IMU compare with this simulation, needs the headset. The simulated motion is the
tracker's own smoothed (anything faster than about 5 Hz is gone, and its residual wiggle is
partly tracker noise), so these numbers are a comparison of the two filters on plausible
motion, not a prediction of the live result.

## The real phone, 2026-12-17

FrameMotion on the iPhone 17 Pro Max (iOS 27.2.1), home Wi-Fi, the Frame 192.168.0.115.

**Link** (`tools/imu_check.py` on the Frame, phone lying still, 80 s): 99.5 Hz against the
99-100 Hz asked, 0 lost of 8312, largest gap 11 ms, shortest round trip 4.6-5.6 ms, clock
scatter 0.07-0.22 ms, drift settling to within +-1 ppm, |g| 1.000, |gyro| 0.0-0.2 deg/s.
The first start stopped sending after 238 samples (2.4 s) for an unknown reason (not
reproduced; the next start ran without a break). Background streaming (the phone locked)
was not separately confirmed.

**Live** (`fip.live --imu`, 100 s, dark app on the mirrored screen, phone hand-held and
moved about; logs replayed below): every camera pose was fused (1183 of 1266; the rest
when the IMU log had ended), none rejected. The wearer: "a bit better", but a phone held
still still wobbles in every direction, and less on a white screen.

The same session showed the tracker at **15 Hz with 108-130 ms from capture to result**
(30 Hz and 51 ms before). The IMU is not the cause: its receiving thread took 5% of a core,
and a 25 s run of the same command without `--imu` stepped in 26-27 ms while the mirror sent
few frames and 34-75 ms once it sent 25-30 a second (the app's statistics redraw the screen
continuously). The mirror's frames at full size cost the tracker the CPU.

**Replay** (`tools/imu_replay.py POSES IMU`): the session's real camera poses and real IMU
through the filters on live's clock (poses at their ready times, packets at their arrival
times, 90 Hz render ticks). No ground truth: "still" is where the IMU says the hand barely
moved (under 8 deg/s and 0.05 g, 26.9 s here) and scores the drawn corners' distance from
their own 0.5 s moving average (the wobble); "moving" compares with the camera poses
smoothed non-causally (sigma 70 ms; the tracker's noise partly stays in it).

| drawn by | still: wobble rms / p90 | moving: error median / p90 | lag |
|---|---|---|---|
| raw camera poses | 3.67 / 5.40 mm | | |
| camera only (KalmanPoseFilter) | 2.37 / 3.64 mm | 7.94 / 23.05 mm | 160 ms or more |
| fused, as live ran it (`still_scale=1`) | 2.25 / 3.55 mm | 6.60 / 15.44 mm | 20 ms |
| fused, camera sigmas x6.7 everywhere | 0.95 / 1.47 mm | 7.40 / 19.11 mm | 8 ms |
| **fused, `still_scale=8` (the default now)** | **0.84 / 1.29 mm** | 7.34 / 15.64 mm | 4 ms |

The same replay checks the conventions the docs above call unverified:

- **Accelerometer sign** holds: with `acc_sign=1` the moving error is 18.30 / 72.74 mm
  (against 7.40 / 19.11 with the default, at sigmas x6.7).
- **The accelerometer helps**: with `use_acc=0` the lag is 148 ms and the moving error
  9.81 / 31.29 mm.
- **Time offset**: `--imu-shift` -20 / 0 / +20 / +40 ms gave moving errors 7.37 / 7.40 /
  7.68 / 8.10 mm median: 0 or slightly negative. `tools/imu_calib.py` on this session said
  43 ms but with a correlation of only 0.35, and its frame fit (34 deg from the convention,
  51 pairs) disagrees with its own gravity check (2.9 deg): not enough deliberate motion in
  the take for it. The gravity check and the replay agree with the convention.

## The real phone in the headset, 2026-12-20

Live with `still_scale=8` and the mirror scaled to 1080 px (`--net screen-d2 --corners
corners-d1 --hybrid blob_corners=true --hybrid corners_when_unlit=true --no-lit --hold 0.8
--time-shift -14 --imu`), four steps: dark screen lying still, dark in hand still, dark
moving, white (all three). Logs on the Frame in `out/imu-live-1220-2235`.

What the wearer saw: lying still, the drawn phone "trembles a little and floats"; in hand,
the same but less trembling; dark and moving, the overlay was turned round at times and
stuck in place instead of following; white tracked "considerably better" in all three, still
floating a little when lying still.

What the logs say:

- **Tracker rate**: 9-17 poses a second (step median 49-112 ms; dark ~10/s, white 13-17/s).
  That is the d2 + d1 hybrid's known cost on the Frame's CPU (docs/network.md, step times
  72-108 ms on the bench), with the mirror updating at about 30 frames a second.
- **Dark and moving**: 33-71% of the sets found no phone (live's status lines, about 4 s
  each; the white-screen step: 0-2% per 30 s); 21 poses were
  rejected as outliers (one with the corners spreading 17 mm rms: a flipped pose).
- **The float is the fusion, not the camera**: over an 18 s lying-still stretch the raw
  stereo poses stay within about 2 mm while the drawn pose walks some 10 mm and keeps a
  5 mm offset (a one-off look at the logs). `tools/imu_replay.py` now
  measures it as **offset**: the drawn corners against the raw camera corners averaged over
  +-0.5 s, inside still stretches. On this session:

| fused, `--set` | offset median / p90 | wobble rms / p90 | moving median / p90 |
|---|---|---|---|
| camera only (reference) | 1.95 / 4.43 mm | | |
| default (`still_scale=8`) | 4.06 / 10.37 mm | 3.25 / 1.16 mm | 6.21 / 19.73 mm |
| `still_scale=1` | 3.01 / 7.81 mm | 3.86 / 3.35 mm | 5.58 / 18.00 mm |
| `still_scale=3` | 3.22 / 7.18 mm | 3.35 / 1.84 mm | 5.69 / 17.99 mm |
| `zupt_sigma=0.005`, no speed gate | 2.91 / 8.86 mm | 3.24 / 1.08 mm | 6.48 / 20.89 mm |
| `still_scale=3 zupt_sigma=0.005`, no speed gate | 2.31 / 6.95 mm | 3.19 / 1.11 mm | 5.86 / 18.65 mm |
| `zupt_sigma=0.005` (slope gate 5 mm/s, the default) | 2.74 / 8.91 mm | 3.21 / 1.12 mm | 6.18 / 19.68 mm |
| **`still_scale=3 zupt_sigma=0.005`** (slope gate) | **2.26 / 7.09 mm** | 3.22 / 1.30 mm | 5.62 / 17.99 mm |

(The wobble rms is above its p90 here: a few flipped poses dominate the mean.) The
zero-velocity update (`zupt_sigma`) with a lower `still_scale` cuts the median offset by
44% (4.06 to 2.26 mm) but the fused pose still sits further off than the camera's own. The
gate (`zupt_max_v`, `zupt_window`: the camera positions of the last second must fit a line
slower than 5 mm/s) is there because a steady slide without rotation looks still to the
IMU: in `tests/test_fusion.py` a 1 / 3 cm/s slide is drawn 10.4 / 31.6 mm off (median)
without it and 1.3 mm with it, as with the update off. A first gate on the camera filter's
instantaneous speed (under 0.01 m/s) passed too rarely at rest: that estimate is about as
noisy as a slow slide. It's not made the default, as one
session can't settle it. **Not resolved**: where the remaining offset comes from (a wrong
accelerometer bias estimate, the device-to-screen lever arm, or the frame convention).

## Using it

### First check with the real phone (seconds)

On the Frame (nothing else may listen on the port; not while `fip.live --imu` runs):

```sh
cd ~/frame-iphone && .venv/bin/python tools/imu_check.py          # Ctrl-C to stop
```

Start streaming in the app (Bonjour should show "Steam Frame IMU"; otherwise type the
Frame's Wi-Fi address). One line a second: the rate against the HELLO's requested rate,
loss, the largest gap, the clock (shortest round trip, drift, scatter), the samples' age on
arrival, and |gyro| (near 0 with the phone still), |g| (about 1.000) and |user
acceleration|. Then lock the phone or switch apps and watch whether the rate holds
(background streaming, the app's side).

### Live

```sh
frame/live.sh --imu [PORT] [--imu-shift MS] [--imu-log FILE] [--imu-filter K=V] ...
```

`--imu` (default port 38800) starts the receiver and the mDNS advertisement and draws the
fused pose; without IMU data the overlay is drawn as before (camera-only). Every 5 s the
status adds a line: the phone's address, rate, loss, largest gap, clock, which filter is
drawing (`fused`/`camera`), how many poses were fused, rejected and restarted. `--render-log`
lines get `src`. `--imu-log FILE` keeps every datagram for `tools/imu_calib.py FILE` with
the session's `--pose-log`.

### Recording (`FIP_IMU=1 frame/record.sh ...`)

`fip.imu record` runs next to the take as `fip/mirror_rec.py` does (host Python, same
staging in /dev/shm, stopped by its pid with SIGINT, which writes `imu.json`): `imu.bin`
(every datagram with its time) and `imu.json` (rate, loss, clock fit). About 7.6 KB/s at
100 Hz in batches of 3 (a 10 s test on the Frame: 76 kB). `RecordingSource(...).imu` is an
`ImuLog`. `record.sh` refuses to start when the port is taken. The recorder was run on the
Frame on its own (10 s, fake phone, 999 samples, 0 lost, read back by `ImuLog`); **a full
`record.sh` take with `FIP_IMU=1` has not been run** (it needs the headset worn and the
phone).

### Battery

Streaming in the background relies on the app's location background mode (the app's
README). Its battery cost is **not measured**.

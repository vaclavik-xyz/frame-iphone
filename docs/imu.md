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
  48 bytes. A reader strips trailing zero bytes and decodes with replacement.
- **Device frame:** CoreMotion's: x to the right of the screen, y up along the long side,
  z out of the screen.
- A packet with a bad magic, another version, an unknown type or a length that does not
  match its type and count is dropped silently.

Version history: v1 (2026-12-16), agreed between the Frame side and the app.

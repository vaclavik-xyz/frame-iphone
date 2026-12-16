# FrameMotion (iOS Companion App)

Minimal native iOS app (Swift + SwiftUI, iOS 18+) that streams `CMDeviceMotion` over UDP to the Steam Frame headset so the Frame can fuse fast phone IMU readings with its optical phone tracker.

## Wire protocol v1

The authoritative specification lives in [`../../docs/imu.md`](../../docs/imu.md) ("Wire protocol v1"). All packet encoding and decoding in the app lives in a single file: [`FrameMotion/WireProtocol.swift`](FrameMotion/WireProtocol.swift).

Summary:
- **Transport:** UDP to port `38800` on the Frame.
- **Discovery:** Bonjour `_fipimu._udp` (`NWBrowser`), plus a manual host/IP field stored in `UserDefaults`. A non-empty manual host always overrides Bonjour discovery.
- **Header (12 bytes, little-endian):** `magic` (`"FMIM"`, 4 B), `version` (`1`, u8), `type` (u8), `count` (u8), `flags` (u8; bit 0 = synthetic motion), `seq` (u32, single wrapping counter per sender across all outgoing packets).
- **Type 1 `SAMPLES` (phone → Frame):** header + `count` (`1..16`) × 60-byte samples: `t` (`f64`, seconds since boot), `rotationRate` xyz (`f32`, rad/s), `gravity` xyz (`f32`, g), `userAcceleration` xyz (`f32`, g), `attitude.quaternion` xyzw (`f32`, reference frame `.xArbitraryCorrectedZVertical`). Samples are sent immediately (`count = 1`) when the UDP socket is idle; catch-up batching (`count > 1`, up to 16) happens only while a send is already in flight.
- **Type 2 `PING` (Frame → phone, 20 bytes):** header + `frame_t0` (`i64`, Frame monotonic ns), sent to the phone's UDP source port.
- **Type 3 `PONG` (phone → Frame, 36 bytes):** sent immediately on the same `NWConnection` with header + echoed `frame_t0` (`i64`) + `phone_rx` (`f64`) + `phone_tx` (`f64`). Because the exchange is 2-way and Frame-initiated, full network RTT is measured on the Frame; the app displays its local PONG turnaround (`phone_tx - phone_rx`) in **Podrobnosti** and flags "Frame neodpovídá" if no PING arrives for over 2 seconds while streaming.
- **Type 4 `HELLO` (phone → Frame, 1 Hz, 48 bytes):** header + `rate_hz` (`f32`) + 32-byte UTF-8 device name (truncated on a Unicode scalar boundary and zero-padded).

### Clock timebase (`systemUptime` vs `CMDeviceMotion.timestamp`)

All phone-side clock reads go through `MotionClock.now()` ([`FrameMotion/MotionClock.swift`](FrameMotion/MotionClock.swift)), which reads `ProcessInfo.processInfo.systemUptime`.
- Per Apple's iOS 27.3 SDK headers, `CoreMotion/CMLogItem.h` defines `CMDeviceMotion.timestamp` as *"Mach absolute time at which the item is valid"*, and `Foundation/NSProcessInfo.h` defines `ProcessInfo.systemUptime` as system awake time since boot (Mach absolute time / `CLOCK_UPTIME_RAW`).
- Measured on macOS (Darwin host verification): `ProcessInfo.processInfo.systemUptime` matches `mach_absolute_time()` within `0.56 µs`.
- Direct live comparison of `CMDeviceMotion.timestamp` against `ProcessInfo.processInfo.systemUptime` on a physical iPhone is **unverified** until tested on device.

## Build and test

No CocoaPods or Swift Package Manager dependencies are used. All commands run from `ios/FrameMotion/`.

### Build for iOS device (unsigned)

```bash
cd ios/FrameMotion
xcodebuild -scheme FrameMotion \
  -destination 'generic/platform=iOS' \
  CODE_SIGNING_ALLOWED=NO \
  build
```

To override the placeholder bundle identifier (`xyz.vaclavik.framemotion`):

```bash
xcodebuild -scheme FrameMotion \
  -destination 'generic/platform=iOS' \
  CODE_SIGNING_ALLOWED=NO \
  PRODUCT_BUNDLE_IDENTIFIER=com.example.framemotion \
  build
```

### Build for iOS Simulator and unit tests

```bash
cd ios/FrameMotion
xcodebuild -scheme FrameMotion \
  -destination 'generic/platform=iOS Simulator' \
  build-for-testing
```

When an iOS Simulator runtime is installed (after `sudo xcodebuild -runFirstLaunch` and `xcodebuild -downloadPlatform iOS`), run the XCTest suite (which decodes and re-encodes the golden vectors copied from `tests/data/imu_v1_vectors.json`):

```bash
xcodebuild -scheme FrameMotion \
  -destination 'platform=iOS Simulator,name=iPhone 17 Pro Max' \
  test
```

### Headless / Simulator launch arguments

To drive the app without tapping in an iOS Simulator:

```bash
xcrun simctl launch booted xyz.vaclavik.framemotion \
  -autostart -host 127.0.0.1 -synthetic
```

Supported launch flags (and equivalent environment variables):
- `-autostart` (`FM_AUTOSTART=1`): starts streaming on launch.
- `-host <host>` (`FM_HOST`): sets the target host/IP for the session (without overwriting `UserDefaults`).
- `-port <uint16>` (`FM_PORT`): overrides the default UDP port `38800`.
- `-synthetic` (`FM_SYNTHETIC=1`): enables the 100 Hz synthetic motion generator (`flags` bit 0 set).
- `-preview-state <state>` (`FM_PREVIEW_STATE`): locks the UI into a deterministic state (`idle`, `searching`, `not_found`, `sending`, `background`, `unresponsive`, `denied_local_network`, `denied_motion`, `denied_location`, `synthetic`) for screenshot checks.
- `-details-open` (`FM_DETAILS_OPEN=1`): opens the **Podrobnosti** disclosure section on launch.

### Standalone Python receiver check

```bash
uv run --no-project python ios/FrameMotion/tools/recv_check.py --bind 127.0.0.1 --port 38800 --duration 5
```

It validates protocol v1 packets, sends 10 Hz PINGs to the sender's UDP port, and prints sample rate, packet rate, sequence-gap loss, and RTT percentiles.

## Sign and install with a free personal Apple Developer team

1. **Configure signing once:** open `ios/FrameMotion/FrameMotion.xcodeproj` in Xcode, select the `FrameMotion` target → **Signing & Capabilities**, choose your Personal Team, and pick a unique Bundle Identifier if `xyz.vaclavik.framemotion` is already taken. Alternatively, build from the command line:
   ```bash
   cd ios/FrameMotion
   xcodebuild -scheme FrameMotion \
     -destination 'generic/platform=iOS' \
     -allowProvisioningUpdates \
     -allowProvisioningDeviceRegistration \
     DEVELOPMENT_TEAM=<TEAM_ID> \
     PRODUCT_BUNDLE_IDENTIFIER=<your.bundle.id> \
     build
   ```
2. **Install on the iPhone:** press **Run** (⌘R) in Xcode with your iPhone connected, or install the built `.app` bundle via:
   ```bash
   xcrun devicectl device install app --device <UDID> <path/to/FrameMotion.app>
   ```
   (On a Mac where Xcode was recently upgraded, run `sudo xcodebuild -runFirstLaunch` first so `devicectl` and `simctl` do not block.)
3. **Trust the developer certificate on the iPhone:** open **Settings → General → VPN & Device Management**, select your Apple ID under Developer App, and tap **Trust**.
4. **Enable Developer Mode on the iPhone:** open **Settings → Privacy & Security → Developer Mode**, turn it on, and restart the iPhone when prompted.
5. **Re-sign every 7 days:** provisioning profiles issued to a free personal team expire after 7 days; re-run step 1–2 weekly to refresh the signature.

## Background behavior and limits

- **Personal-use workaround:** iOS does not offer a public background mode for high-rate CoreMotion streaming. FrameMotion enables `UIBackgroundModes = ["location"]` and runs `CLLocationManager` (`allowsBackgroundLocationUpdates = true`, `pausesLocationUpdatesAutomatically = false`, `desiredAccuracy = kCLLocationAccuracyThreeKilometers`, `distanceFilter = 1000`) while streaming so iOS keeps the process awake when you switch to other apps. This trick is strictly for personal sideloaded use (it would not pass App Store Review). Location readings are discarded immediately and never stored or sent.
- **Background location indicator:** per `CoreLocation/CLLocationManager.h`, `showsBackgroundLocationIndicator` defaults to `NO` and only affects apps with `Always` authorization (under `WhenInUse`, iOS always displays the blue status pill during continuous background location updates). FrameMotion sets `showsBackgroundLocationIndicator = true` so the blue pill remains visible even if `Always` is granted, making it obvious when background streaming is active.
- **Keep screen awake:** `UIApplication.shared.isIdleTimerDisabled` is set to `true` only while streaming **and** the app is in the foreground (`scenePhase == .active`). Leaving the app or stopping streaming immediately re-enables auto-lock.
- **Unverified on physical hardware:** actual CoreMotion hardware delivery rate (requested 200 Hz, expected ~100 Hz on iPhone), sustained background delivery duration across app switches, and battery draw of the coarse-location keepalive + 100 Hz Wi-Fi UDP stream are **unverified** until measured on the physical iPhone 17 Pro Max.

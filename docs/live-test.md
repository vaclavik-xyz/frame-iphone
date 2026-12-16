# Live test

What only a person wearing the headset can check, in order. Each step's instruction goes
to them in the chat right before it starts (notifications don't reach the headset,
docs/recording.md).

0. **Avahi** (done 2026-12-12; again after a SteamOS update resets it): in
   `/etc/avahi/avahi-daemon.conf` set `disable-publishing=no` and
   `disable-user-service-publishing=no`, then `sudo systemctl restart avahi-daemon`.
   Without it UxPlay can't announce itself (docs/measurements.md, "Live path").
1. **Placement with the test card** (`frame/live.sh --test-pattern --log FILE`): phone in
   hand, screen lit, home screen. The card (blue, yellow band at the top, red line across
   the middle) should cover the real screen, yellow band at the Dynamic Island end.
   Turn the phone, move it, tap it with the thumb. Note: offset, size, lag, flicker,
   loss.
2. **The mirror** (`frame/airplay.sh` then `frame/live.sh --log FILE`): on the iPhone,
   Control Centre → Screen Mirroring → "Steam Frame iPhone". Same moves; then a video in
   landscape.
3. **Fingers** (optional, docs/fingers.md "Live test"): the mirror with
   `--finger-cutout models/fingers-g2-w8.onnx`; does the real thumb show through the
   picture, on a white and on a dark-mode screen?
4. **The phone's IMU** (optional, docs/imu.md "Using it"): the FrameMotion app streaming;
   first `tools/imu_check.py` on the Frame (rate, loss, clock), then
   `frame/live.sh --imu --pose-log P --render-log R --imu-log I`: the same moves as step 1-2.
   Does the overlay keep up with fast turns, and does it shake at rest? Then
   `tools/imu_calib.py P I` for `--imu-shift` and the conventions.
5. **Timing** (`--log FILE`): phone lying still on the desk, screen lit; head turns left
   and right for 20 s. A still phone drawn wandering with the head means the frames'
   capture time and the head pose are out of step (camera delay, or ft-camd frames older
   than their stamps).

`--log` writes `t_ns,kind,x,y,z,island,step_ms,head_yaw,head_pitch,age_ms` per tracker
result (world frame, m; head angles in degrees at capture; age = capture to logged), one
line at a time.

First run 2026-12-13 (step 1 only, docs/measurements.md "Live test 1").
`--head-log FILE` records every head pose for `tools/time_shift.py`; `--time-shift MS`
moves the cameras' stamps; `--dump-lost DIR` keeps camera images from while the phone is
lost.

`--pose-log FILE` writes every tracker result (including unposed sets, with capture time,
ready time and 4x4 world pose) as JSON lines, and `--render-log FILE` writes every render
tick (shown flag, filter-predicted pose and the overlay matrix sent to SteamVR), both
line-buffered. `python tools/live_score.py POSES.jsonl RENDER.jsonl` scores those render
ticks against non-causally interpolated truth from the session's own posed results (the
same miss-rate and corner-error metrics as the offline benchmark; it sees latency,
prediction and filter, not detection errors).

Low load only: no recording runs during the live test (two compositor crashes came with
83 MB/s recordings, docs/measurements.md).

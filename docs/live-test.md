# First live test (pending)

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
3. **Timing** (`--log FILE`): phone lying still on the desk, screen lit; head turns left
   and right for 20 s. A still phone drawn wandering with the head means the frames'
   capture time and the head pose are out of step (camera delay, or ft-camd frames older
   than their stamps).

`--log` writes `t_ns,kind,x,y,z,island,step_ms` per tracker result (world frame, m).
Low load only: no recording runs during the live test (two compositor crashes came with
83 MB/s recordings, docs/measurements.md).

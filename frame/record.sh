#!/usr/bin/env bash
# Record one take on the Steam Frame: the tracking cameras' frame sets, the head pose log,
# the factory calibration and a meta.json.
#
# usage: frame/record.sh NAME SECONDS [NOTE...]
#   env: FIP_REC_ROOT (default ~/frame-iphone-rec), FIP_KEEP_CAMD=1 (leave our ft-camd running),
#        FIP_RECORD_HZ=N (at most N sets a second; unset: every set, about 83 MB/s at 30 sets/s),
#        FIP_DARK=1 (also the near-black exposures, twice the data; they showed nothing of
#        the phone in the 2026-12-12 survey, docs/measurements.md),
#        FIP_STAGE=0 (write straight to disk instead of staging the take in /dev/shm),
#        FIP_MIRROR=1 (also the AirPlay mirror from frame/airplay.sh, grey, FIP_MIRROR_LONG px
#        on the long side, default 320, as mirror.bin: fip/mirror_rec.py; FIP_MIRROR_PORT,
#        default 38790),
#        FIP_IMU=1 (also the phone's IMU from the FrameMotion app as imu.bin, every UDP datagram
#        with its time: fip/imu.py record, read by fip/sources/imu.py; FIP_IMU_PORT, default
#        38800, must be free: not while fip.live --imu runs)
#
# Staging: twice, recording at the full rate (about 83 MB/s) to disk ended with SteamVR's
# compositor killed by SIGXCPU about 20 s in, roughly when the dirty pages reached the
# kernel's background writeback threshold (docs/measurements.md). So by default the take is
# written to RAM (/dev/shm, no writeback) and moved to disk afterwards with direct I/O at
# idle priority, which leaves the page cache alone.
#
# Today the frames come from Frametop's ft-camd and ft-hands --record-only (the recording
# format is Frametop's FHSET01, read by fip/sources/recording.py). Nothing is installed:
# ft-camd runs as a transient user unit with the capabilities Frametop's installer already
# gave it, and stops after the take unless FIP_KEEP_CAMD=1.
#
# Recordings show your room and hands. They stay on the headset (mode 0700) unless moved.
set -euo pipefail

name=${1:?usage: record.sh NAME SECONDS [NOTE...]}
seconds=${2:?usage: record.sh NAME SECONDS [NOTE...]}
shift 2
note="$*"

here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
ft=${FRAMETOP:-$HOME/.local/share/frametop/releases/current}
inbox="$ft/scripts/in-box"
camd="$ft/hands/build/ft-camd"
hands="$ft/hands/build/ft-hands"
poselog="$here/poselog/build/fip-poselog"
ring=/run/user/$(id -u)/frametop-hands/cam-ring
root=${FIP_REC_ROOT:-$HOME/frame-iphone-rec}
final="$root/$(date +%Y%m%d-%H%M%S)-$name"
dir=$final
if [ "${FIP_STAGE:-1}" = 1 ]; then
  dir="/dev/shm/fip-rec-$(basename "$final")"
fi

die() { echo "record.sh: $*" >&2; exit 1; }
case "${FIP_RECORD_HZ:-}" in ''|*[!0-9]*|0) [ -z "${FIP_RECORD_HZ:-}" ] || die "FIP_RECORD_HZ must be a positive integer";; esac
[ -x "$poselog" ] || die "build the pose logger first: (cd $here/poselog && $inbox make)"
[ -x "$camd" ] && [ -x "$hands" ] || die "Frametop's ft-camd/ft-hands not found under $ft"
pgrep -x vrserver >/dev/null || die "SteamVR is not running"
mirror=${FIP_MIRROR:-0}
mport=${FIP_MIRROR_PORT:-38790}
if [ "$mirror" = 1 ]; then
  [ -x "$repo/.venv/bin/python" ] || die "FIP_MIRROR=1 needs the venv: run frame/setup.sh"
  ss -ltnH "sport = :$mport" | grep -q . || die "FIP_MIRROR=1: nothing listens on port $mport (start frame/airplay.sh)"
fi
imu=${FIP_IMU:-0}
iport=${FIP_IMU_PORT:-38800}
if [ "$imu" = 1 ]; then
  [ -x "$repo/.venv/bin/python" ] || die "FIP_IMU=1 needs the venv: run frame/setup.sh"
  ! ss -lunH "sport = :$iport" | grep -q . || die "FIP_IMU=1: UDP port $iport is taken (fip.live --imu? tools/imu_check.py?)"
fi

if [ "$dir" != "$final" ]; then
  # about 2.8 MB a set (5.6 with dark frames), at most 30 sets a second, plus 1 GB to spare
  per_set=$((${FIP_DARK:-0} == 1 ? 5600 : 2800))
  # the mirror: under 3 MB/s at 60 frames a second of 320 px grey (docs/recording.md)
  need_mb=$(( seconds * ${FIP_RECORD_HZ:-30} * per_set / 1000 + 1024 + (mirror == 1 ? seconds * 3 : 0) ))
  free_mb=$(df -m --output=avail /dev/shm | tail -1)
  [ "$free_mb" -gt "$need_mb" ] || die "/dev/shm has $free_mb MB free, the take needs about $need_mb MB (shorter take, lower FIP_RECORD_HZ, or FIP_STAGE=0)"
fi
mkdir -p "$root" && chmod 700 "$root"
mkdir -m 700 "$dir"
moved=0
move_to_disk() {   # the staged take to its place on disk: direct I/O, idle priority
  if [ "$dir" = "$final" ] || [ "$moved" = 1 ] || [ ! -d "$dir" ]; then return 0; fi
  moved=1
  mkdir -m 700 "$final"
  local f
  for f in "$dir"/*; do
    [ -e "$f" ] || continue
    case "$f" in
      *.bin) ionice -c3 nice -n 19 dd if="$f" of="$final/${f##*/}" bs=8M oflag=direct status=none &&
               [ "$(stat -c %s "$f")" = "$(stat -c %s "$final/${f##*/}")" ] && rm -f "$f" ;;
      *) cp -p "$f" "$final/" && rm -f "$f" ;;
    esac
  done
  rmdir "$dir" 2>/dev/null || echo "record.sh: some of the take stayed in $dir" >&2
}

# --- the camera broker: ours, unless Frametop's own is already running
camd_args=(--status 5)
[ "${FIP_DARK:-0}" = 1 ] && camd_args+=(--with-dark)
started_camd=0
if systemctl --user is-active -q frametop-camd.service; then
  camd_src="frametop-camd.service"
elif systemctl --user is-active -q fip-camd.service; then
  camd_src="fip-camd (already running: $(systemctl --user show -p ExecStart --value fip-camd.service | grep -o -- '--with-dark' || echo 'no dark frames'))"
else
  systemd-run --user --quiet --collect --unit=fip-camd \
    --description="frame-iphone: ft-camd for a recording" "$camd" "${camd_args[@]}"
  started_camd=1
  camd_src="fip-camd (ft-camd ${camd_args[*]})"
fi

# A signal to in-box doesn't reach the program in the container (they share process ids),
# so stop our programs by their own pids: the poselog by its output path, ft-hands by pidfile.
pidfile="$dir/ft-hands.pid"
stop_poselog() {
  local p
  for p in $(pgrep -x fip-poselog || true); do
    grep -qF "$dir/poses.jsonl" "/proc/$p/cmdline" 2>/dev/null && kill -INT "$p" 2>/dev/null || true
  done
  return 0
}
mpid=
stop_mirror() {   # by its own pid; it writes mirror.json on SIGINT
  if [ -n "$mpid" ]; then
    kill -INT "$mpid" 2>/dev/null || true
    wait "$mpid" 2>/dev/null || true
    mpid=
  fi
  return 0
}
ipid=
stop_imu() {   # by its own pid; it writes imu.json on SIGINT
  if [ -n "$ipid" ]; then
    kill -INT "$ipid" 2>/dev/null || true
    wait "$ipid" 2>/dev/null || true
    ipid=
  fi
  return 0
}
stop_all() {
  stop_poselog
  stop_mirror
  stop_imu
  [ -e "$pidfile" ] && "$ft/hands/ft-hands-stop" "$pidfile" >/dev/null 2>&1 || true
  if [ "$started_camd" = 1 ] && [ "${FIP_KEEP_CAMD:-0}" != 1 ]; then
    systemctl --user stop fip-camd.service 2>/dev/null || true
    started_camd=0
  fi
  return 0
}
on_exit() { stop_all; move_to_disk; }   # an interrupted take still lands on disk
trap on_exit EXIT
trap 'exit 130' INT TERM
for _ in $(seq 50); do [ -e "$ring" ] && break; sleep 0.2; done
[ -e "$ring" ] || die "no ring at $ring"

raw_minus_mono() {
  python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - time.clock_gettime_ns(time.CLOCK_MONOTONIC))'
}

cp /persist/xrservice.json /persist/device_config.json "$dir/"
off0=$(raw_minus_mono)
start_ns=$(python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))')

if [ "$mirror" = 1 ]; then
  # host python (not in-box): the same CLOCK_MONOTONIC as the poses and the camera sets.
  # Stopped (stop_mirror) once ft-hands ends, which can be up to SECONDS + 15 s; the cap is a backstop.
  (cd "$repo" && exec .venv/bin/python -m fip.mirror_rec "$dir/mirror.bin" --seconds $((seconds + 20)) \
     --port "$mport" --long "${FIP_MIRROR_LONG:-320}") 2>"$dir/mirror.log" &
  mpid=$!
fi
if [ "$imu" = 1 ]; then
  # host python: the datagrams' times on the same CLOCK_MONOTONIC as the poses and sets (a few
  # tens of kB/s, staged with the rest); stopped with the mirror, the cap is a backstop
  (cd "$repo" && exec .venv/bin/python -m fip.imu record "$dir/imu.bin" --seconds $((seconds + 20)) \
     --port "$iport") 2>"$dir/imu.log" &
  ipid=$!
fi
"$inbox" "$poselog" "$dir/poses.jsonl" --seconds $((seconds + 3)) 2>"$dir/poselog.log" &
plog=$!
sleep 0.5
hz_args=()
[ -n "${FIP_RECORD_HZ:-}" ] && hz_args=(--record-hz "$FIP_RECORD_HZ")
# --record-for counts the frames' time, so with no frames (headset not worn: the cameras idle)
# it would wait forever. Stop it through its pidfile.
"$inbox" "$hands" --record-only --record "$dir" --record-for "$seconds" "${hz_args[@]}" \
  --pidfile "$pidfile" >"$dir/ft-hands.log" 2>&1 &
rec=$!
deadline=$((SECONDS + seconds + 15))
while kill -0 "$rec" 2>/dev/null && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.5; done
timed_out=0
if kill -0 "$rec" 2>/dev/null; then
  timed_out=1
  echo "record.sh: no end after $((seconds + 15)) s (are the cameras running? is the headset worn?)" >&2
  "$ft/hands/ft-hands-stop" "$pidfile" || true
fi
set +e
wait "$rec"
rc=$?
set -e
[ "$timed_out" = 1 ] && rc=124
stop_poselog
wait "$plog" 2>/dev/null || true
stop_mirror
stop_imu
off1=$(raw_minus_mono)
end_ns=$(python3 -c 'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))')
journalctl --user -u fip-camd --no-pager -o cat --since "-$((seconds + 20))s" >"$dir/ft-camd.log" 2>/dev/null || true

stop_all

NAME="$name" NOTE="$note" SECONDS_="$seconds" OFF0="$off0" OFF1="$off1" START="$start_ns" END="$end_ns" \
HZ="${FIP_RECORD_HZ:-}" MIRROR="$mirror" IMU="$imu" CAMD="$camd_src" FTREL="$(readlink -f "$ft")" RC="$rc" python3 - "$dir/meta.json" <<'EOF'
import json, os, sys
e = os.environ
json.dump(dict(name=e['NAME'], note=e['NOTE'], seconds=float(e['SECONDS_']),
               start_mono_ns=int(e['START']), end_mono_ns=int(e['END']),
               raw_minus_mono_ns=int(e['OFF0']), raw_minus_mono_end_ns=int(e['OFF1']),
               camd=e['CAMD'], record_hz=int(e['HZ'] or 0), frametop_release=e['FTREL'], ft_hands_rc=int(e['RC']),
               mirror=e['MIRROR'] == '1', imu=e['IMU'] == '1'),
          open(sys.argv[1], 'w'), indent=1)
EOF
move_to_disk
size=$(du -sh "$final" | cut -f1)
echo "$final ($size, ft-hands exit $rc)"

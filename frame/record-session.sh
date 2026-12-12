#!/usr/bin/env bash
# Record a list of takes in a row, with cues for the person wearing the headset.
#
# usage: frame/record-session.sh TAKES_FILE [FIRST_TAKE_NUMBER]
#   TAKES_FILE: one take per line, "name|seconds|instruction" (# comments allowed).
#
# Before each take: a notification with the instruction, a chime, 6 s to get ready
# (a tick each second for the last 3), then the shutter sound when recording starts and
# a "complete" sound when it ends. ft-camd stays up between takes and stops at the end.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
takes=${1:?usage: record-session.sh TAKES_FILE [FIRST]}
first=${2:-1}
snd=/usr/share/sounds/freedesktop/stereo
play() { paplay "$snd/$1.oga" 2>/dev/null & }
say() { echo "$*"; notify-send -t 8000 "frame-iphone" "$*" 2>/dev/null || true; }

cleanup() { systemctl --user stop fip-camd.service 2>/dev/null || true; }
trap cleanup EXIT

n=0
while IFS='|' read -r name secs text; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  n=$((n + 1))
  [ "$n" -lt "$first" ] && continue
  say "Take $n ($name, ${secs} s): $text"
  play dialog-information
  sleep 3
  for _ in 1 2 3; do play audio-volume-change; sleep 1; done
  play camera-shutter
  FIP_KEEP_CAMD=1 "$here/record.sh" "$(printf '%02d' "$n")-$name" "$secs" "$text"
  play complete
  sleep 2
done <"$takes"
say "Session done."

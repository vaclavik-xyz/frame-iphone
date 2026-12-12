#!/usr/bin/env bash
# Run frame-iphone live on the Frame: ft-camd (if no camera broker runs), then fip.live.
# Start frame/airplay.sh separately for the mirror, or pass --no-mirror for a test card.
#
# usage: frame/live.sh [fip.live options]
# Stops ft-camd again on exit if it started it. Needs frame/setup.sh once.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
ft=${FRAMETOP:-$HOME/.local/share/frametop/releases/current}
py="$repo/.venv/bin/python"
[ -x "$py" ] || { echo "live.sh: run frame/setup.sh first" >&2; exit 1; }
pgrep -x vrserver >/dev/null || { echo "live.sh: SteamVR is not running" >&2; exit 1; }
started=0
if ! systemctl --user is-active -q frametop-camd.service && ! systemctl --user is-active -q fip-camd.service; then
  systemd-run --user --quiet --collect --unit=fip-camd \
    --description="frame-iphone: ft-camd for live tracking" "$ft/hands/build/ft-camd" --status 30
  started=1
fi
cleanup() { [ "$started" = 1 ] && systemctl --user stop fip-camd.service 2>/dev/null; return 0; }
trap cleanup EXIT
cd "$repo"
"$py" -m fip.live "$@"

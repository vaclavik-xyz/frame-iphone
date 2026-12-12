#!/usr/bin/env bash
# AirPlay receiver for frame-iphone: UxPlay 1.71 in its podman image (the same one
# ~/Applications/airplay-frame.sh runs), with its video going to frame-iphone instead of a
# window: decoded RGBA frames, GDP-framed, on loopback TCP (fip/airplay.py reads them).
#
# usage: frame/airplay.sh [--port 38790] [--name "Steam Frame iPhone"] [--audio]
#
# Needs avahi to publish UxPlay's service: on SteamOS 0.5.11 (build 20261201)
# /etc/avahi/avahi-daemon.conf has disable-publishing=yes and
# disable-user-service-publishing=yes, and UxPlay then exits with "No DNS-SD Server found"
# (measured 2026-12-12; docs/measurements.md). This script checks and says so; changing
# that file is a system change it doesn't make.
set -euo pipefail
port=38790
name="Steam Frame iPhone"
audio=(-as 0)
while [ $# -gt 0 ]; do
  case "$1" in
    --port) port=$2; shift 2 ;;
    --name) name=$2; shift 2 ;;
    --audio) audio=(-as pulsesink); shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
img=localhost/uxplay-frame:latest
podman image exists "$img" || { echo "airplay.sh: image $img missing" >&2; exit 1; }
if grep -Eq '^\s*disable-(user-service-)?publishing\s*=\s*yes' /etc/avahi/avahi-daemon.conf; then
  echo "airplay.sh: avahi publishing is disabled in /etc/avahi/avahi-daemon.conf; UxPlay can't" >&2
  echo "  announce itself. Set disable-publishing=no and disable-user-service-publishing=no" >&2
  echo "  there (sudo), then: sudo systemctl restart avahi-daemon" >&2
  exit 1
fi
podman rm -f fip-uxplay >/dev/null 2>&1 || true
exec podman run --rm --name fip-uxplay \
  --network=host --userns=keep-id \
  -v /run/dbus:/run/dbus \
  -v /run/avahi-daemon:/run/avahi-daemon \
  -v /run/user/"$(id -u)":/run/user/"$(id -u)" \
  -e PULSE_SERVER="unix:/run/user/$(id -u)/pulse/native" \
  -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/.cache \
  "$img" uxplay -n "$name" -nh "${audio[@]}" \
  -vs "videoconvert ! video/x-raw,format=RGBA ! gdppay ! tcpserversink host=127.0.0.1 port=$port recover-policy=latest"

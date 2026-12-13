#!/usr/bin/env bash
# Serve frame/flash/ (the white / content flashing page for detector training takes,
# docs/network.md) on the Frame's home-network address, for the iPhone on the same Wi-Fi.
# The host's python3, nothing installed; Ctrl-C (or kill) stops it.
#
# usage: frame/flash.sh [PORT]   (default 8765)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
port=${1:-8765}
ip=$(ip -4 -o addr show scope global | awk '$2 !~ /^tailscale/ {split($4, a, "/"); print a[1]; exit}')
[ -n "$ip" ] || { echo "flash.sh: no home-network address" >&2; exit 1; }
echo "open http://$ip:$port/ on the iPhone"
exec python3 -m http.server "$port" --bind "$ip" --directory "$here/flash"

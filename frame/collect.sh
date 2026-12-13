#!/usr/bin/env bash
# Run a guided data-collection session on the Frame (fip.collect.server).
#
# usage: frame/collect.sh SCENARIO [fip.collect.server options]
# Needs frame/setup.sh once.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
py="$repo/.venv/bin/python"
[ -x "$py" ] || { echo "collect.sh: run frame/setup.sh first" >&2; exit 1; }
cd "$repo"
exec "$py" -m fip.collect.server "$@"

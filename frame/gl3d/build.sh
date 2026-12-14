#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O2 -Wall -Wextra -shared -fPIC fip3d.c -o libfip3d.so -lEGL -lGLESv2 -lgbm -lm
ls -lh libfip3d.so

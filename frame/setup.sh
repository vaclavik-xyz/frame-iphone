#!/usr/bin/env bash
# One-time setup on the Frame, all inside this checkout (nothing system-wide):
#  - .venv: a Python venv that also sees the system's GStreamer bindings (gi), with numpy,
#    OpenCV and pyopenvr; pyopenvr is pointed at SteamVR's own libopenvr_api.so
#  - frame/poselog/build/fip-poselog, built in Frametop's container
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
cd "$repo"
[ -d .venv ] || python3 -m venv --system-site-packages .venv
.venv/bin/pip install -q "numpy>=2" "opencv-python-headless>=4.10" "pillow>=10" openvr
lib=$(.venv/bin/python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("openvr").origin))')
ln -sf /usr/lib/libopenvr_api.so "$lib/libopenvr_api_64.so"
.venv/bin/python -c 'import numpy, cv2, openvr, gi; print("venv ok")'
ft=${FRAMETOP:-$HOME/.local/share/frametop/releases/current}
(cd frame/poselog && "$ft/scripts/in-box" make)

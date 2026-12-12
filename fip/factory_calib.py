"""Tracking-camera calibration from the Steam Frame's factory files.

``/persist/xrservice.json`` (Valve's calibration, loaded by XRService) holds per camera
Kannala-Brandt intrinsics ("kb": fx fy cx cy k1..k4) and a pose in the slam_right
("Cam0") frame: ``plus_x``/``plus_z`` are the camera axes and ``position`` its origin, mm.
``/persist/device_config.json`` gives Cam0's pose in the CAD frame (``cv.cad_from_cal``,
metres) and the head's pose in CAD (``head``). CAD is +X head-left, +Y up, +Z forward.

The composition follows Frametop's ``hands/tools/calib.py`` (MIT, Copyright (c) 2026
DeeJanuz); see THIRD_PARTY.md. A recording keeps copies of both files, so offline runs
use the calibration of the headset that recorded.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .camera import Camera

XRSERVICE_JSON = '/persist/xrservice.json'
DEVICE_JSON = '/persist/device_config.json'


def _pose(d, scale=1.0) -> np.ndarray:
    x = np.asarray(d['plus_x'], float)
    z = np.asarray(d['plus_z'], float)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    T[:3, 3] = np.asarray(d['position'], float) * scale
    return T


def device_path(path: str) -> str:
    """Inside Frametop's container the host's / is at /run/host."""
    if not os.access(path, os.R_OK) and os.access('/run/host' + path, os.R_OK):
        return '/run/host' + path
    return path


def load(xrservice: str = XRSERVICE_JSON, device: str = DEVICE_JSON) -> dict[str, Camera]:
    """{calibration name: Camera}, posed in the head frame."""
    with open(device_path(xrservice)) as f:
        rig = json.load(f)
    with open(device_path(device)) as f:
        dev = json.load(f)
    cad_from_cam0 = _pose(dev['cv']['cad_from_cal'])
    head_from_cad = np.linalg.inv(_pose(dev['head']))
    cams = {}
    for c in rig['cameras']:
        kb = next(i for i in c['intrinsics'] if i['cameraModel'] == 'kb')
        cam0_from_cam = _pose(c['extrinsics'], 1e-3)
        cams[c['sourceCamera']] = Camera(
            c['sourceCamera'], int(c['width']), int(c['height']),
            kb['fx'], kb['fy'], kb['cx'], kb['cy'], [kb['k1'], kb['k2'], kb['k3'], kb['k4']],
            head_from_cad @ cad_from_cam0 @ cam0_from_cam)
    return cams


def load_dir(d: str) -> dict[str, Camera]:
    """The copies a recording keeps: DIR/xrservice.json and DIR/device_config.json."""
    return load(os.path.join(d, 'xrservice.json'), os.path.join(d, 'device_config.json'))

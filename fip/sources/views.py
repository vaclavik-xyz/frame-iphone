"""A recording's side-camera views as JPEG files (tools/views_export.py), read back as a
source with the same calibration and head poses: for pseudo-labelling and training off
the headset without copying the raw recording (2.4 GB a take over a slow link).

Directory: ``views.jsonl`` (one line per set: ``{"i", "t_ns", "frames": {cam: {"file",
"t_ns", "head": 4x4 rows | null}}}``), ``img/``, and the calibration files
(``xrservice.json``, ``device_config.json``).
"""
from __future__ import annotations

import json
import os
from typing import Optional

import cv2
import numpy as np

from .. import factory_calib
from ..source import CameraFrame, FrameSet


def is_views_dir(d: str) -> bool:
    return os.path.exists(os.path.join(d, 'views.jsonl'))


class ViewsSource:
    def __init__(self, d: str):
        self.dir = d
        self._cams = factory_calib.load_dir(d)
        with open(os.path.join(d, 'views.jsonl')) as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.rows.sort(key=lambda r: r['i'])
        self.by_i = {r['i']: k for k, r in enumerate(self.rows)}

    def cameras(self):
        return self._cams

    def __len__(self) -> int:
        """Set indices run 0..max i (exports of every n-th set leave holes: read() of a
        missing index gives an empty set)."""
        return (self.rows[-1]['i'] + 1) if self.rows else 0

    def read(self, i: int) -> FrameSet:
        k = self.by_i.get(i)
        if k is None:
            return FrameSet(0, {})
        r = self.rows[k]
        frames = {}
        for cid, fr in r['frames'].items():
            img = cv2.imread(os.path.join(self.dir, fr['file']), cv2.IMREAD_GRAYSCALE)
            cam = self._cams.get(cid)
            if img is None or cam is None:
                continue
            head: Optional[np.ndarray] = None if fr.get('head') is None else np.array(fr['head'], float)
            frames[cid] = CameraFrame(cid, img, int(fr['t_ns']), cam, head, False, {})
        return FrameSet(int(r['t_ns']), frames)

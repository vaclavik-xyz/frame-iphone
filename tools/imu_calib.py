#!/usr/bin/env python3
"""Check the phone IMU's conventions against the cameras and measure its time offset.

Takes tracked poses (`fip.live --pose-log`, or labels with `t_ns` and `world`) and the IMU
log of the same time (`fip.live --imu-log`, or a take's `imu.bin` from FIP_IMU=1), and
prints fip.imu_calib.calibrate's report as JSON:

- `imu_shift_ms`: pass it to `fip.live --imu-shift` (time_corr: how well |gyro| matched);
- `frames_angle_deg`: how far the fitted screen_from_device is from fip/imu_frame.py's
  convention (near 0 when it holds; near 180 means the device x/y are the other way);
- `gravity_angle_deg`: CoreMotion's gravity turned into the world against world down;
- `acc_slope`: about -1 when the user acceleration's sign is as fip/imu_frame.py assumes.

Move the phone for it: turn it about all three axes and shake it back and forth a few
times, in view of the cameras, for 20-30 s.

usage: python tools/imu_calib.py POSES.jsonl IMU.bin [--start S] [--end S]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip.imu_calib import calibrate  # noqa: E402
from fip.sources.imu import ImuLog  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('poses')
    ap.add_argument('imu')
    ap.add_argument('--start', type=float, help='seconds from the IMU log start')
    ap.add_argument('--end', type=float, help='seconds from the IMU log start')
    a = ap.parse_args(argv)
    log = ImuLog(a.imu)
    if log.fit is None or len(log) < 100:
        raise SystemExit('%s: no clock fit or too few samples: %s' % (a.imu, log.summary()))
    imu_t = log.t_ns / 1e9
    t0 = imu_t[0]
    lo = t0 + (a.start or 0.0)
    hi = t0 + a.end if a.end is not None else imu_t[-1]
    rows = []
    for line in open(a.poses):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get('world') is not None and lo <= r['t_ns'] / 1e9 <= hi:
            rows.append(r)
    rows.sort(key=lambda r: r['t_ns'])
    if len(rows) < 100:
        raise SystemExit('only %d posed results inside the IMU log' % len(rows))
    cam_t = np.array([r['t_ns'] / 1e9 for r in rows])
    Ms = [np.asarray(r['world'], float) for r in rows]
    keep = (imu_t >= cam_t[0] - 1) & (imu_t <= cam_t[-1] + 1)
    rep = calibrate(cam_t, Ms, imu_t[keep], log.rows[keep])
    rep['imu'] = log.summary()
    rep['poses'] = len(rows)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()

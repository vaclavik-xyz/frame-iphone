#!/usr/bin/env python3
"""Is the phone's IMU reaching the Frame? A live check in seconds (docs/imu.md).

Listens on the IMU port (38800; stop `fip.live --imu` first, only one process can listen),
publishes ``_fipimu._udp`` for the app's discovery, pings the phone, and prints once a
second: sample rate, packet loss, the largest gap between samples, the clock fit (offset,
drift, shortest round trip, how far the readings scatter), the samples' age when they
arrive, and the gyro, gravity and user-acceleration magnitudes (|gravity| should be about
1 g, |gyro| near 0 with the phone still). With ``--truth-offset``/``--truth-drift`` (the
values given to tools/fake_phone.py on the same machine) it also prints the clock fit's
error against the truth.

usage: python tools/imu_check.py [--port 38800] [--seconds 0 (forever)] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fip import imu_proto as P  # noqa: E402
from fip.imu import ImuReceiver, now_ns  # noqa: E402


def truth_error_ms(rx: ImuReceiver, offset_s: float, drift_ppm: float):
    """The clock fit's error now (ms): Frame time it gives for the phone's 'now' minus the true one."""
    fit = rx.buffer.fit
    if fit is None:
        return None
    f = now_ns() / 1e9
    phone = (f - offset_s) * (1 + drift_ppm * 1e-6)
    return (fit.to_frame_ns(phone) / 1e9 - f) * 1000


def line(s: dict, err) -> str:
    if not s['samples']:
        return 'waiting for the phone on port %d ...' % s['port']
    c = s.get('clock') or {}
    arr = s.get('arrival_ms') or {}
    hello = s.get('hello') or {}
    return ('%-21s %s%5s Hz (asked %s)  loss %5.2f%% (%d of %d)  gap max %5s ms  '
            'clock off %+.4f s drift %+5.1f ppm rtt %5s ms scatter %4s ms  arrive %s/%s ms  '
            'gyro %5.1f dps  |g| %.3f  |ua| %.3f g%s'
            % (s['peer'], 'SYNTH ' if s['synthetic'] else '',
               '-' if s['rate_hz'] is None else '%.1f' % s['rate_hz'], hello.get('rate_hz', '?'),
               100 * (s['loss'] or 0), s['lost'], s['packets'] + s['lost'],
               '-' if s['max_gap_ms'] is None else '%.0f' % s['max_gap_ms'],
               c.get('offset_s', float('nan')), c.get('drift_ppm', float('nan')),
               '-' if not c else '%.1f' % c['min_rtt_ms'], '-' if not c else '%.2f' % c['resid_ms'],
               '-' if not arr else '%.1f' % arr['median'], '-' if not arr else '%.1f' % arr['p90'],
               s.get('gyro_dps', 0), s.get('gravity_g', 0), s.get('user_acc_g', 0),
               '' if err is None else '  sync error %+.2f ms' % err))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', type=int, default=P.PORT)
    ap.add_argument('--seconds', type=float, default=0.0, help='stop after this long (0: never)')
    ap.add_argument('--no-advertise', action='store_true')
    ap.add_argument('--truth-offset', type=float, help="tools/fake_phone.py's --clock-offset")
    ap.add_argument('--truth-drift', type=float, default=0.0, help="tools/fake_phone.py's --clock-drift")
    ap.add_argument('--json', help='write the last stats here at the end')
    a = ap.parse_args(argv)
    rx = ImuReceiver(a.port, advertise=not a.no_advertise).start()
    if rx.adv is not None:
        print('advertised %s on %d via %s' % (P.SERVICE, rx.port, rx.adv.how or 'nothing (no avahi-publish/dns-sd)'),
              file=sys.stderr)
    t0 = time.monotonic()
    errs = []
    s = {}
    # stop cleanly on SIGINT and SIGTERM: started in the background from a script, SIGINT is
    # ignored unless a handler is set here (bash does that to background jobs)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            if stop.wait(1.0):
                break
            s = rx.stats()
            s['port'] = rx.port
            err = None if a.truth_offset is None else truth_error_ms(rx, a.truth_offset, a.truth_drift)
            if err is not None:
                errs.append(err)
            print(line(s, err), flush=True)
    finally:
        rx.close()
    if a.json:
        s['sync_error_ms'] = errs
        with open(a.json, 'w') as f:
            json.dump(s, f, indent=1)


if __name__ == '__main__':
    main()

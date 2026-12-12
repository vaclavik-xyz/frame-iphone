import json
import time

import numpy as np

from fip import factory_calib
from fip.sources.ftcamd import CAM, HDR, SLOT, FtCamdSource
from test_sources import make_cam

NSLOTS = 4


def write_ring(path, cams, frames):
    """cams: [(node, w, h, flags)]; frames: {cam index: (n, capture_raw_ns, image, seq or None)}."""
    slot_bytes = [((SLOT.size + w * h) + 63) // 64 * 64 for _, w, h, _ in cams]
    off = 64 + 8 * CAM.size
    offs = []
    for sb in slot_bytes:
        offs.append(off)
        off += NSLOTS * sb
    buf = bytearray(off)
    now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    HDR.pack_into(buf, 0, b'FHRING01', 1, 1344, len(cams), 0, off, 4242, now)
    for i, (node, w, h, flags) in enumerate(cams):
        n, cap, img, seq = frames.get(i, (0, 0, None, None))
        CAM.pack_into(buf, 64 + i * CAM.size, b'og01a1b 4-0060', b'slug', node, 0, w, h, w, NSLOTS,
                      offs[i], slot_bytes[i], n, n, 0, flags, 0.0)
        if n:
            so = offs[i] + (n % NSLOTS) * slot_bytes[i]
            SLOT.pack_into(buf, so, 2 * n + 2 if seq is None else seq, n, cap, cap, cap, n, 10.0)
            buf[so + SLOT.size: so + SLOT.size + w * h] = img.tobytes()
    with open(path, 'wb') as f:
        f.write(buf)


def test_ring_source_pairs_side_cameras(tmp_path):
    cams = {'slam_left': make_cam('slam_left'), 'slam_right': make_cam('slam_right')}
    rng = np.random.default_rng(1)
    a, b, d = (rng.integers(0, 255, (48, 64), dtype=np.uint8) for _ in range(3))
    raw_off = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    t = 5_000_000_000
    write_ring(tmp_path / 'ring', [(13, 64, 48, 0), (9, 64, 48, 0), (13, 64, 48, 1)],
               {0: (7, t + raw_off, a, None), 1: (3, t + 2_000_000 + raw_off, b, None),
                2: (5, t + raw_off, d, None)})
    src = FtCamdSource(cams=cams, path=str(tmp_path / 'ring'), nodes={13: 'slam_left', 9: 'slam_right'})
    fs = next(src.sets())
    assert set(fs.frames) == {'slam_left', 'slam_right', 'slam_left_dk'}
    np.testing.assert_array_equal(fs.frames['slam_left'].image, a)
    np.testing.assert_array_equal(fs.frames['slam_right'].image, b)
    assert fs.frames['slam_left_dk'].dark
    assert abs(fs.frames['slam_left'].t_ns - t) < 1_000_000      # RAW -> MONOTONIC
    assert fs.frames['slam_left'].meta['frame'] == 7


def test_ring_source_skips_torn_slot(tmp_path):
    cams = {'slam_left': make_cam('slam_left')}
    img = np.zeros((48, 64), np.uint8)
    write_ring(tmp_path / 'ring', [(13, 64, 48, 0)], {0: (7, 1, img, 15)})   # being written: seq odd
    src = FtCamdSource(cams=cams, path=str(tmp_path / 'ring'), nodes={13: 'slam_left'})
    assert src._read(src.ring[0]) is None


def test_factory_calib_composition(tmp_path):
    # Cam0 at the CAD origin; the head 0.1 m forward (+Z in CAD) and turned 180 deg about Y,
    # so CAD +Z (forward) becomes head -z and CAD +X (head-left) becomes head -x.
    dev = {'cv': {'cad_from_cal': {'plus_x': [1, 0, 0], 'plus_z': [0, 0, 1], 'position': [0, 0, 0]}},
           'head': {'plus_x': [-1, 0, 0], 'plus_z': [0, 0, -1], 'position': [0, 0, 0.1]}}
    kb = {'cameraModel': 'kb', 'fx': 300, 'fy': 300, 'cx': 320, 'cy': 240, 'k1': 0, 'k2': 0, 'k3': 0, 'k4': 0}
    rig = {'cameras': [
        {'sourceCamera': 'slam_right', 'width': 640, 'height': 480, 'intrinsics': [kb],
         'extrinsics': {'plus_x': [1, 0, 0], 'plus_z': [0, 0, 1], 'position': [0, 0, 0]}},
        {'sourceCamera': 'slam_left', 'width': 640, 'height': 480, 'intrinsics': [kb],
         'extrinsics': {'plus_x': [1, 0, 0], 'plus_z': [0, 0, 1], 'position': [60, 0, 0]}},   # mm
    ]}
    (tmp_path / 'xrservice.json').write_text(json.dumps(rig))
    (tmp_path / 'device_config.json').write_text(json.dumps(dev))
    cams = factory_calib.load_dir(str(tmp_path))
    r, l = cams['slam_right'], cams['slam_left']
    np.testing.assert_allclose(r.origin, [0, 0, 0.1], atol=1e-12)
    np.testing.assert_allclose(l.origin, [-0.06, 0, 0.1], atol=1e-12)   # 60 mm head-left = -x
    np.testing.assert_allclose(r.R[:, 2], [0, 0, -1], atol=1e-12)       # looks forward


def test_ring_source_ends_when_the_heartbeat_stops(tmp_path):
    import struct
    cams = {'slam_left': make_cam('slam_left')}
    img = np.zeros((48, 64), np.uint8)
    write_ring(tmp_path / 'ring', [(13, 64, 48, 0)], {0: (7, 1, img, None)})
    with open(tmp_path / 'ring', 'r+b') as f:            # heartbeat 0: ft-camd exited
        f.seek(40)
        f.write(struct.pack('<Q', 0))
    src = FtCamdSource(cams=cams, path=str(tmp_path / 'ring'), nodes={13: 'slam_left'})
    t = time.monotonic()
    assert list(src.sets(stale_s=0.3)) == []
    assert time.monotonic() - t < 2.0

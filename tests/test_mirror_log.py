import json
import os

import numpy as np

from fip.sources.mirror import HDR, MirrorLog, pack
from fip.sources.recording import RecordingSource, pack_set
from test_sources import make_cam


def write_log(path, times, size=(20, 9)):
    with open(path, 'wb') as f:
        for k, t in enumerate(times):
            f.write(pack(t, t - 5, k + 1, np.full(size, k % 256, np.uint8), (size[1] * 4, size[0] * 4)))


def test_roundtrip_and_lookup(tmp_path):
    p = str(tmp_path / 'mirror.bin')
    write_log(p, [100, 200, 300])
    m = MirrorLog(p)
    assert len(m) == 3 and m.wh[0] == (9, 20) and m.src_wh[0] == (36, 80)
    assert list(m.t) == [100, 200, 300] and list(m.pts) == [95, 195, 295]
    assert m.image(1).shape == (20, 9) and m.image(1)[0, 0] == 1
    # at: the newest frame received at or before t (what the screen showed then)
    assert m.at(99) is None
    assert m.at(200)[0] == 200 and m.at(299)[0] == 200
    assert m.at(10_000, max_age_ns=1000) is None
    # a still picture sends no frames: by default the last one stays shown however old
    assert m.at(300 + 5_000_000_000)[0] == 300
    # nearest: closest in time
    assert m.nearest(240)[0] == 200 and m.nearest(260)[0] == 300 and m.nearest(0)[0] == 100


def test_truncated_last_record_is_dropped(tmp_path):
    p = str(tmp_path / 'mirror.bin')
    write_log(p, [100, 200])
    with open(p, 'ab') as f:
        f.write(pack(300, -1, 3, np.zeros((20, 9), np.uint8), (36, 80))[:HDR.size + 50])
    assert len(MirrorLog(p)) == 2


def make_recording(d, n=4, with_mirror=True):
    cam = make_cam('slam_left')
    with open(os.path.join(d, 'sets.bin'), 'wb') as f:
        for k in range(n):
            f.write(pack_set([('slam_left', np.full((cam.height, cam.width), k, np.uint8), 1_000 + k * 100, 0)]))
    with open(os.path.join(d, 'meta.json'), 'w') as f:
        json.dump({'raw_minus_mono_ns': 0}, f)
    if with_mirror:
        write_log(os.path.join(d, 'mirror.bin'), [1_050, 1_150, 1_250, 1_350])
    return {'slam_left': cam}


def test_recording_source_mirror(tmp_path):
    cams = make_recording(str(tmp_path))
    src = RecordingSource(str(tmp_path), cams=cams)
    fs = src.read(2)
    assert fs.t_ns == 1_200
    assert src.mirror_at(fs.t_ns)[0] == 1_150                  # shown at the set's time
    assert src.mirror_at(fs.t_ns, latency_ns=60)[0] == 1_250   # arrives 60 ns later
    assert src.mirror_nearest(fs.t_ns + 40)[0] == 1_250
    assert src.mirror_at(fs.t_ns + 10_000_000_000)[0] == 1_350           # still screen: last frame
    assert src.mirror_at(fs.t_ns + 10_000_000_000, max_age_ns=1_000) is None
    d2 = tmp_path / 'nomirror'
    d2.mkdir()
    src2 = RecordingSource(str(d2), cams=make_recording(str(d2), with_mirror=False))
    assert src2.mirror is None and src2.mirror_at(1_200) is None

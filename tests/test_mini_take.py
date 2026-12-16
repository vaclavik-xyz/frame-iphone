import json
import os
import subprocess
import sys

import numpy as np

from fip.sources.recording import RecordingSource, pack_set
from test_mirror_log import make_recording, write_log
from test_sources import make_cam

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(rec, out, *args, check=True):
    return subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'mini_take.py'), str(rec), str(out), *args],
                          check=check, capture_output=True, text=True)


def test_mini_take_cuts_sets_and_mirror(tmp_path):
    rec = tmp_path / 'rec'
    rec.mkdir()
    make_recording(str(rec))
    with open(rec / 'labels.jsonl', 'w') as f:
        for k in range(4):
            f.write(json.dumps({'i': k, 't_ns': 1_000 + k * 100}) + '\n')
    out = tmp_path / 'mini'
    run(rec, out, '--sets', '1,3', '--labels', str(rec / 'labels.jsonl'), '--pose-margin', '0.00000006',
        '--mirror-after', '0')
    src = RecordingSource(str(out), cams={'slam_left': make_cam('slam_left')})
    assert len(src) == 2
    assert src.read(0).frames['slam_left'].image[0, 0] == 1
    assert src.read(1).frames['slam_left'].image[0, 0] == 3
    # mirror frames within 60 ns of a kept set: 1050, 1150 (set 1 at 1100) and 1250, 1350 (set 3 at 1300)
    assert list(src.mirror.t) == [1_050, 1_150, 1_250, 1_350]
    with open(out / 'labels.jsonl') as f:
        labs = [json.loads(line) for line in f]
    assert [(r['i'], r['orig_i']) for r in labs] == [(0, 1), (1, 3)]


def test_a_set_without_the_cameras_is_left_out(tmp_path):
    rec = tmp_path / 'rec'
    rec.mkdir()
    cams = make_recording(str(rec), n=3)
    cam = cams['slam_left']
    with open(rec / 'sets.bin', 'ab') as f:              # set 3 has only another camera
        f.write(pack_set([('upper_left', np.zeros((cam.height, cam.width), np.uint8), 1_300, 0)]))
    out = tmp_path / 'mini'
    r = run(rec, out, '--sets', '0,3,2', '--cams', 'slam_left')
    assert 'left out' in r.stderr
    src = RecordingSource(str(out), cams=cams)
    assert len(src) == 2 and src.read(1).frames['slam_left'].image[0, 0] == 2
    with open(out / 'meta.json') as f:
        assert json.load(f)['mini_sets'] == [0, 2]
    assert run(rec, tmp_path / 'none', '--sets', '3', '--cams', 'slam_left', check=False).returncode != 0


def test_the_frame_shown_before_the_window_is_kept(tmp_path):
    rec = tmp_path / 'rec'
    rec.mkdir()
    make_recording(str(rec), with_mirror=False)        # sets at 1000..1300 ns
    write_log(str(rec / 'mirror.bin'), [10, 500, 1_250, 9_000])
    out = tmp_path / 'mini'
    run(rec, out, '--sets', '2', '--pose-margin', '0.0000001', '--mirror-after', '0.0000001')
    # the set at 1200: the window 1100..1300 holds 1250; 500 was on the screen before it
    assert list(RecordingSource(str(out), cams={'slam_left': make_cam('slam_left')}).mirror.t) == [500, 1_250]

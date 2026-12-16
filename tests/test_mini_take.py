import json
import os
import subprocess
import sys

from fip.sources.recording import RecordingSource
from test_mirror_log import make_recording
from test_sources import make_cam

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_mini_take_cuts_sets_and_mirror(tmp_path):
    rec = tmp_path / 'rec'
    rec.mkdir()
    make_recording(str(rec))
    with open(rec / 'labels.jsonl', 'w') as f:
        for k in range(4):
            f.write(json.dumps({'i': k, 't_ns': 1_000 + k * 100}) + '\n')
    out = tmp_path / 'mini'
    subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'mini_take.py'), str(rec), str(out), '--sets', '1,3',
                    '--labels', str(rec / 'labels.jsonl'), '--pose-margin', '0.00000006'], check=True,
                   capture_output=True)
    src = RecordingSource(str(out), cams={'slam_left': make_cam('slam_left')})
    assert len(src) == 2
    assert src.read(0).frames['slam_left'].image[0, 0] == 1
    assert src.read(1).frames['slam_left'].image[0, 0] == 3
    # mirror frames within 60 ns of a kept set: 1050, 1150 (set 1 at 1100) and 1250, 1350 (set 3 at 1300)
    assert list(src.mirror.t) == [1_050, 1_150, 1_250, 1_350]
    with open(out / 'labels.jsonl') as f:
        labs = [json.loads(line) for line in f]
    assert [(r['i'], r['orig_i']) for r in labs] == [(0, 1), (1, 3)]

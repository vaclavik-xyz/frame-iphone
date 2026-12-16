"""Cut a few sets out of a recording into a small recording of its own, for moving a sample
off the headset without copying the whole take (2.4 GB) over a slow link.

Writes a recording directory that fip.sources.recording reads: the chosen sets (only the
chosen cameras) as sets.bin, the head poses within --pose-margin of each set, meta.json,
the calibration files and mirror.bin (the AirPlay frames, fip.sources.mirror) from
--pose-margin before to --mirror-after after each set, and the newest one before that,
when the take has one. With --labels (tools/nn_labels.py
format) the chosen sets' label lines are written to labels.jsonl with "i" renumbered to
the new set index ("orig_i" keeps the old one).

Standard library only, so it runs on the headset with the system python3:

    ssh frame 'python3 - REC NAME --tar --sets 100,250 --cams slam_left,slam_right' < tools/mini_take.py \
        | tar -C DEST -xzf -

(--tar: the directory is built in a temporary directory that is removed afterwards and sent
as a gzipped tar on stdout, so nothing stays on the headset.)

usage: python tools/mini_take.py REC OUT --sets I,J,... [--cams A,B] [--labels L.jsonl]
           [--pose-margin 0.3] [--tar]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import tarfile
import tempfile

SET_HDR = struct.Struct('<8sII')
SET_CAM = struct.Struct('<16sIIQQ')
MIR_HDR = struct.Struct('<8sQqIHHHH')          # as fip/sources/mirror.py


def set_files(d):
    out, k = [os.path.join(d, 'sets.bin')], 2
    while os.path.exists(os.path.join(d, 'sets-%d.bin' % k)):
        out.append(os.path.join(d, 'sets-%d.bin' % k))
        k += 1
    return [p for p in out if os.path.exists(p)]


def index(d):
    idx = []
    for p in set_files(d):
        size, off = os.path.getsize(p), 0
        with open(p, 'rb') as f:
            while off + SET_HDR.size <= size:
                f.seek(off)
                magic, _, n = SET_HDR.unpack(f.read(SET_HDR.size))
                if magic[:7] != b'FHSET01' or n <= SET_HDR.size or off + n > size:
                    break
                idx.append((p, off, n))
                off += n
    return idx


def cut_set(buf, keep):
    """The set record with only the cameras in keep; (record, the newest kept capture_ns)."""
    _, ncams, _ = SET_HDR.unpack_from(buf, 0)
    heads, off = [], SET_HDR.size
    for _ in range(ncams):
        heads.append(SET_CAM.unpack_from(buf, off))
        off += SET_CAM.size
    pix, caps = [], []
    for name, w, h, cap, dq in heads:
        n = name.split(b'\0', 1)[0].decode()
        if keep is None or n in keep:
            pix.append((SET_CAM.pack(name, w, h, cap, dq), buf[off:off + w * h]))
            caps.append(cap)
        off += w * h
    body = b''.join(h for h, _ in pix) + b''.join(p for _, p in pix)
    return SET_HDR.pack(b'FHSET01\0', len(pix), SET_HDR.size + len(body)) + body, (max(caps) if caps else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('out')
    ap.add_argument('--sets', required=True)
    ap.add_argument('--cams')
    ap.add_argument('--labels')
    ap.add_argument('--pose-margin', type=float, default=0.3, help='seconds of head poses / mirror frames around each set')
    ap.add_argument('--mirror-after', type=float, default=1.0,
                    help='seconds of mirror frames after each set (the mirror arrives later by its latency)')
    ap.add_argument('--tar', action='store_true', help='OUT is a name: write a gzipped tar of it to stdout')
    a = ap.parse_args()
    if a.tar:
        with tempfile.TemporaryDirectory() as tmp:
            name = os.path.basename(a.out.rstrip('/'))
            a.out = os.path.join(tmp, name)
            if not write(a):
                sys.exit('mini_take: no set written')
            with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as tf:
                tf.add(a.out, arcname=name)
        return
    written = write(a)
    if not written:
        sys.exit('mini_take: no set written')
    print(a.out, len(written), 'sets')


def write(a) -> list[int]:
    """The cut; returns the original indices of the sets written (a set with none of
    --cams is left out, with a warning: a record without cameras would end the file for
    readers)."""
    want = [int(v) for v in a.sets.split(',')]
    keep = set(a.cams.split(',')) if a.cams else None
    idx = index(a.rec)
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    meta = {}
    if os.path.exists(os.path.join(a.rec, 'meta.json')):
        with open(os.path.join(a.rec, 'meta.json')) as f:
            meta = json.load(f)
    off = int(meta.get('raw_minus_mono_ns', 0))
    times, written = [], []
    with open(os.path.join(a.out, 'sets.bin'), 'wb') as o:
        for i in want:
            p, so, n = idx[i]
            with open(p, 'rb') as f:
                f.seek(so)
                rec, cap = cut_set(f.read(n), keep)
            if len(rec) <= SET_HDR.size:
                print('mini_take: set %d has none of the cameras %s, left out' % (i, sorted(keep)), file=sys.stderr)
                continue
            o.write(rec)
            times.append(cap - off)
            written.append(i)
    margin = int(a.pose_margin * 1e9)
    after = int(max(a.mirror_after, a.pose_margin) * 1e9)

    def near(t):
        return any(abs(t - s) <= margin for s in times)

    pp = os.path.join(a.rec, 'poses.jsonl')
    if os.path.exists(pp):
        with open(pp) as f, open(os.path.join(a.out, 'poses.jsonl'), 'w') as o:
            for line in f:
                try:
                    t = int(json.loads(line)['t'])
                except (ValueError, KeyError):
                    continue
                if near(t):
                    o.write(line)
    mp = os.path.join(a.rec, 'mirror.bin')
    if os.path.exists(mp):
        recs, size, mo = [], os.path.getsize(mp), 0              # (t_ns, offset, bytes)
        with open(mp, 'rb') as f:
            while mo + MIR_HDR.size <= size:
                f.seek(mo)
                h = MIR_HDR.unpack(f.read(MIR_HDR.size))
                n = MIR_HDR.size + h[4] * h[5]
                if h[0][:7] != b'FIPMIR1' or mo + n > size:
                    break
                recs.append((h[1], mo, n))
                mo += n
        # the frames within each set's window, and the newest one before it: a still
        # picture sends no frames, so that one may be what the screen showed all along
        sel = set()
        for s in times:
            lo, hi = s - margin, s + after
            before = None
            for k, (t, _, _) in enumerate(recs):
                if t < lo:
                    before = k
                elif t <= hi:
                    sel.add(k)
            if before is not None:
                sel.add(before)
        with open(mp, 'rb') as f, open(os.path.join(a.out, 'mirror.bin'), 'wb') as o:
            for k in sorted(sel):
                f.seek(recs[k][1])
                o.write(f.read(recs[k][2]))
    for name in ('xrservice.json', 'device_config.json', 'mirror.json'):
        if os.path.exists(os.path.join(a.rec, name)):
            shutil.copy(os.path.join(a.rec, name), a.out)
    meta.update(mini_of=os.path.basename(a.rec.rstrip('/')), mini_sets=written)
    with open(os.path.join(a.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    if a.labels:
        by = {}
        with open(a.labels) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by[int(r['i'])] = r
        with open(os.path.join(a.out, 'labels.jsonl'), 'w') as o:
            for k, i in enumerate(written):
                if i in by:
                    o.write(json.dumps(dict(by[i], i=k, orig_i=i)) + '\n')
    return written


if __name__ == '__main__':
    main()

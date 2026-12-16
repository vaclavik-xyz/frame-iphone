#!/usr/bin/env python3
"""Writes tests/data/imu_v1_vectors.json: the golden packets of the phone IMU protocol v1.

Run once when the protocol is (re)defined; the JSON is committed and both the Python side
(tests/test_imu_proto.py) and the Swift app's tests check their encoders and decoders
against it. Every float is exactly representable in f32 so the decoded fields compare
exactly. Do not regenerate it to make a failing test pass: a changed byte is a protocol change.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fip import imu_proto as P  # noqa: E402


def sample(i):
    k = i + 1
    return P.Sample(t=1234.5 + i * 0.005, rotation_rate=(0.25 * k, -0.5, 0.125),
                    gravity=(0.0, -0.75, -0.5), user_acc=(0.015625 * k, -0.03125, 0.0),
                    quat=(0.0, 0.0, 0.5, 0.75))


def fields(p):
    if isinstance(p, P.Samples):
        return {'type': 'SAMPLES', 'seq': p.seq, 'flags': p.flags, 'count': len(p.samples),
                'samples': [{'t': s.t, 'rotation_rate': list(s.rotation_rate), 'gravity': list(s.gravity),
                             'user_acceleration': list(s.user_acc), 'quaternion_xyzw': list(s.quat)}
                            for s in p.samples]}
    if isinstance(p, P.Ping):
        return {'type': 'PING', 'seq': p.seq, 'flags': p.flags, 'count': 0, 'frame_t0': p.frame_t0}
    if isinstance(p, P.Pong):
        return {'type': 'PONG', 'seq': p.seq, 'flags': p.flags, 'count': 0, 'frame_t0': p.frame_t0,
                'phone_rx': p.phone_rx, 'phone_tx': p.phone_tx}
    return {'type': 'HELLO', 'seq': p.seq, 'flags': p.flags, 'count': 0, 'rate_hz': p.rate_hz, 'name': p.name}


valid = [
    ('samples_one', P.Samples(7, 0, [sample(0)])),
    ('samples_four_synthetic', P.Samples(1000, P.FLAG_SYNTHETIC, [sample(i) for i in range(4)])),
    ('samples_sixteen_max_seq', P.Samples(0xFFFFFFFF, 0, [sample(i) for i in range(16)])),
    ('samples_seq_wrapped_to_zero', P.Samples(0, 0, [sample(0)])),
    ('ping', P.Ping(42, 81669631008459)),
    ('ping_negative_t0', P.Ping(1, -5)),
    ('pong', P.Pong(43, 81669631008459, 3600.25, 3600.2578125)),
    ('hello_ascii', P.Hello(2, 100.0, 'iPhone')),
    ('hello_synthetic_non_ascii', P.Hello(3, 200.0, 'Telefon \u010d. 1 \U0001F680', P.FLAG_SYNTHETIC)),
    # 13 three-byte characters (39 bytes): cut to 30 bytes, not into the 11th character
    ('hello_name_truncated', P.Hello(4, 100.0, '\u20ac' * 13)),
    # 17 two-byte characters (34 bytes): the 16th ends exactly at byte 32 and is kept
    ('hello_name_two_byte_ends_at_32', P.Hello(5, 100.0, '\u010d' * 17)),
]
out = {'version': 1, 'note': 'golden packets of docs/imu.md wire protocol v1; hex is the exact UDP payload',
       'valid': [], 'invalid': []}
for name, p in valid:
    b = P.encode(p)
    f = fields(P.decode(b))
    out['valid'].append({'name': name, 'hex': b.hex(), 'decoded': f})
good = P.encode(P.Samples(7, 0, [sample(0)]))
ping = P.encode(P.Ping(42, 1))
invalid = [
    ('short_header', good[:11]),
    ('bad_magic', b'FMIX' + good[4:]),
    ('version_2', good[:4] + bytes([2]) + good[5:]),
    ('unknown_type_9', ping[:5] + bytes([9]) + ping[6:]),
    ('samples_count_0', good[:6] + bytes([0]) + good[7:12]),
    ('samples_count_17', good[:6] + bytes([17]) + good[7:]),
    ('samples_body_too_short', good[:-1]),
    ('ping_body_too_long', ping + b'\0'),
]
for name, b in invalid:
    out['invalid'].append({'name': name, 'hex': b.hex()})
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'imu_v1_vectors.json')
with open(path, 'w') as fh:
    json.dump(out, fh, indent=1, ensure_ascii=False)
    fh.write('\n')
print(path)

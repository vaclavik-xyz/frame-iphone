"""The IMU wire protocol v1 against the shared golden vectors (tests/data/imu_v1_vectors.json)."""
import json
import os

import pytest

from fip import imu_proto as P

VECTORS = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'imu_v1_vectors.json')))


def _rebuild(f):
    t = f['type']
    if t == 'SAMPLES':
        return P.Samples(f['seq'], f['flags'], [
            P.Sample(s['t'], tuple(s['rotation_rate']), tuple(s['gravity']), tuple(s['user_acceleration']),
                     tuple(s['quaternion_xyzw'])) for s in f['samples']])
    if t == 'PING':
        return P.Ping(f['seq'], f['frame_t0'], f['flags'])
    if t == 'PONG':
        return P.Pong(f['seq'], f['frame_t0'], f['phone_rx'], f['phone_tx'], f['flags'])
    return P.Hello(f['seq'], f['rate_hz'], f['name'], f['flags'])


@pytest.mark.parametrize('v', VECTORS['valid'], ids=lambda v: v['name'])
def test_golden_decode_and_encode(v):
    b = bytes.fromhex(v['hex'])
    p = P.decode(b)
    assert P.encode(p) == b
    assert P.encode(_rebuild(v['decoded'])) == b
    f = v['decoded']
    assert p.seq == f['seq'] and p.flags == f['flags']
    if f['type'] == 'SAMPLES':
        assert len(p.samples) == f['count'] == b[6]
        assert p.samples[-1].t == f['samples'][-1]['t']
        assert list(p.samples[0].quat) == f['samples'][0]['quaternion_xyzw']
    if f['type'] == 'HELLO':
        assert p.name == f['name']


@pytest.mark.parametrize('v', VECTORS['invalid'], ids=lambda v: v['name'])
def test_golden_invalid_rejected(v):
    with pytest.raises(P.ProtocolError):
        P.decode(bytes.fromhex(v['hex']))


def test_sizes_match_the_spec():
    assert P.HEADER.size == 12 and P.SAMPLE.size == 60
    assert len(P.encode(P.Ping(0, 0))) == 20
    assert len(P.encode(P.Pong(0, 0, 0.0, 0.0))) == 36
    assert len(P.encode(P.Hello(0, 100.0, 'x'))) == 48


def test_name_cut_on_a_character_boundary():
    b = P.encode_name('\u20ac' * 13)
    assert b[:30].decode('utf-8') == '\u20ac' * 10 and b[30:] == b'\0\0'
    assert P.encode_name('a' * 40) == b'a' * 32
    assert P.encode_name('\u010d' * 17) == ('\u010d' * 16).encode()      # ends exactly at byte 32: kept
    assert P.encode_name('a' + '\U0001F680' * 8) == ('a' + '\U0001F680' * 7).encode() + b'\0' * 3


def test_samples_count_limits():
    s = P.Sample(0.0, (0, 0, 0), (0, 0, -1), (0, 0, 0), (0, 0, 0, 1))
    with pytest.raises(P.ProtocolError):
        P.encode(P.Samples(0, 0, []))
    with pytest.raises(P.ProtocolError):
        P.encode(P.Samples(0, 0, [s] * 17))


def test_unknown_flag_bits_and_count_on_ping_are_ignored():
    b = bytearray(P.encode(P.Ping(5, 123)))
    b[6], b[7] = 3, 0xFE
    p = P.decode(bytes(b))
    assert isinstance(p, P.Ping) and p.frame_t0 == 123 and p.flags == 0xFE

import struct

import numpy as np

from fip.hands import HAND, HAND_OFF, HAND_SIZE, HDR, HandsReader, parse


def write_hands(path, hands, seq=4, cap=123):
    buf = bytearray(5152)
    HDR.pack_into(buf, 0, b'FHHANDS1', 4, 5152, seq, cap, cap + 5, len(hands), 0)
    for k, (flags, pts) in enumerate(hands):
        off = HAND_OFF + k * HAND_SIZE
        HAND.pack_into(buf, off, 7 + k, flags, 0.9, 0.0)
        buf[off + 16:off + 16 + 252] = np.asarray(pts, '<f4').tobytes()
    path.write_bytes(bytes(buf))


def test_reads_hands_and_palm(tmp_path):
    pts = np.zeros((21, 3))
    pts[[0, 5, 9, 13, 17]] = [[0, 0, -0.3], [0.02, 0.08, -0.3], [0, 0.09, -0.3], [-0.02, 0.085, -0.3], [-0.04, 0.07, -0.3]]
    write_hands(tmp_path / 'hands', [(3, pts)])
    hs = HandsReader(str(tmp_path / 'hands')).read()
    assert hs.capture_ns == 123 and len(hs.hands) == 1
    h = hs.hands[0]
    assert h.right and h.stereo and h.id == 7
    np.testing.assert_allclose(h.palm, [-0.008, 0.065, -0.3], atol=1e-6)


def test_odd_seq_is_being_written(tmp_path):
    write_hands(tmp_path / 'hands', [(0, np.zeros((21, 3)))], seq=5)
    assert HandsReader(str(tmp_path / 'hands')).read() is None
    assert HandsReader(str(tmp_path / 'missing')).read() is None
    assert parse(b'x' * 10) is None


def test_reader_never_raises_on_a_short_or_vanishing_file(tmp_path):
    (tmp_path / 'hands').write_bytes(b'')                 # just created by ft-hands
    r = HandsReader(str(tmp_path / 'hands'))
    assert r.read() is None
    (tmp_path / 'hands').write_bytes(b'FHHANDS1' + b'\0' * 10)
    assert r.read() is None
    (tmp_path / 'hands').unlink()
    assert r.read() is None


def test_follow_keeps_the_holding_hand():
    from fip.hands import HandFollow
    f = HandFollow()
    phone = np.array([0.0, 1.2, -0.4])
    left, right = phone + [-0.06, 0, 0.02], phone + [0.04, -0.03, 0.01]     # both within 15 cm
    f.sighting(0, phone, [(1, left), (2, right)])
    assert f.hand_id == 2                                 # the nearer palm holds it
    # lost: the other hand moves close by, the holding hand moves 5 cm up
    f.hands(10, [(1, phone + [0.01, 0, 0]), (2, right + [0, 0.05, 0])])
    np.testing.assert_allclose(f.position(10, 100), phone + [0, 0.05, 0])
    assert f.position(500, 100) is None                   # that hand not seen for too long
    f.sighting(600, phone, [(1, phone + [0.5, 0, 0])])    # no hand near the phone: nothing to follow
    assert f.position(600, 100) is None

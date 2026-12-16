"""Clock sync, sample buffer, receiver bookkeeping and the raw log of fip.imu (no network)."""
import numpy as np

from fip import imu_proto as P
from fip.imu import ImuBuffer, ImuReceiver, RawLog, fit_clock, read_raw_log
from fip.imu_frame import SCREEN_FROM_DEVICE, gravity_device, user_acc, world_acc, world_device


def _exchanges(n=600, offset_s=1000.0, drift_ppm=30.0, base_ms=4.0, jitter_ms=8.0, asym_ms=0.0, seed=0):
    """Ping exchanges at 10 Hz with Wi-Fi-like delays: base + exponential jitter, each way."""
    rng = np.random.default_rng(seed)
    t1 = (5000.0 + np.arange(n) * 0.1) * 1e9
    up = (base_ms + asym_ms + rng.exponential(jitter_ms, n)) * 1e6
    down = (base_ms + rng.exponential(jitter_ms, n)) * 1e6
    turn = 0.2e6
    phone = lambda f_ns: (f_ns / 1e9 - offset_s) * (1 + drift_ppm * 1e-6)  # noqa: E731
    t2 = phone(t1 + down)
    t3 = phone(t1 + down + turn)
    t4 = t1 + down + turn + up
    return t1.astype(np.int64), t2, t3, t4.astype(np.int64), phone


def test_fit_clock_recovers_offset_and_drift_under_jitter():
    t1, t2, t3, t4, phone = _exchanges()
    fit = fit_clock(t1, t2, t3, t4)
    for f_s in (5010.0, 5030.0, 5059.0):
        err = fit.to_frame_ns(phone(f_s * 1e9)) / 1e9 - f_s
        assert abs(err) < 0.5e-3                     # half a millisecond despite 8 ms jitter
    assert abs(fit.drift * 1e6 + 30.0) < 15.0         # Frame-minus-phone offset shrinks (+-0.9 ms over 60 s)
    assert fit.rtt_ns < 10e6


def test_fit_clock_bias_is_half_the_asymmetry():
    t1, t2, t3, t4, phone = _exchanges(asym_ms=6.0, jitter_ms=2.0)
    fit = fit_clock(t1, t2, t3, t4)
    err = fit.to_frame_ns(phone(5030e9)) / 1e9 - 5030.0
    assert abs(err * 1e3 - 3.0) < 0.6                 # the uplink's extra 6 ms: samples placed 3 ms late


def test_fit_clock_short_span_no_drift_and_round_trip():
    t1, t2, t3, t4, phone = _exchanges(n=20)
    fit = fit_clock(t1, t2, t3, t4)
    assert fit.drift == 0.0
    f = 5001.0e9
    assert abs(fit.to_phone_s(fit.to_frame_ns(1234.5)) - 1234.5) < 1e-9
    assert abs(fit.to_frame_ns(phone(f)) - f) < 2e6
    assert fit_clock([], [], [], []) is None


def _rows(ts):
    r = np.zeros((len(ts), 14))
    r[:, 0] = ts
    r[:, 1] = np.arange(len(ts))
    return r


def test_buffer_window_holds_the_sample_before_and_drops_old():
    b = ImuBuffer(capacity=16)
    b.add(_rows(np.arange(10) * 0.01 + 100.0), 0)
    assert b.window(0, 1e12)[0].size == 0              # not synced yet
    b.set_fit(fit_clock([1_000_000_000], [100.0], [100.0], [1_000_000_000]))
    t, rows = b.window(1.025, 1.05)
    assert np.allclose(t, [1.02, 1.03, 1.04, 1.05]) and rows[0, 0] == 2
    assert b.add(_rows([100.05, 100.2]), 0) == 1 and b.dropped_old == 1
    b.add(_rows(np.arange(30) * 0.01 + 101.0), 0)    # wraps the ring
    t, _ = b.window(0.0, 1e9)
    assert len(t) == 16 and np.all(np.diff(t) > 0)
    b.shift_s = 0.005
    assert abs(b.latest()[0] - (1.0 + 1.29 + 0.005)) < 1e-9


def test_receiver_counts_loss_by_seq_with_wrap_and_pong_fit(tmp_path):
    log = RawLog(str(tmp_path / 'imu.bin'))
    rx = ImuReceiver(0, host='127.0.0.1', raw_log=log)
    s = P.Sample(10.0, (0, 0, 0), (0, 0, -1), (0, 0, 0), (0, 0, 0, 1))
    for i, seq in enumerate([0xFFFFFFFE, 0xFFFFFFFF, 1, 2, 2]):  # 0 lost across the wrap, a duplicate
        s.t = 10.0 + i * 0.01
        rx.handle(P.encode(P.Samples(seq, 1, [s])), ('1.2.3.4', 5), 1000 + i)
    rx.handle(b'junk', ('1.2.3.4', 5), 2000)
    rx.handle(P.encode(P.Pong(3, 1_000_000_000, 10.0, 10.0001)), ('1.2.3.4', 5), 1_004_000_000)
    st = rx.stats()
    rx.close()
    log.close()
    assert st['lost'] == 1 and st['dup_or_late'] == 1 and st['bad'] == 1 and st['synthetic']
    assert st['packets'] == 6 and rx.peer == ('1.2.3.4', 5)
    assert rx.buffer.fit is not None and abs(rx.buffer.fit.rtt_ns - 3.9e6) < 1e3
    recs = read_raw_log(str(tmp_path / 'imu.bin'))
    assert len(recs) == 7 and recs[-1][1] == 1_004_000_000 and recs[5][2] == b'junk'


def test_frame_conventions_round_trip():
    # face-up phone (screen +z = world +y), long side pointing away (-z world)
    R_ws = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    assert np.isclose(np.linalg.det(R_ws), 1)
    Rwd = world_device(R_ws)
    assert np.allclose(gravity_device(Rwd), [0, 0, -1])   # Apple: face-up reads z = -1 g
    assert np.allclose(Rwd[:, 1], R_ws[:, 0])               # device y = screen x (the island end)
    assert np.allclose(SCREEN_FROM_DEVICE @ [1, 0, 0], [0, -1, 0])
    a = np.array([0.3, -1.0, 2.0])
    assert np.allclose(world_acc(Rwd, user_acc(Rwd, a)), a)


def test_imu_log_refits_the_clock_over_the_whole_take(tmp_path):
    from fip.imu import OUT
    from fip.sources.imu import ImuLog
    path = str(tmp_path / 'imu.bin')
    log = RawLog(path)
    rx = ImuReceiver(0, host='127.0.0.1', raw_log=log)
    off = 500.0                                       # phone = frame - off (s), exactly
    rng = np.random.default_rng(1)
    seq = 0
    for k in range(300):                              # 30 s: 10 Hz packets of 10 samples and a ping each
        f = 100.0 + k * 0.1
        rows = [P.Sample(f - off + i * 0.01, (0.1, 0, 0), (0, 0, -1), (0, 0, 0), (0, 0, 0, 1)) for i in range(10)]
        if k != 7:                                    # one packet lost
            rx.handle(P.encode(P.Samples(seq, 0, rows)), ('1.2.3.4', 5), int((f + 0.11) * 1e9))
        seq += 1
        t1 = int(f * 1e9)
        log.write(OUT, t1, P.encode(P.Ping(k, t1)))
        down, up = rng.exponential(0.004) + 0.002, rng.exponential(0.004) + 0.002
        rx.handle(P.encode(P.Pong(seq, t1, f + down - off, f + down - off + 1e-4)), ('1.2.3.4', 5),
                  int((f + down + 1e-4 + up) * 1e9))
        seq += 1
    rx.close()
    log.close()
    L = ImuLog(path)
    s = L.summary()
    assert s['samples'] == 2990 and L.lost == 1 and s['pongs'] == 300 and L.pings_sent == 300
    assert abs(s['rate_hz'] - 100.0) < 0.5
    err = L.t_ns / 1e9 - (L.phone_t + off)
    assert np.abs(err).max() < 1e-3
    b = L.buffer()
    t, rows = b.window(110.0, 110.05)
    assert len(t) == 6 and np.allclose(rows[:, 0], 0.1)

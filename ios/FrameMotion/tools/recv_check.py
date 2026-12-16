#!/usr/bin/env python3
"""Minimal standalone UDP receiver and PING/PONG verifier for FrameMotion v1.

Runs with the Python standard library only:
    uv run --no-project python ios/FrameMotion/tools/recv_check.py --duration 5

Implements docs/imu.md wire protocol v1:
- Header (12 B, little-endian): <4sBBBBI (magic="FMIM", version=1, type, count, flags, seq)
- type 1 SAMPLES: count (1..16) x 60 B (<d13f)
- type 2 PING (Frame -> phone): frame_t0 i64 (<q), 20 B total
- type 3 PONG (phone -> Frame): frame_t0 i64 + phone_rx f64 + phone_tx f64 (<qdd), 36 B total
- type 4 HELLO (phone -> Frame): rate_hz f32 + name 32 B UTF-8 zero-padded (<f32s), 48 B total
"""

from __future__ import annotations

import argparse
import math
import select
import socket
import statistics
import struct
import sys
import time
from typing import Optional

MAGIC = b"FMIM"
VERSION = 1
DEFAULT_PORT = 38800

TYPE_SAMPLES = 1
TYPE_PING = 2
TYPE_PONG = 3
TYPE_HELLO = 4

FLAG_SYNTHETIC = 0x01
MAX_SAMPLES = 16

HEADER_STRUCT = struct.Struct("<4sBBBBI")
SAMPLE_STRUCT = struct.Struct("<d13f")
PING_BODY = struct.Struct("<q")
PONG_BODY = struct.Struct("<qdd")
HELLO_BODY = struct.Struct("<f32s")


def pack_ping(seq: int, frame_t0_ns: int) -> bytes:
    header = HEADER_STRUCT.pack(MAGIC, VERSION, TYPE_PING, 0, 0, seq & 0xFFFFFFFF)
    return header + PING_BODY.pack(frame_t0_ns)


def parse_packet(data: bytes) -> Optional[dict]:
    if len(data) < HEADER_STRUCT.size:
        return None
    magic, version, ptype, count, flags, seq = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION:
        return None
    body = memoryview(data)[HEADER_STRUCT.size :]

    if ptype == TYPE_SAMPLES:
        if not (1 <= count <= MAX_SAMPLES) or len(body) != count * SAMPLE_STRUCT.size:
            return None
        samples = [
            SAMPLE_STRUCT.unpack_from(body, i * SAMPLE_STRUCT.size)
            for i in range(count)
        ]
        return {
            "type": TYPE_SAMPLES,
            "seq": seq,
            "flags": flags,
            "count": count,
            "samples": samples,
        }

    if ptype == TYPE_PONG:
        if len(body) != PONG_BODY.size:
            return None
        frame_t0, phone_rx, phone_tx = PONG_BODY.unpack(body)
        return {
            "type": TYPE_PONG,
            "seq": seq,
            "flags": flags,
            "frame_t0": frame_t0,
            "phone_rx": phone_rx,
            "phone_tx": phone_tx,
        }

    if ptype == TYPE_HELLO:
        if len(body) != HELLO_BODY.size:
            return None
        rate_hz, raw_name = HELLO_BODY.unpack(body)
        name = raw_name.rstrip(b"\x00").decode("utf-8", errors="replace")
        return {
            "type": TYPE_HELLO,
            "seq": seq,
            "flags": flags,
            "rate_hz": rate_hz,
            "name": name,
        }

    return None


def seq_gap(prev_seq: int, curr_seq: int) -> tuple[int, int]:
    """Return (lost_count, out_of_order_count) for u32 wrapping sequence numbers."""
    delta = (curr_seq - prev_seq) & 0xFFFFFFFF
    if delta == 0:
        return (0, 1)  # duplicate
    if delta < 0x80000000:
        return (delta - 1, 0)
    return (0, 1)  # out of order


def percentile(values: list[float], p: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify FrameMotion UDP v1 stream.")
    parser.add_argument("--bind", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="UDP port (default: 38800)")
    parser.add_argument("--ping-hz", type=float, default=10.0, help="PING rate in Hz (default: 10)")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Stop after N seconds from first received packet (0 = run until Ctrl-C)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Abort if no packet arrives within N seconds (when --duration > 0)",
    )
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.bind, args.port))
    sock.setblocking(False)

    print(f"Listening on {args.bind}:{args.port} (protocol v{VERSION}, PING {args.ping_hz:.1f} Hz)")
    sys.stdout.flush()

    start_wait = time.monotonic()
    first_rx_at: Optional[float] = None
    last_samples_at: Optional[float] = None
    latest_peer: Optional[tuple[str, int]] = None

    last_seq: Optional[int] = None
    total_packets = 0
    total_samples = 0
    synthetic_packets = 0
    dropped_invalid = 0
    lost_packets = 0
    ooo_packets = 0
    hello_count = 0
    last_hello: Optional[tuple[str, float]] = None

    ping_seq = 0
    pings_sent = 0
    pongs_received = 0
    rtts_ms: list[float] = []
    phone_turnarounds_ms: list[float] = []
    sent_pings: dict[int, int] = {}

    ping_interval = (1.0 / args.ping_hz) if args.ping_hz > 0 else 0.0
    next_ping_at = time.monotonic()
    last_report_at = time.monotonic()
    win_packets = 0
    win_samples = 0

    try:
        while True:
            now = time.monotonic()

            if args.duration > 0:
                if first_rx_at is None and (now - start_wait) >= args.timeout:
                    print(f"Timed out after {args.timeout:.1f}s with no packets.")
                    return 1
                if first_rx_at is not None and (now - first_rx_at) >= args.duration:
                    break

            # Send periodic PINGs while SAMPLES arrived within the last 2 s.
            if (
                ping_interval > 0
                and latest_peer is not None
                and last_samples_at is not None
                and (now - last_samples_at) <= 2.0
                and now >= next_ping_at
            ):
                t0_ns = time.monotonic_ns()
                pkt = pack_ping(ping_seq, t0_ns)
                sock.sendto(pkt, latest_peer)
                sent_pings[t0_ns] = ping_seq
                # Keep pending map bounded.
                if len(sent_pings) > 256:
                    oldest_key = next(iter(sent_pings))
                    sent_pings.pop(oldest_key, None)
                ping_seq = (ping_seq + 1) & 0xFFFFFFFF
                pings_sent += 1
                next_ping_at = now + ping_interval

            timeout_s = 0.02
            readable, _, _ = select.select([sock], [], [], timeout_s)
            if readable:
                while True:
                    try:
                        data, addr = sock.recvfrom(4096)
                    except BlockingIOError:
                        break
                    rx_ns = time.monotonic_ns()
                    rx_mono = time.monotonic()

                    parsed = parse_packet(data)
                    if parsed is None:
                        dropped_invalid += 1
                        continue

                    if first_rx_at is None:
                        first_rx_at = rx_mono
                        last_report_at = rx_mono

                    total_packets += 1
                    win_packets += 1
                    if parsed["flags"] & FLAG_SYNTHETIC:
                        synthetic_packets += 1

                    seq = parsed["seq"]
                    if last_seq is not None:
                        lost, ooo = seq_gap(last_seq, seq)
                        lost_packets += lost
                        ooo_packets += ooo
                        if ((seq - last_seq) & 0xFFFFFFFF) < 0x80000000:
                            last_seq = seq
                    else:
                        last_seq = seq

                    ptype = parsed["type"]
                    if ptype == TYPE_SAMPLES:
                        latest_peer = addr
                        last_samples_at = rx_mono
                        n = parsed["count"]
                        total_samples += n
                        win_samples += n
                    elif ptype == TYPE_PONG:
                        pongs_received += 1
                        t0_ns = parsed["frame_t0"]
                        if t0_ns in sent_pings:
                            sent_pings.pop(t0_ns, None)
                            rtt_ms = (rx_ns - t0_ns) / 1e6
                            rtts_ms.append(rtt_ms)
                        turn_ms = (parsed["phone_tx"] - parsed["phone_rx"]) * 1000.0
                        phone_turnarounds_ms.append(turn_ms)
                    elif ptype == TYPE_HELLO:
                        hello_count += 1
                        last_hello = (parsed["name"], parsed["rate_hz"])

            now = time.monotonic()
            if first_rx_at is not None and (now - last_report_at) >= 1.0:
                dt = now - last_report_at
                rtt_str = f"{rtts_ms[-1]:.2f} ms" if rtts_ms else "n/a"
                hello_str = (
                    f"{last_hello[0]!r} ({last_hello[1]:.1f} Hz)" if last_hello else "none"
                )
                print(
                    f"[{now - first_rx_at:5.1f}s] "
                    f"samples={win_samples / dt:6.1f} Hz  "
                    f"pkts={win_packets / dt:6.1f}/s  "
                    f"lost={lost_packets}  ooo={ooo_packets}  "
                    f"pongs={pongs_received}/{pings_sent}  "
                    f"last_rtt={rtt_str}  hello={hello_str}"
                )
                sys.stdout.flush()
                win_packets = 0
                win_samples = 0
                last_report_at = now
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()

    elapsed = (time.monotonic() - first_rx_at) if first_rx_at is not None else 0.0
    expected = total_packets + lost_packets
    loss_pct = (100.0 * lost_packets / expected) if expected > 0 else 0.0

    print("\n--- Summary ---")
    print(f"Duration:        {elapsed:.2f} s")
    print(f"Peer:            {latest_peer}")
    print(f"Packets rx:      {total_packets} ({total_packets / elapsed:.1f} pkt/s)" if elapsed > 0 else f"Packets rx:      {total_packets}")
    print(f"Samples rx:      {total_samples} ({total_samples / elapsed:.1f} Hz)" if elapsed > 0 else f"Samples rx:      {total_samples}")
    print(f"Synthetic pkts:  {synthetic_packets}")
    print(f"Lost / OOO:      {lost_packets} ({loss_pct:.2f}%) / {ooo_packets}")
    print(f"Dropped invalid: {dropped_invalid}")
    print(f"HELLO rx:        {hello_count} (last={last_hello})")
    print(f"PING / PONG:     {pings_sent} sent / {pongs_received} received")
    if rtts_ms:
        print(
            f"RTT (ms):        min={min(rtts_ms):.3f}  "
            f"median={statistics.median(rtts_ms):.3f}  "
            f"p90={percentile(rtts_ms, 0.90):.3f}  "
            f"max={max(rtts_ms):.3f}"
        )
    if phone_turnarounds_ms:
        print(
            f"Phone turn (ms): median={statistics.median(phone_turnarounds_ms):.3f}  "
            f"max={max(phone_turnarounds_ms):.3f}"
        )
    return 0 if total_samples > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

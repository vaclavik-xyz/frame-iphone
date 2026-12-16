import Foundation
import XCTest
@testable import FrameMotion

/// Unit tests for wire protocol v1 golden vectors, streaming stats, endpoint
/// parsing, and synthetic motion generation.
///
/// Golden vector source: `imu_v1_vectors.json` was copied verbatim from
/// `tests/data/imu_v1_vectors.json` on branch `t3/phone-imu-fusion`
/// (commit `6927730`), matching the authoritative spec in `docs/imu.md`.
final class WireProtocolTests: XCTestCase {

    // MARK: - Golden vector JSON structures

    private struct VectorFile: Decodable {
        let version: Int
        let valid: [ValidVector]
        let invalid: [InvalidVector]
    }

    private struct ValidVector: Decodable {
        let name: String
        let hex: String
        let decoded: DecodedExpectation
    }

    private struct InvalidVector: Decodable {
        let name: String
        let hex: String
    }

    private struct SampleExpectation: Decodable {
        let t: Double
        let rotation_rate: [Float]
        let gravity: [Float]
        let user_acceleration: [Float]
        let quaternion_xyzw: [Float]
    }

    private struct DecodedExpectation: Decodable {
        let type: String
        let seq: UInt32
        let flags: UInt8
        let count: UInt8
        let samples: [SampleExpectation]?
        let frame_t0: Int64?
        let phone_rx: Double?
        let phone_tx: Double?
        let rate_hz: Float?
        let name: String?
    }

    // MARK: - Golden vector tests

    func testGoldenValidVectorsDecodeAndReencodeIdentically() throws {
        let file = try loadVectorFile()
        XCTAssertEqual(file.version, Int(WireProtocol.version))
        XCTAssertFalse(file.valid.isEmpty)

        for vector in file.valid {
            let expectedData = try decodeHex(vector.hex)
            let decoded = try WireProtocol.decode(expectedData)

            switch decoded {
            case .samples(let header, let samples):
                XCTAssertEqual(vector.decoded.type, "SAMPLES", vector.name)
                XCTAssertEqual(header.seq, vector.decoded.seq, vector.name)
                XCTAssertEqual(header.flags.rawValue, vector.decoded.flags, vector.name)
                XCTAssertEqual(header.count, vector.decoded.count, vector.name)

                let expectedSamples = try XCTUnwrap(vector.decoded.samples, vector.name)
                XCTAssertEqual(samples.count, expectedSamples.count, vector.name)
                for (actual, exp) in zip(samples, expectedSamples) {
                    XCTAssertEqual(actual.t, exp.t, vector.name)
                    XCTAssertEqual([actual.rotX, actual.rotY, actual.rotZ], exp.rotation_rate, vector.name)
                    XCTAssertEqual([actual.gravX, actual.gravY, actual.gravZ], exp.gravity, vector.name)
                    XCTAssertEqual([actual.userAccX, actual.userAccY, actual.userAccZ], exp.user_acceleration, vector.name)
                    XCTAssertEqual([actual.quatX, actual.quatY, actual.quatZ, actual.quatW], exp.quaternion_xyzw, vector.name)
                }

                let reencoded = try WireProtocol.encodeSamples(
                    samples,
                    seq: header.seq,
                    flags: header.flags
                )
                XCTAssertEqual(reencoded, expectedData, "Re-encode mismatch for \(vector.name)")

            case .ping(let ping):
                XCTAssertEqual(vector.decoded.type, "PING", vector.name)
                XCTAssertEqual(ping.header.seq, vector.decoded.seq, vector.name)
                XCTAssertEqual(ping.header.flags.rawValue, vector.decoded.flags, vector.name)
                XCTAssertEqual(ping.header.count, vector.decoded.count, vector.name)
                XCTAssertEqual(ping.frameT0, vector.decoded.frame_t0, vector.name)

                let reencoded = WireProtocol.encodePing(
                    frameT0: ping.frameT0,
                    seq: ping.header.seq,
                    flags: ping.header.flags
                )
                XCTAssertEqual(reencoded, expectedData, "Re-encode mismatch for \(vector.name)")

            case .pong(let pong):
                XCTAssertEqual(vector.decoded.type, "PONG", vector.name)
                XCTAssertEqual(pong.header.seq, vector.decoded.seq, vector.name)
                XCTAssertEqual(pong.header.flags.rawValue, vector.decoded.flags, vector.name)
                XCTAssertEqual(pong.header.count, vector.decoded.count, vector.name)
                XCTAssertEqual(pong.frameT0, vector.decoded.frame_t0, vector.name)
                XCTAssertEqual(pong.phoneRx, vector.decoded.phone_rx, vector.name)
                XCTAssertEqual(pong.phoneTx, vector.decoded.phone_tx, vector.name)

                let reencoded = WireProtocol.encodePong(
                    frameT0: pong.frameT0,
                    phoneRx: pong.phoneRx,
                    phoneTx: pong.phoneTx,
                    seq: pong.header.seq,
                    flags: pong.header.flags
                )
                XCTAssertEqual(reencoded, expectedData, "Re-encode mismatch for \(vector.name)")

            case .hello(let hello):
                XCTAssertEqual(vector.decoded.type, "HELLO", vector.name)
                XCTAssertEqual(hello.header.seq, vector.decoded.seq, vector.name)
                XCTAssertEqual(hello.header.flags.rawValue, vector.decoded.flags, vector.name)
                XCTAssertEqual(hello.header.count, vector.decoded.count, vector.name)
                XCTAssertEqual(hello.rateHz, vector.decoded.rate_hz, vector.name)
                XCTAssertEqual(hello.name, vector.decoded.name, vector.name)

                let reencoded = WireProtocol.encodeHello(
                    rateHz: hello.rateHz,
                    name: hello.name,
                    seq: hello.header.seq,
                    flags: hello.header.flags
                )
                XCTAssertEqual(reencoded, expectedData, "Re-encode mismatch for \(vector.name)")
            }
        }
    }

    func testGoldenInvalidVectorsAreRejected() throws {
        let file = try loadVectorFile()
        XCTAssertFalse(file.invalid.isEmpty)

        for vector in file.invalid {
            let data = try decodeHex(vector.hex)
            XCTAssertThrowsError(try WireProtocol.decode(data), "Expected rejection for \(vector.name)")
        }
    }

    // MARK: - Additional protocol edge cases

    func testHelloTruncatesMultibyteUTF8OnScalarBoundary() throws {
        let thirteenEuros = String(repeating: "€", count: 13) // 39 UTF-8 bytes
        let encoded = WireProtocol.encodeHello(rateHz: 100.0, name: thirteenEuros, seq: 4)
        XCTAssertEqual(encoded.count, WireProtocol.helloPacketSize)

        // Last two bytes must be zero padding after 10 euros (30 bytes).
        XCTAssertEqual(encoded[46], 0)
        XCTAssertEqual(encoded[47], 0)

        let decoded = try WireProtocol.decode(encoded)
        guard case .hello(let hello) = decoded else {
            return XCTFail("Expected HELLO packet")
        }
        XCTAssertEqual(hello.name, String(repeating: "€", count: 10))
    }

    func testHelloKeepsSixteenTwoByteCharactersAt32ByteBoundary() throws {
        let seventeenC = String(repeating: "č", count: 17) // 34 UTF-8 bytes
        let encoded = WireProtocol.encodeHello(rateHz: 100.0, name: seventeenC, seq: 5)
        XCTAssertEqual(encoded.count, WireProtocol.helloPacketSize)

        let decoded = try WireProtocol.decode(encoded)
        guard case .hello(let hello) = decoded else {
            return XCTFail("Expected HELLO packet")
        }
        XCTAssertEqual(hello.name, String(repeating: "č", count: 16))
        XCTAssertEqual(hello.name.utf8.count, 32)
    }

    func testEncodeSamplesRejectsOutOfRangeCounts() {
        XCTAssertThrowsError(try WireProtocol.encodeSamples([], seq: 0))

        let one = SyntheticMotionGenerator.sample(at: 10.0, startTime: 0.0)
        let seventeen = Array(repeating: one, count: 17)
        XCTAssertThrowsError(try WireProtocol.encodeSamples(seventeen, seq: 0))
    }

    func testDecodeIgnoresCountOnControlPacketsAndUnknownFlags() throws {
        var ping = WireProtocol.encodePing(frameT0: 99, seq: 5, flags: WireProtocol.Flags(rawValue: 0x80))
        ping[6] = 7 // non-zero count on PING must be accepted
        let decoded = try WireProtocol.decode(ping)
        guard case .ping(let packet) = decoded else {
            return XCTFail("Expected PING packet")
        }
        XCTAssertEqual(packet.frameT0, 99)
        XCTAssertEqual(packet.header.flags.rawValue, 0x80)
    }

    func testHelloDecodesInvalidUTF8WithReplacement() throws {
        var hello = WireProtocol.encodeHello(rateHz: 100.0, name: "ok", seq: 1)
        // Put invalid UTF-8 byte 0xFF inside name field.
        hello[16] = 0x41 // 'A'
        hello[17] = 0xFF
        hello[18] = 0x42 // 'B'
        let decoded = try WireProtocol.decode(hello)
        guard case .hello(let packet) = decoded else {
            return XCTFail("Expected HELLO packet")
        }
        XCTAssertEqual(packet.name, "A\u{FFFD}B")
    }

    // MARK: - Stats and endpoint tests

    func testStreamStatsRateAndUnresponsiveThreshold() {
        let tracker = StreamStatsTracker(windowSeconds: 1.0)
        tracker.reset(startedAt: 100.0)

        for i in 0..<100 {
            tracker.recordSentPacket(sampleCount: 1, at: 100.0 + Double(i) * 0.01)
        }

        let snap1 = tracker.snapshot(at: 101.0, isRunning: true)
        XCTAssertEqual(snap1.totalSamples, 100)
        XCTAssertEqual(snap1.totalPackets, 100)
        XCTAssertEqual(snap1.sampleRateHz, 100.0, accuracy: 2.0)
        XCTAssertFalse(snap1.isFrameUnresponsive)

        // > 2 s after start with no PONG -> unresponsive
        let snap2 = tracker.snapshot(at: 102.5, isRunning: true)
        XCTAssertTrue(snap2.isFrameUnresponsive)

        // Receiving PONG clears unresponsive state and records turnaround
        tracker.recordPong(phoneRx: 102.600, phoneTx: 102.60025, at: 102.60025)
        let snap3 = tracker.snapshot(at: 103.0, isRunning: true)
        XCTAssertFalse(snap3.isFrameUnresponsive)
        XCTAssertEqual(snap3.pongCount, 1)
        XCTAssertEqual(snap3.lastPongTurnaroundMs ?? -1, 0.25, accuracy: 0.01)

        // > 2 s after last PONG -> unresponsive again
        let snap4 = tracker.snapshot(at: 105.0, isRunning: true)
        XCTAssertTrue(snap4.isFrameUnresponsive)
    }

    func testManualEndpointParser() {
        XCTAssertEqual(
            UDPStreamer.parseManualEndpoint(hostString: "192.168.0.115")?.displayLabel,
            "192.168.0.115:38800"
        )
        XCTAssertEqual(
            UDPStreamer.parseManualEndpoint(hostString: "127.0.0.1:40000")?.displayLabel,
            "127.0.0.1:40000"
        )
        XCTAssertEqual(
            UDPStreamer.parseManualEndpoint(hostString: "::1")?.displayLabel,
            "[::1]:38800"
        )
        XCTAssertEqual(
            UDPStreamer.parseManualEndpoint(hostString: "[::1]:39000")?.displayLabel,
            "[::1]:39000"
        )
        XCTAssertNil(UDPStreamer.parseManualEndpoint(hostString: "   "))
        XCTAssertNil(UDPStreamer.parseManualEndpoint(hostString: "127.0.0.1:0"))
        XCTAssertNil(UDPStreamer.parseManualEndpoint(hostString: "127.0.0.1:99999"))
        XCTAssertNil(UDPStreamer.parseManualEndpoint(hostString: "[::1"))
    }

    func testSyntheticMotionProducesNormalizedQuaternionAndUnitGravity() {
        let sample = SyntheticMotionGenerator.sample(at: 50.37, startTime: 50.0)
        let qNorm = sqrt(
            sample.quatX * sample.quatX
                + sample.quatY * sample.quatY
                + sample.quatZ * sample.quatZ
                + sample.quatW * sample.quatW
        )
        let gNorm = sqrt(
            sample.gravX * sample.gravX
                + sample.gravY * sample.gravY
                + sample.gravZ * sample.gravZ
        )
        XCTAssertEqual(qNorm, 1.0, accuracy: 1e-5)
        XCTAssertEqual(gNorm, 1.0, accuracy: 1e-5)
        XCTAssertTrue(sample.rotX.isFinite && sample.rotY.isFinite && sample.rotZ.isFinite)
    }

    func testSyntheticMotionBodyFrameGyroMatchesQuaternionDerivative() {
        let t0 = 50.73
        let dt = 0.002
        let s0 = SyntheticMotionGenerator.sample(at: t0, startTime: 50.0)
        let s1 = SyntheticMotionGenerator.sample(at: t0 + dt, startTime: 50.0)

        // Body-frame integration: q_pred = normalize(q0 + 0.5 * dt * (q0 ⊗ (wx, wy, wz, 0)))
        let qx = Double(s0.quatX), qy = Double(s0.quatY), qz = Double(s0.quatZ), qw = Double(s0.quatW)
        let wx = Double(s0.rotX), wy = Double(s0.rotY), wz = Double(s0.rotZ)

        let dqx = 0.5 * (qw * wx + qy * wz - qz * wy)
        let dqy = 0.5 * (qw * wy - qx * wz + qz * wx)
        let dqz = 0.5 * (qw * wz + qx * wy - qy * wx)
        let dqw = 0.5 * (-qx * wx - qy * wy - qz * wz)

        let px = qx + dt * dqx
        let py = qy + dt * dqy
        let pz = qz + dt * dqz
        let pw = qw + dt * dqw
        let norm = sqrt(px * px + py * py + pz * pz + pw * pw)

        XCTAssertEqual(px / norm, Double(s1.quatX), accuracy: 1e-4)
        XCTAssertEqual(py / norm, Double(s1.quatY), accuracy: 1e-4)
        XCTAssertEqual(pz / norm, Double(s1.quatZ), accuracy: 1e-4)
        XCTAssertEqual(pw / norm, Double(s1.quatW), accuracy: 1e-4)
    }

    // MARK: - Helpers

    private func loadVectorFile() throws -> VectorFile {
        let bundle = Bundle(for: type(of: self))
        let url = try XCTUnwrap(
            bundle.url(forResource: "imu_v1_vectors", withExtension: "json"),
            "Missing imu_v1_vectors.json in test bundle"
        )
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(VectorFile.self, from: data)
    }

    private func decodeHex(_ hex: String) throws -> Data {
        XCTAssertEqual(hex.count % 2, 0)
        var bytes: [UInt8] = []
        bytes.reserveCapacity(hex.count / 2)
        var index = hex.startIndex
        while index < hex.endIndex {
            let next = hex.index(index, offsetBy: 2)
            let byteString = hex[index..<next]
            guard let byte = UInt8(byteString, radix: 16) else {
                throw NSError(domain: "WireProtocolTests", code: 1)
            }
            bytes.append(byte)
            index = next
        }
        return Data(bytes)
    }
}

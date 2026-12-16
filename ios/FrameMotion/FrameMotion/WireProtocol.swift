import Foundation

/// Single canonical encoder and decoder for the FrameMotion IMU wire protocol v1.
///
/// All multi-byte integers and IEEE 754 floating-point values are encoded
/// little-endian without alignment assumptions. Nothing outside this file
/// packs or unpacks wire bytes.
enum WireProtocol {
    static let magic: [UInt8] = [0x46, 0x4D, 0x49, 0x4D] // ASCII "FMIM"
    static let version: UInt8 = 1
    static let defaultPort: UInt16 = 38800
    static let bonjourServiceType = "_fipimu._udp"

    static let headerSize = 12
    static let sampleSize = 60
    static let maxSamplesPerPacket = 16
    static let pingPayloadSize = 8
    static let pongPayloadSize = 24
    static let helloRateSize = 4
    static let helloNameSize = 32
    static let helloPayloadSize = helloRateSize + helloNameSize

    static let pingPacketSize = headerSize + pingPayloadSize
    static let pongPacketSize = headerSize + pongPayloadSize
    static let helloPacketSize = headerSize + helloPayloadSize

    enum PacketType: UInt8, Equatable, Sendable {
        case samples = 1
        case ping = 2
        case pong = 3
        case hello = 4
    }

    struct Flags: OptionSet, Equatable, Sendable {
        let rawValue: UInt8

        /// Bit 0: sample/stream originates from the synthetic generator.
        static let synthetic = Flags(rawValue: 1 << 0)
    }

    struct Header: Equatable, Sendable {
        let version: UInt8
        let type: PacketType
        let count: UInt8
        let flags: Flags
        let seq: UInt32
    }

    struct IMUSample: Equatable, Sendable {
        /// Seconds since boot (`CMDeviceMotion.timestamp` / `MotionClock.now()`).
        let t: Double
        /// Rotation rate in rad/s (device frame).
        let rotX: Float
        let rotY: Float
        let rotZ: Float
        /// Gravity vector in g (device frame).
        let gravX: Float
        let gravY: Float
        let gravZ: Float
        /// User acceleration in g (device frame).
        let userAccX: Float
        let userAccY: Float
        let userAccZ: Float
        /// Attitude quaternion (xArbitraryCorrectedZVertical).
        let quatX: Float
        let quatY: Float
        let quatZ: Float
        let quatW: Float
    }

    struct PingPacket: Equatable, Sendable {
        let header: Header
        let frameT0: Int64
    }

    struct PongPacket: Equatable, Sendable {
        let header: Header
        let frameT0: Int64
        let phoneRx: Double
        let phoneTx: Double
    }

    struct HelloPacket: Equatable, Sendable {
        let header: Header
        let rateHz: Float
        let name: String
    }

    enum DecodedPacket: Equatable, Sendable {
        case samples(header: Header, samples: [IMUSample])
        case ping(PingPacket)
        case pong(PongPacket)
        case hello(HelloPacket)
    }

    enum ProtocolError: Error, Equatable, Sendable {
        case truncated(expectedAtLeast: Int, actual: Int)
        case invalidMagic
        case unsupportedVersion(UInt8)
        case unknownPacketType(UInt8)
        case invalidSampleCount(Int)
        case invalidPayloadLength(expected: Int, actual: Int)
    }

    // MARK: - Encoding

    static func encodeSamples(
        _ samples: [IMUSample],
        seq: UInt32,
        flags: Flags = []
    ) throws -> Data {
        guard (1...maxSamplesPerPacket).contains(samples.count) else {
            throw ProtocolError.invalidSampleCount(samples.count)
        }
        var data = Data(capacity: headerSize + samples.count * sampleSize)
        appendHeader(
            to: &data,
            type: .samples,
            count: UInt8(samples.count),
            flags: flags,
            seq: seq
        )
        for sample in samples {
            appendFloat64LE(sample.t, to: &data)
            appendFloat32LE(sample.rotX, to: &data)
            appendFloat32LE(sample.rotY, to: &data)
            appendFloat32LE(sample.rotZ, to: &data)
            appendFloat32LE(sample.gravX, to: &data)
            appendFloat32LE(sample.gravY, to: &data)
            appendFloat32LE(sample.gravZ, to: &data)
            appendFloat32LE(sample.userAccX, to: &data)
            appendFloat32LE(sample.userAccY, to: &data)
            appendFloat32LE(sample.userAccZ, to: &data)
            appendFloat32LE(sample.quatX, to: &data)
            appendFloat32LE(sample.quatY, to: &data)
            appendFloat32LE(sample.quatZ, to: &data)
            appendFloat32LE(sample.quatW, to: &data)
        }
        return data
    }

    static func encodePing(
        frameT0: Int64,
        seq: UInt32,
        flags: Flags = []
    ) -> Data {
        var data = Data(capacity: pingPacketSize)
        appendHeader(to: &data, type: .ping, count: 0, flags: flags, seq: seq)
        appendInt64LE(frameT0, to: &data)
        return data
    }

    static func encodePong(
        frameT0: Int64,
        phoneRx: Double,
        phoneTx: Double,
        seq: UInt32,
        flags: Flags = []
    ) -> Data {
        var data = Data(capacity: pongPacketSize)
        appendHeader(to: &data, type: .pong, count: 0, flags: flags, seq: seq)
        appendInt64LE(frameT0, to: &data)
        appendFloat64LE(phoneRx, to: &data)
        appendFloat64LE(phoneTx, to: &data)
        return data
    }

    static func encodeHello(
        rateHz: Float,
        name: String,
        seq: UInt32,
        flags: Flags = []
    ) -> Data {
        var data = Data(capacity: helloPacketSize)
        appendHeader(to: &data, type: .hello, count: 0, flags: flags, seq: seq)
        appendFloat32LE(rateHz, to: &data)
        data.append(contentsOf: encodeFixedUTF8(name, maxBytes: helloNameSize))
        return data
    }

    // MARK: - Decoding

    static func decode(_ data: Data) throws -> DecodedPacket {
        let bytes = [UInt8](data)
        guard bytes.count >= headerSize else {
            throw ProtocolError.truncated(expectedAtLeast: headerSize, actual: bytes.count)
        }
        guard bytes[0] == magic[0],
              bytes[1] == magic[1],
              bytes[2] == magic[2],
              bytes[3] == magic[3] else {
            throw ProtocolError.invalidMagic
        }

        let versionByte = bytes[4]
        guard versionByte == version else {
            throw ProtocolError.unsupportedVersion(versionByte)
        }

        let typeByte = bytes[5]
        guard let packetType = PacketType(rawValue: typeByte) else {
            throw ProtocolError.unknownPacketType(typeByte)
        }

        let count = bytes[6]
        let flags = Flags(rawValue: bytes[7])
        let seq = readUInt32LE(bytes, offset: 8)
        let header = Header(
            version: versionByte,
            type: packetType,
            count: count,
            flags: flags,
            seq: seq
        )

        switch packetType {
        case .samples:
            let sampleCount = Int(count)
            guard (1...maxSamplesPerPacket).contains(sampleCount) else {
                throw ProtocolError.invalidSampleCount(sampleCount)
            }
            let expectedLength = headerSize + sampleCount * sampleSize
            guard bytes.count == expectedLength else {
                throw ProtocolError.invalidPayloadLength(expected: expectedLength, actual: bytes.count)
            }
            var samples: [IMUSample] = []
            samples.reserveCapacity(sampleCount)
            var offset = headerSize
            for _ in 0..<sampleCount {
                let sample = IMUSample(
                    t: readFloat64LE(bytes, offset: offset),
                    rotX: readFloat32LE(bytes, offset: offset + 8),
                    rotY: readFloat32LE(bytes, offset: offset + 12),
                    rotZ: readFloat32LE(bytes, offset: offset + 16),
                    gravX: readFloat32LE(bytes, offset: offset + 20),
                    gravY: readFloat32LE(bytes, offset: offset + 24),
                    gravZ: readFloat32LE(bytes, offset: offset + 28),
                    userAccX: readFloat32LE(bytes, offset: offset + 32),
                    userAccY: readFloat32LE(bytes, offset: offset + 36),
                    userAccZ: readFloat32LE(bytes, offset: offset + 40),
                    quatX: readFloat32LE(bytes, offset: offset + 44),
                    quatY: readFloat32LE(bytes, offset: offset + 48),
                    quatZ: readFloat32LE(bytes, offset: offset + 52),
                    quatW: readFloat32LE(bytes, offset: offset + 56)
                )
                samples.append(sample)
                offset += sampleSize
            }
            return .samples(header: header, samples: samples)

        case .ping:
            guard bytes.count == pingPacketSize else {
                throw ProtocolError.invalidPayloadLength(expected: pingPacketSize, actual: bytes.count)
            }
            let frameT0 = readInt64LE(bytes, offset: headerSize)
            return .ping(PingPacket(header: header, frameT0: frameT0))

        case .pong:
            guard bytes.count == pongPacketSize else {
                throw ProtocolError.invalidPayloadLength(expected: pongPacketSize, actual: bytes.count)
            }
            let frameT0 = readInt64LE(bytes, offset: headerSize)
            let phoneRx = readFloat64LE(bytes, offset: headerSize + 8)
            let phoneTx = readFloat64LE(bytes, offset: headerSize + 16)
            return .pong(PongPacket(header: header, frameT0: frameT0, phoneRx: phoneRx, phoneTx: phoneTx))

        case .hello:
            guard bytes.count == helloPacketSize else {
                throw ProtocolError.invalidPayloadLength(expected: helloPacketSize, actual: bytes.count)
            }
            let rateHz = readFloat32LE(bytes, offset: headerSize)
            let nameSlice = bytes[(headerSize + helloRateSize)..<helloPacketSize]
            var end = nameSlice.endIndex
            while end > nameSlice.startIndex && nameSlice[end - 1] == 0 {
                end -= 1
            }
            let name = String(decoding: nameSlice[nameSlice.startIndex..<end], as: UTF8.self)
            return .hello(HelloPacket(header: header, rateHz: rateHz, name: name))
        }
    }

    // MARK: - Private byte helpers (alignment-safe little-endian)

    private static func appendHeader(
        to data: inout Data,
        type: PacketType,
        count: UInt8,
        flags: Flags,
        seq: UInt32
    ) {
        data.append(contentsOf: magic)
        data.append(version)
        data.append(type.rawValue)
        data.append(count)
        data.append(flags.rawValue)
        appendUInt32LE(seq, to: &data)
    }

    private static func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        data.append(UInt8(truncatingIfNeeded: value))
        data.append(UInt8(truncatingIfNeeded: value >> 8))
        data.append(UInt8(truncatingIfNeeded: value >> 16))
        data.append(UInt8(truncatingIfNeeded: value >> 24))
    }

    private static func appendUInt64LE(_ value: UInt64, to data: inout Data) {
        for shift in stride(from: 0, to: 64, by: 8) {
            data.append(UInt8(truncatingIfNeeded: value >> shift))
        }
    }

    private static func appendInt64LE(_ value: Int64, to data: inout Data) {
        appendUInt64LE(UInt64(bitPattern: value), to: &data)
    }

    private static func appendFloat32LE(_ value: Float, to data: inout Data) {
        appendUInt32LE(value.bitPattern, to: &data)
    }

    private static func appendFloat64LE(_ value: Double, to data: inout Data) {
        appendUInt64LE(value.bitPattern, to: &data)
    }

    private static func readUInt32LE(_ bytes: [UInt8], offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }

    private static func readUInt64LE(_ bytes: [UInt8], offset: Int) -> UInt64 {
        var result: UInt64 = 0
        for i in 0..<8 {
            result |= UInt64(bytes[offset + i]) << (UInt64(i) * 8)
        }
        return result
    }

    private static func readInt64LE(_ bytes: [UInt8], offset: Int) -> Int64 {
        Int64(bitPattern: readUInt64LE(bytes, offset: offset))
    }

    private static func readFloat32LE(_ bytes: [UInt8], offset: Int) -> Float {
        Float(bitPattern: readUInt32LE(bytes, offset: offset))
    }

    private static func readFloat64LE(_ bytes: [UInt8], offset: Int) -> Double {
        Double(bitPattern: readUInt64LE(bytes, offset: offset))
    }

    /// Encodes a string into a fixed-size UTF-8 buffer, truncating cleanly on
    /// Unicode scalar boundaries and zero-padding the remainder.
    static func encodeFixedUTF8(_ string: String, maxBytes: Int) -> [UInt8] {
        var buffer = [UInt8](repeating: 0, count: maxBytes)
        var written = 0
        for scalar in string.unicodeScalars {
            let encoded = Array(String(scalar).utf8)
            if written + encoded.count > maxBytes {
                break
            }
            for byte in encoded {
                buffer[written] = byte
                written += 1
            }
        }
        return buffer
    }
}

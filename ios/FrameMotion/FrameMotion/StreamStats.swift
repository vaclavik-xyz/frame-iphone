import Foundation

/// Immutable snapshot of live streaming metrics computed by `StreamStatsTracker`.
struct StreamStatsSnapshot: Equatable, Sendable {
    let sampleRateHz: Double
    let packetRateHz: Double
    let totalSamples: UInt64
    let totalPackets: UInt64
    let pongCount: UInt64
    let lastPongTurnaroundMs: Double?
    let secondsSinceLastPong: Double?
    let isFrameUnresponsive: Bool

    static let empty = StreamStatsSnapshot(
        sampleRateHz: 0,
        packetRateHz: 0,
        totalSamples: 0,
        totalPackets: 0,
        pongCount: 0,
        lastPongTurnaroundMs: nil,
        secondsSinceLastPong: nil,
        isFrameUnresponsive: false
    )
}

/// Single canonical tracker and formatter for streaming rates, PONG timing,
/// and Frame responsiveness.
final class StreamStatsTracker {
    /// No PONG received for longer than this threshold flags the Frame as unresponsive.
    static let unresponsiveThresholdSeconds: TimeInterval = 2.0

    private struct PacketEvent {
        let timestamp: TimeInterval
        let sampleCount: Int
    }

    private let windowSeconds: TimeInterval
    private var events: [PacketEvent] = []
    private var startedAt: TimeInterval?
    private var totalSamples: UInt64 = 0
    private var totalPackets: UInt64 = 0
    private var pongCount: UInt64 = 0
    private var lastPongAt: TimeInterval?
    private var lastPongTurnaroundMs: Double?

    init(windowSeconds: TimeInterval = 1.0) {
        self.windowSeconds = max(0.25, windowSeconds)
    }

    func reset(startedAt: TimeInterval? = nil) {
        events.removeAll(keepingCapacity: true)
        self.startedAt = startedAt
        totalSamples = 0
        totalPackets = 0
        pongCount = 0
        lastPongAt = nil
        lastPongTurnaroundMs = nil
    }

    func recordSentPacket(sampleCount: Int, at timestamp: TimeInterval = MotionClock.now()) {
        if startedAt == nil {
            startedAt = timestamp
        }
        let clampedSamples = max(0, sampleCount)
        events.append(PacketEvent(timestamp: timestamp, sampleCount: clampedSamples))
        totalPackets &+= 1
        totalSamples &+= UInt64(clampedSamples)
        prune(now: timestamp)
    }

    func recordPong(phoneRx: Double, phoneTx: Double, at timestamp: TimeInterval = MotionClock.now()) {
        pongCount &+= 1
        lastPongAt = timestamp
        lastPongTurnaroundMs = max(0, (phoneTx - phoneRx) * 1000.0)
    }

    func snapshot(at now: TimeInterval = MotionClock.now(), isRunning: Bool) -> StreamStatsSnapshot {
        prune(now: now)

        let sampleRateHz: Double
        let packetRateHz: Double
        if let start = startedAt, isRunning {
            let elapsed = max(0.0, now - start)
            // Avoid an artificial 1000 Hz spike during the first few milliseconds.
            let denominator = min(windowSeconds, max(elapsed, 0.1))
            let windowSamples = events.reduce(0) { $0 + $1.sampleCount }
            sampleRateHz = Double(windowSamples) / denominator
            packetRateHz = Double(events.count) / denominator
        } else {
            sampleRateHz = 0
            packetRateHz = 0
        }

        let secondsSinceLastPong = lastPongAt.map { max(0.0, now - $0) }
        let isFrameUnresponsive: Bool
        if isRunning {
            if let age = secondsSinceLastPong {
                isFrameUnresponsive = age > Self.unresponsiveThresholdSeconds
            } else if let start = startedAt {
                isFrameUnresponsive = (now - start) > Self.unresponsiveThresholdSeconds
            } else {
                isFrameUnresponsive = false
            }
        } else {
            isFrameUnresponsive = false
        }

        return StreamStatsSnapshot(
            sampleRateHz: sampleRateHz,
            packetRateHz: packetRateHz,
            totalSamples: totalSamples,
            totalPackets: totalPackets,
            pongCount: pongCount,
            lastPongTurnaroundMs: lastPongTurnaroundMs,
            secondsSinceLastPong: secondsSinceLastPong,
            isFrameUnresponsive: isFrameUnresponsive
        )
    }

    private func prune(now: TimeInterval) {
        let cutoff = now - windowSeconds
        if let firstValid = events.firstIndex(where: { $0.timestamp >= cutoff }) {
            if firstValid > 0 {
                events.removeFirst(firstValid)
            }
        } else {
            events.removeAll(keepingCapacity: true)
        }
    }

    // MARK: - Canonical Czech display formatting

    private static let czechLocale = Locale(identifier: "cs_CZ")

    /// Plain-language rate for the main screen ("100 měření/s").
    static func formatHumanRate(_ hz: Double) -> String {
        let rounded = Int(hz.rounded())
        return "\(rounded) měření/s"
    }

    /// Technical sample rate for the details section ("100,0 Hz").
    static func formatHz(_ hz: Double) -> String {
        String(format: "%.1f Hz", locale: czechLocale, hz)
    }

    /// Technical packet rate for the details section ("100,0 pkt/s").
    static func formatPacketsPerSecond(_ pps: Double) -> String {
        String(format: "%.1f pkt/s", locale: czechLocale, pps)
    }

    /// Millisecond timing for the details section ("0,14 ms").
    static func formatMilliseconds(_ ms: Double) -> String {
        String(format: "%.2f ms", locale: czechLocale, ms)
    }

    /// Seconds age for the details section ("0,4 s").
    static func formatSeconds(_ seconds: Double) -> String {
        String(format: "%.1f s", locale: czechLocale, seconds)
    }

    /// Integer counter with Czech grouping separator ("1 240").
    static func formatCount(_ count: UInt64) -> String {
        let formatter = NumberFormatter()
        formatter.locale = czechLocale
        formatter.numberStyle = .decimal
        return formatter.string(from: NSNumber(value: count)) ?? "\(count)"
    }
}

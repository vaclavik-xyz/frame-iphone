import Foundation
import Network

/// Connection state exposed by `UDPStreamer`.
enum StreamConnectionState: Equatable, Sendable {
    case stopped
    case connecting
    case ready
    case waiting
    case permissionDenied
    case failed
}

/// Bidirectional UDP transport over `NWConnection`.
///
/// Sends SAMPLES immediately as they arrive (batching up to 16 samples only
/// when catching up behind an in-flight send), transmits HELLO once per second,
/// and receives PING datagrams on the same UDP connection to reply immediately
/// with PONG.
final class UDPStreamer {
    private static let maxPendingSamples = 64

    struct Callbacks {
        var onStateChange: (StreamConnectionState) -> Void = { _ in }
        var onPacketSent: (_ sampleCount: Int, _ timestamp: TimeInterval) -> Void = { _, _ in }
        var onPongSent: (_ phoneRx: Double, _ phoneTx: Double, _ timestamp: TimeInterval) -> Void = { _, _, _ in }
    }

    private let queue = DispatchQueue(
        label: "xyz.vaclavik.framemotion.udp",
        qos: .userInteractive
    )
    private var connection: NWConnection?
    private var helloTimer: DispatchSourceTimer?
    private var seq: UInt32 = 0
    private var pendingSamples: [WireProtocol.IMUSample] = []
    private var sendInFlight = false
    private var isSynthetic = false
    private var deviceName = "FrameMotion"
    private var helloRateHz: Float = 100.0
    private var callbacks = Callbacks()

    /// Parses a manually entered host/IP (optionally with `:port` or `[ipv6]:port`).
    static func parseManualEndpoint(
        hostString: String,
        defaultPort: UInt16 = WireProtocol.defaultPort
    ) -> (endpoint: NWEndpoint, displayLabel: String)? {
        let trimmed = hostString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        let hostPart: String
        let portValue: UInt16

        if trimmed.hasPrefix("[") {
            // Bracketed IPv6, e.g. [::1] or [::1]:38800
            guard let closeBracket = trimmed.firstIndex(of: "]") else { return nil }
            hostPart = String(trimmed[trimmed.index(after: trimmed.startIndex)..<closeBracket])
            let remainder = trimmed[trimmed.index(after: closeBracket)...]
            if remainder.isEmpty {
                portValue = defaultPort
            } else if remainder.hasPrefix(":"),
                      let parsed = UInt16(remainder.dropFirst()),
                      parsed > 0 {
                portValue = parsed
            } else {
                return nil
            }
        } else {
            let colonCount = trimmed.filter { $0 == ":" }.count
            if colonCount == 1, let colonIndex = trimmed.firstIndex(of: ":") {
                let candidateHost = String(trimmed[..<colonIndex])
                let candidatePort = trimmed[trimmed.index(after: colonIndex)...]
                guard !candidateHost.isEmpty,
                      let parsed = UInt16(candidatePort),
                      parsed > 0 else {
                    return nil
                }
                hostPart = candidateHost
                portValue = parsed
            } else {
                // Bare hostname, IPv4, or unbracketed IPv6
                hostPart = trimmed
                portValue = defaultPort
            }
        }

        guard !hostPart.isEmpty, let nwPort = NWEndpoint.Port(rawValue: portValue) else {
            return nil
        }
        let endpoint = NWEndpoint.hostPort(host: NWEndpoint.Host(hostPart), port: nwPort)
        let label = hostPart.contains(":") ? "[\(hostPart)]:\(portValue)" : "\(hostPart):\(portValue)"
        return (endpoint, label)
    }

    func start(
        endpoint: NWEndpoint,
        deviceName: String,
        isSynthetic: Bool,
        initialRateHz: Float,
        callbacks: Callbacks
    ) {
        queue.async { [weak self] in
            guard let self else { return }
            self.stopOnQueue(notify: false)

            self.callbacks = callbacks
            self.deviceName = deviceName
            self.isSynthetic = isSynthetic
            self.helloRateHz = initialRateHz
            self.seq = 0
            self.pendingSamples.removeAll(keepingCapacity: true)
            self.sendInFlight = false

            let params = NWParameters.udp
            params.serviceClass = .interactiveVideo
            let conn = NWConnection(to: endpoint, using: params)
            self.connection = conn

            conn.stateUpdateHandler = { [weak self] state in
                guard let self, self.connection === conn else { return }
                switch state {
                case .preparing, .setup:
                    self.callbacks.onStateChange(.connecting)
                case .ready:
                    self.callbacks.onStateChange(.ready)
                    self.flushSamplesIfReady()
                case .waiting(let error):
                    if BonjourBrowser.isLocalNetworkDenied(error) {
                        self.callbacks.onStateChange(.permissionDenied)
                    } else {
                        self.callbacks.onStateChange(.waiting)
                    }
                case .failed(let error):
                    if BonjourBrowser.isLocalNetworkDenied(error) {
                        self.callbacks.onStateChange(.permissionDenied)
                    } else {
                        self.callbacks.onStateChange(.failed)
                    }
                case .cancelled:
                    self.callbacks.onStateChange(.stopped)
                @unknown default:
                    break
                }
            }

            self.callbacks.onStateChange(.connecting)
            conn.start(queue: self.queue)
            self.armReceive(on: conn)
            self.startHelloTimer()
        }
    }

    func stop() {
        queue.async { [weak self] in
            self?.stopOnQueue(notify: true)
        }
    }

    func updateMode(isSynthetic: Bool) {
        queue.async { [weak self] in
            self?.isSynthetic = isSynthetic
        }
    }

    func updateHelloRateHz(_ rateHz: Float) {
        queue.async { [weak self] in
            guard let self, rateHz.isFinite, rateHz >= 0 else { return }
            self.helloRateHz = rateHz
        }
    }

    func enqueueSample(_ sample: WireProtocol.IMUSample) {
        queue.async { [weak self] in
            guard let self, self.connection != nil else { return }
            if self.pendingSamples.count >= Self.maxPendingSamples {
                self.pendingSamples.removeFirst(self.pendingSamples.count - Self.maxPendingSamples + 1)
            }
            self.pendingSamples.append(sample)
            self.flushSamplesIfReady()
        }
    }

    // MARK: - Private (all called strictly on `queue`)

    private var currentFlags: WireProtocol.Flags {
        isSynthetic ? [.synthetic] : []
    }

    private func nextSeq() -> UInt32 {
        let current = seq
        seq &+= 1
        return current
    }

    private func stopOnQueue(notify: Bool) {
        helloTimer?.setEventHandler {}
        helloTimer?.cancel()
        helloTimer = nil

        if let conn = connection {
            conn.stateUpdateHandler = nil
            conn.cancel()
        }
        connection = nil
        pendingSamples.removeAll(keepingCapacity: false)
        sendInFlight = false
        if notify {
            callbacks.onStateChange(.stopped)
        }
    }

    private func flushSamplesIfReady() {
        guard let conn = connection, !sendInFlight, !pendingSamples.isEmpty else {
            return
        }
        let batchCount = min(pendingSamples.count, WireProtocol.maxSamplesPerPacket)
        let batch = Array(pendingSamples.prefix(batchCount))
        pendingSamples.removeFirst(batchCount)

        let packetSeq = nextSeq()
        guard let payload = try? WireProtocol.encodeSamples(batch, seq: packetSeq, flags: currentFlags) else {
            return
        }

        sendInFlight = true
        let sentAt = MotionClock.now()
        callbacks.onPacketSent(batchCount, sentAt)

        conn.send(content: payload, completion: .contentProcessed { [weak self] error in
            guard let self, self.connection === conn else { return }
            self.sendInFlight = false
            if let error, BonjourBrowser.isLocalNetworkDenied(error) {
                self.callbacks.onStateChange(.permissionDenied)
                return
            }
            if !self.pendingSamples.isEmpty {
                self.flushSamplesIfReady()
            }
        })
    }

    private func startHelloTimer() {
        helloTimer?.cancel()
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .seconds(1), leeway: .milliseconds(50))
        timer.setEventHandler { [weak self] in
            self?.sendHello()
        }
        helloTimer = timer
        timer.resume()
    }

    private func sendHello() {
        guard let conn = connection else { return }
        let payload = WireProtocol.encodeHello(
            rateHz: helloRateHz,
            name: deviceName,
            seq: nextSeq(),
            flags: currentFlags
        )
        let sentAt = MotionClock.now()
        callbacks.onPacketSent(0, sentAt)
        conn.send(content: payload, completion: .contentProcessed { [weak self] error in
            guard let self, self.connection === conn else { return }
            if let error, BonjourBrowser.isLocalNetworkDenied(error) {
                self.callbacks.onStateChange(.permissionDenied)
            }
        })
    }

    private func armReceive(on conn: NWConnection) {
        conn.receiveMessage { [weak self] content, _, _, error in
            let rxTime = MotionClock.now()
            guard let self, self.connection === conn else { return }

            if let data = content, !data.isEmpty {
                self.handleIncomingDatagram(data, receivedAt: rxTime, on: conn)
            }

            if let error {
                if BonjourBrowser.isLocalNetworkDenied(error) {
                    self.callbacks.onStateChange(.permissionDenied)
                }
                if case .posix(let code) = error, code == .ECANCELED {
                    return
                }
            }
            if conn.state != .cancelled {
                self.armReceive(on: conn)
            }
        }
    }

    private func handleIncomingDatagram(_ data: Data, receivedAt rxTime: TimeInterval, on conn: NWConnection) {
        guard let decoded = try? WireProtocol.decode(data) else {
            // Drop malformed, unknown-type, or wrong-version packets silently.
            return
        }
        guard case .ping(let ping) = decoded else {
            return
        }

        let txTime = MotionClock.now()
        let pongData = WireProtocol.encodePong(
            frameT0: ping.frameT0,
            phoneRx: rxTime,
            phoneTx: txTime,
            seq: nextSeq(),
            flags: []
        )
        callbacks.onPacketSent(0, txTime)
        callbacks.onPongSent(rxTime, txTime, txTime)

        conn.send(content: pongData, completion: .contentProcessed { [weak self] error in
            guard let self, self.connection === conn else { return }
            if let error, BonjourBrowser.isLocalNetworkDenied(error) {
                self.callbacks.onStateChange(.permissionDenied)
            }
        })
    }
}

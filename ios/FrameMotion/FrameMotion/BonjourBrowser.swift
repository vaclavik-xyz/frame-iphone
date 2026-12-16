import Foundation
import Network

/// Discovered Frame receiver advertised via Bonjour (`_fipimu._udp`).
struct DiscoveredFrame: Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    let endpoint: NWEndpoint

    static func == (lhs: DiscoveredFrame, rhs: DiscoveredFrame) -> Bool {
        lhs.id == rhs.id && lhs.name == rhs.name
    }
}

/// High-level state of Bonjour discovery for the UI.
enum DiscoveryState: Equatable, Sendable {
    case idle
    case searching
    case found
    case notFound
    case permissionDenied
}

/// Browses the local network for `_fipimu._udp` services using `NWBrowser`.
final class BonjourBrowser {
    /// Apple DNS-SD `kDNSServiceErr_PolicyDenied` (-65570), raised on iOS when
    /// Local Network privacy permission is denied.
    private static let dnsPolicyDeniedCode: Int32 = -65570
    private static let searchTimeoutSeconds: TimeInterval = 5.0

    private let queue = DispatchQueue(label: "xyz.vaclavik.framemotion.bonjour")
    private var browser: NWBrowser?
    private var timeoutWorkItem: DispatchWorkItem?
    private var discovered: [DiscoveredFrame] = []

    var onUpdate: (([DiscoveredFrame], DiscoveryState) -> Void)?

    func start() {
        queue.async { [weak self] in
            self?.startOnQueue()
        }
    }

    func stop() {
        queue.async { [weak self] in
            self?.stopOnQueue(emitIdle: true)
        }
    }

    func restart() {
        queue.async { [weak self] in
            guard let self else { return }
            self.stopOnQueue(emitIdle: false)
            self.startOnQueue()
        }
    }

    private func startOnQueue() {
        stopOnQueue(emitIdle: false)
        discovered = []
        emit(state: .searching)

        let descriptor = NWBrowser.Descriptor.bonjour(
            type: WireProtocol.bonjourServiceType,
            domain: nil
        )
        let params = NWParameters.udp
        params.includePeerToPeer = false
        let browser = NWBrowser(for: descriptor, using: params)

        browser.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .failed(let error), .waiting(let error):
                if Self.isLocalNetworkDenied(error) {
                    self.cancelTimeout()
                    self.emit(state: .permissionDenied)
                }
            default:
                break
            }
        }

        browser.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self else { return }
            let frames: [DiscoveredFrame] = results.compactMap { result in
                guard case .service(let name, let type, let domain, _) = result.endpoint else {
                    return nil
                }
                let id = "\(name).\(type)\(domain)"
                return DiscoveredFrame(id: id, name: name, endpoint: result.endpoint)
            }.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }

            self.discovered = frames
            if !frames.isEmpty {
                self.cancelTimeout()
                self.emit(state: .found)
            } else if self.timeoutWorkItem == nil {
                self.emit(state: .notFound)
            } else {
                self.emit(state: .searching)
            }
        }

        self.browser = browser
        scheduleTimeout()
        browser.start(queue: queue)
    }

    private func stopOnQueue(emitIdle: Bool) {
        cancelTimeout()
        browser?.stateUpdateHandler = nil
        browser?.browseResultsChangedHandler = nil
        browser?.cancel()
        browser = nil
        if emitIdle {
            emit(state: .idle)
        }
    }

    private func scheduleTimeout() {
        cancelTimeout()
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.timeoutWorkItem = nil
            if self.discovered.isEmpty {
                self.emit(state: .notFound)
            }
        }
        timeoutWorkItem = item
        queue.asyncAfter(deadline: .now() + Self.searchTimeoutSeconds, execute: item)
    }

    private func cancelTimeout() {
        timeoutWorkItem?.cancel()
        timeoutWorkItem = nil
    }

    private func emit(state: DiscoveryState) {
        let frames = discovered
        let handler = onUpdate
        handler?(frames, state)
    }

    static func isLocalNetworkDenied(_ error: NWError) -> Bool {
        switch error {
        case .dns(let code):
            return code == dnsPolicyDeniedCode
        case .posix(let code):
            return code == .EPERM || code == .EACCES
        default:
            return false
        }
    }
}

import CoreMotion
import Foundation
import Network
import SwiftUI
import UIKit

/// Canonical screen state derived in one place for `ContentView`.
enum ScreenStatus: Equatable {
    case permissionDeniedLocalNetwork
    case permissionDeniedMotion
    case motionUnavailableOnDevice
    case invalidManualAddress
    case searching
    case notFound
    case readyToSend(targetLabel: String, isSynthetic: Bool)
    case sending(rateHz: Double, targetLabel: String, isSynthetic: Bool)
    case sendingInBackground(rateHz: Double, targetLabel: String, isSynthetic: Bool)
    case frameUnresponsive(rateHz: Double, targetLabel: String, isSynthetic: Bool)
}

/// App lifecycle state mirrored from SwiftUI `ScenePhase`.
enum AppForegroundState: Equatable {
    case foreground
    case inactive
    case background
}

/// Parsed launch arguments and environment overrides for headless/Simulator runs.
struct LaunchConfiguration {
    let autostart: Bool
    let hostOverride: String?
    let portOverride: UInt16
    let syntheticOverride: Bool?
    let previewState: String?
    let detailsOpen: Bool

    static func current(
        arguments: [String] = ProcessInfo.processInfo.arguments,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> LaunchConfiguration {
        func hasFlag(_ flag: String, envKey: String) -> Bool {
            if arguments.contains(flag) {
                return true
            }
            if let value = environment[envKey]?.lowercased() {
                return ["1", "true", "yes"].contains(value)
            }
            return false
        }

        func stringArg(_ flag: String, envKey: String) -> String? {
            if let index = arguments.firstIndex(of: flag), index + 1 < arguments.count {
                let value = arguments[index + 1]
                if !value.hasPrefix("-") {
                    return value
                }
            }
            if let envValue = environment[envKey], !envValue.isEmpty {
                return envValue
            }
            return nil
        }

        let autostart = hasFlag("-autostart", envKey: "FM_AUTOSTART")
        let hostOverride = stringArg("-host", envKey: "FM_HOST")
        let portString = stringArg("-port", envKey: "FM_PORT")
        let portOverride: UInt16
        if let portString, let parsed = UInt16(portString), parsed > 0 {
            portOverride = parsed
        } else {
            portOverride = WireProtocol.defaultPort
        }
        let syntheticFlag = hasFlag("-synthetic", envKey: "FM_SYNTHETIC")
        let previewState = stringArg("-preview-state", envKey: "FM_PREVIEW_STATE")
        let detailsOpen = hasFlag("-details-open", envKey: "FM_DETAILS_OPEN")

        return LaunchConfiguration(
            autostart: autostart,
            hostOverride: hostOverride,
            portOverride: portOverride,
            syntheticOverride: syntheticFlag ? true : nil,
            previewState: previewState,
            detailsOpen: detailsOpen
        )
    }
}

/// Coordinates CoreMotion, SyntheticMotionGenerator, Bonjour discovery,
/// UDP transport, background location keepalive, and live statistics.
@MainActor
final class MotionController: ObservableObject {
    private static let manualHostDefaultsKey = "FrameMotion.manualHost"
    private static let requestedMotionRateHz: Double = 200.0

    @Published var manualHost: String {
        didSet {
            if !suppressHostPersistence {
                UserDefaults.standard.set(manualHost, forKey: Self.manualHostDefaultsKey)
            }
            handleTargetChanged()
        }
    }

    @Published var isSynthetic: Bool {
        didSet {
            if isSynthetic != oldValue {
                handleModeChanged()
            }
        }
    }

    @Published var isDetailsExpanded: Bool
    @Published private(set) var isRunning = false
    @Published private(set) var discoveredFrames: [DiscoveredFrame] = []
    @Published private(set) var discoveryState: DiscoveryState = .idle
    @Published private(set) var connectionState: StreamConnectionState = .stopped
    @Published private(set) var stats: StreamStatsSnapshot = .empty
    @Published private(set) var foregroundState: AppForegroundState = .foreground
    @Published private(set) var locationPermission: LocationPermissionState = .notDetermined
    @Published private(set) var isBackgroundKeepAliveActive = false
    @Published private(set) var motionPermissionDenied = false
    @Published private(set) var motionHardwareUnavailable = false

    private let launchConfig: LaunchConfiguration
    private let motionManager = CMMotionManager()
    private let motionQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "xyz.vaclavik.framemotion.coremotion"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInteractive
        return queue
    }()
    private let syntheticGenerator = SyntheticMotionGenerator()
    private let bonjourBrowser = BonjourBrowser()
    private let udpStreamer = UDPStreamer()
    private let backgroundKeepAlive = BackgroundKeepAlive()

    private let statsLock = NSLock()
    private let statsTracker = StreamStatsTracker(windowSeconds: 1.0)
    private var uiRefreshTimer: Timer?
    private var suppressHostPersistence = false
    private var activePreviewState: String?

    init(launchConfig: LaunchConfiguration = .current()) {
        self.launchConfig = launchConfig
        self.isDetailsExpanded = launchConfig.detailsOpen
        let savedHost = UserDefaults.standard.string(forKey: Self.manualHostDefaultsKey) ?? ""
        self.suppressHostPersistence = launchConfig.hostOverride != nil
        self.manualHost = launchConfig.hostOverride ?? savedHost
        self.suppressHostPersistence = false
        self.isSynthetic = launchConfig.syntheticOverride ?? false

        configureCallbacks()

        if let previewState = launchConfig.previewState {
            applyPreviewState(previewState)
            return
        }

        refreshMotionAuthorization()
        locationPermission = backgroundKeepAlive.authorizationState
        bonjourBrowser.start()

        if launchConfig.autostart {
            DispatchQueue.main.async { [weak self] in
                self?.startStreaming()
            }
        }
    }

    // MARK: - Target resolution

    var trimmedManualHost: String {
        manualHost.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var isUsingManualHost: Bool {
        !trimmedManualHost.isEmpty
    }

    var parsedManualEndpoint: (endpoint: NWEndpoint, displayLabel: String)? {
        guard isUsingManualHost else { return nil }
        return UDPStreamer.parseManualEndpoint(
            hostString: trimmedManualHost,
            defaultPort: launchConfig.portOverride
        )
    }

    var hasInvalidManualHost: Bool {
        isUsingManualHost && parsedManualEndpoint == nil
    }

    var activeEndpoint: NWEndpoint? {
        if let manual = parsedManualEndpoint {
            return manual.endpoint
        }
        return discoveredFrames.first?.endpoint
    }

    var activeTargetDisplayName: String? {
        if let manual = parsedManualEndpoint {
            return manual.displayLabel
        }
        return discoveredFrames.first?.name
    }

    var hasLocalNetworkDenial: Bool {
        discoveryState == .permissionDenied || connectionState == .permissionDenied
    }

    var showLocationDeniedWarning: Bool {
        locationPermission.isDeniedOrRestricted
    }

    /// Single canonical derivation of the main screen's current state.
    var screenStatus: ScreenStatus {
        if hasLocalNetworkDenial {
            return .permissionDeniedLocalNetwork
        }
        if !isSynthetic && motionPermissionDenied {
            return .permissionDeniedMotion
        }
        if !isSynthetic && motionHardwareUnavailable {
            return .motionUnavailableOnDevice
        }
        if hasInvalidManualHost {
            return .invalidManualAddress
        }

        let targetLabel = activeTargetDisplayName ?? trimmedManualHost
        if isRunning {
            if stats.isFrameUnresponsive {
                return .frameUnresponsive(
                    rateHz: stats.sampleRateHz,
                    targetLabel: targetLabel,
                    isSynthetic: isSynthetic
                )
            }
            if foregroundState == .background {
                return .sendingInBackground(
                    rateHz: stats.sampleRateHz,
                    targetLabel: targetLabel,
                    isSynthetic: isSynthetic
                )
            }
            return .sending(
                rateHz: stats.sampleRateHz,
                targetLabel: targetLabel,
                isSynthetic: isSynthetic
            )
        }

        if !targetLabel.isEmpty {
            return .readyToSend(targetLabel: targetLabel, isSynthetic: isSynthetic)
        }
        if discoveryState == .notFound {
            return .notFound
        }
        return .searching
    }

    var canStartStreaming: Bool {
        if isRunning { return true }
        if hasLocalNetworkDenial { return false }
        if hasInvalidManualHost { return false }
        if !isSynthetic && (motionPermissionDenied || motionHardwareUnavailable) { return false }
        return activeEndpoint != nil
    }

    var primaryActionDisabledReason: String? {
        guard !isRunning else { return nil }
        if hasLocalNetworkDenial {
            return "Bez přístupu k místní síti nelze odesílat."
        }
        if !isSynthetic && motionPermissionDenied {
            return "Povolte přístup ke snímačům pohybu, nebo zapněte Zkušební pohyb."
        }
        if !isSynthetic && motionHardwareUnavailable {
            return "Zařízení nemá snímače pohybu. Zapněte Zkušební pohyb."
        }
        if hasInvalidManualHost {
            return "Zadaná adresa nemá platný tvar. Opravte ji a zkuste to znovu."
        }
        if activeEndpoint == nil {
            return "Nejdřív počkejte na nalezení brýlí, nebo zadejte jejich adresu ručně."
        }
        return nil
    }

    var shouldKeepScreenAwake: Bool {
        isRunning && foregroundState == .foreground
    }

    var deviceDisplayName: String {
        let name = UIDevice.current.name.trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? "FrameMotion" : name
    }

    // MARK: - User Actions

    func toggleStreaming() {
        if isRunning {
            stopStreaming()
        } else {
            startStreaming()
        }
    }

    func startStreaming() {
        guard activePreviewState == nil else { return }
        guard let endpoint = activeEndpoint else { return }

        if !isSynthetic {
            refreshMotionAuthorization()
            if motionPermissionDenied || motionHardwareUnavailable {
                return
            }
        }

        let startTime = MotionClock.now()
        withStatsLock {
            statsTracker.reset(startedAt: startTime)
        }
        stats = .empty
        isRunning = true

        let initialRate: Float = isSynthetic
            ? Float(SyntheticMotionGenerator.nominalRateHz)
            : 100.0

        var callbacks = UDPStreamer.Callbacks()
        callbacks.onStateChange = { [weak self] newState in
            Task { @MainActor [weak self] in
                self?.connectionState = newState
            }
        }
        callbacks.onPacketSent = { [weak self] sampleCount, timestamp in
            guard let self else { return }
            self.withStatsLock {
                self.statsTracker.recordSentPacket(sampleCount: sampleCount, at: timestamp)
            }
        }
        callbacks.onPongSent = { [weak self] phoneRx, phoneTx, timestamp in
            guard let self else { return }
            self.withStatsLock {
                self.statsTracker.recordPong(phoneRx: phoneRx, phoneTx: phoneTx, at: timestamp)
            }
        }

        udpStreamer.start(
            endpoint: endpoint,
            deviceName: deviceDisplayName,
            isSynthetic: isSynthetic,
            initialRateHz: initialRate,
            callbacks: callbacks
        )

        backgroundKeepAlive.start()
        startMotionSource()
        startStatsRefreshTimer()
    }

    func stopStreaming() {
        guard activePreviewState == nil else { return }
        stopMotionSource()
        backgroundKeepAlive.stop()
        udpStreamer.stop()
        stopStatsRefreshTimer()
        isRunning = false
        connectionState = .stopped
        stats = withStatsLock {
            statsTracker.snapshot(at: MotionClock.now(), isRunning: false)
        }
    }

    func retryDiscovery() {
        guard activePreviewState == nil else { return }
        bonjourBrowser.restart()
    }

    func clearManualHost() {
        manualHost = ""
    }

    func updateForegroundState(_ state: AppForegroundState) {
        guard activePreviewState == nil else { return }
        foregroundState = state
        if state == .foreground {
            refreshMotionAuthorization()
            locationPermission = backgroundKeepAlive.authorizationState
        }
    }

    func openSystemSettings() {
        guard let url = URL(string: UIApplication.openSettingsURLString) else { return }
        UIApplication.shared.open(url)
    }

    // MARK: - Private wiring

    private func configureCallbacks() {
        bonjourBrowser.onUpdate = { [weak self] frames, state in
            Task { @MainActor [weak self] in
                guard let self, self.activePreviewState == nil else { return }
                self.discoveredFrames = frames
                self.discoveryState = state
            }
        }

        backgroundKeepAlive.onAuthorizationChange = { [weak self] auth in
            Task { @MainActor [weak self] in
                guard let self, self.activePreviewState == nil else { return }
                self.locationPermission = auth
            }
        }

        backgroundKeepAlive.onActiveChange = { [weak self] active in
            Task { @MainActor [weak self] in
                guard let self, self.activePreviewState == nil else { return }
                self.isBackgroundKeepAliveActive = active
            }
        }
    }

    private func refreshMotionAuthorization() {
        let authStatus = CMMotionActivityManager.authorizationStatus()
        motionPermissionDenied = (authStatus == .denied || authStatus == .restricted)
        let hasFrame = CMMotionManager
            .availableAttitudeReferenceFrames()
            .contains(.xArbitraryCorrectedZVertical)
        motionHardwareUnavailable = !motionManager.isDeviceMotionAvailable || !hasFrame
    }

    private func startMotionSource() {
        stopMotionSource()
        if isSynthetic {
            syntheticGenerator.start { [weak self] sample in
                self?.udpStreamer.enqueueSample(sample)
            }
            return
        }

        guard motionManager.isDeviceMotionAvailable,
              CMMotionManager.availableAttitudeReferenceFrames().contains(.xArbitraryCorrectedZVertical) else {
            motionHardwareUnavailable = true
            stopStreaming()
            return
        }

        motionManager.deviceMotionUpdateInterval = 1.0 / Self.requestedMotionRateHz
        motionManager.startDeviceMotionUpdates(
            using: .xArbitraryCorrectedZVertical,
            to: motionQueue
        ) { [weak self] motion, error in
            guard let self else { return }
            if let nsError = error as NSError?,
               nsError.domain == CMErrorDomain,
               nsError.code == Int(CMErrorMotionActivityNotAuthorized.rawValue) {
                Task { @MainActor [weak self] in
                    self?.motionPermissionDenied = true
                    self?.stopStreaming()
                }
                return
            }
            guard let motion else { return }
            let q = motion.attitude.quaternion
            let sample = WireProtocol.IMUSample(
                t: motion.timestamp,
                rotX: Float(motion.rotationRate.x),
                rotY: Float(motion.rotationRate.y),
                rotZ: Float(motion.rotationRate.z),
                gravX: Float(motion.gravity.x),
                gravY: Float(motion.gravity.y),
                gravZ: Float(motion.gravity.z),
                userAccX: Float(motion.userAcceleration.x),
                userAccY: Float(motion.userAcceleration.y),
                userAccZ: Float(motion.userAcceleration.z),
                quatX: Float(q.x),
                quatY: Float(q.y),
                quatZ: Float(q.z),
                quatW: Float(q.w)
            )
            self.udpStreamer.enqueueSample(sample)
        }
    }

    private func stopMotionSource() {
        syntheticGenerator.stop()
        if motionManager.isDeviceMotionActive {
            motionManager.stopDeviceMotionUpdates()
        }
    }

    private func handleModeChanged() {
        guard activePreviewState == nil else { return }
        if isRunning {
            if !isSynthetic {
                refreshMotionAuthorization()
                if motionPermissionDenied || motionHardwareUnavailable {
                    stopStreaming()
                    return
                }
            }
            udpStreamer.updateMode(isSynthetic: isSynthetic)
            startMotionSource()
        }
    }

    private func handleTargetChanged() {
        guard activePreviewState == nil, isRunning else { return }
        if activeEndpoint != nil {
            startStreaming()
        } else {
            stopStreaming()
        }
    }

    private func startStatsRefreshTimer() {
        stopStatsRefreshTimer()
        let timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let snap = self.withStatsLock {
                    self.statsTracker.snapshot(at: MotionClock.now(), isRunning: self.isRunning)
                }
                self.stats = snap
                if snap.sampleRateHz > 0 {
                    self.udpStreamer.updateHelloRateHz(Float(snap.sampleRateHz))
                }
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        uiRefreshTimer = timer
    }

    private func stopStatsRefreshTimer() {
        uiRefreshTimer?.invalidate()
        uiRefreshTimer = nil
    }

    private func withStatsLock<T>(_ body: () -> T) -> T {
        statsLock.lock()
        defer { statsLock.unlock() }
        return body()
    }

    // MARK: - Deterministic UI preview states (for Simulator screenshot verification)

    private func applyPreviewState(_ state: String) {
        activePreviewState = state
        let sampleFrame = DiscoveredFrame(
            id: "steam-frame._fipimu._udp.local.",
            name: "Steam Frame",
            endpoint: .hostPort(host: "192.168.0.115", port: 38800)
        )

        switch state {
        case "idle":
            discoveredFrames = [sampleFrame]
            discoveryState = .found
            locationPermission = .authorizedWhenInUse
        case "searching":
            discoveredFrames = []
            discoveryState = .searching
            locationPermission = .authorizedWhenInUse
        case "not_found":
            discoveredFrames = []
            discoveryState = .notFound
            locationPermission = .authorizedWhenInUse
        case "sending":
            discoveredFrames = [sampleFrame]
            discoveryState = .found
            isRunning = true
            connectionState = .ready
            locationPermission = .authorizedWhenInUse
            isBackgroundKeepAliveActive = true
            stats = StreamStatsSnapshot(
                sampleRateHz: 100.0,
                packetRateHz: 101.2,
                totalSamples: 4820,
                totalPackets: 4870,
                pongCount: 480,
                lastPongTurnaroundMs: 0.14,
                secondsSinceLastPong: 0.1,
                isFrameUnresponsive: false
            )
        case "background":
            discoveredFrames = [sampleFrame]
            discoveryState = .found
            isRunning = true
            foregroundState = .background
            connectionState = .ready
            locationPermission = .authorizedWhenInUse
            isBackgroundKeepAliveActive = true
            stats = StreamStatsSnapshot(
                sampleRateHz: 99.6,
                packetRateHz: 100.6,
                totalSamples: 12410,
                totalPackets: 12530,
                pongCount: 1240,
                lastPongTurnaroundMs: 0.18,
                secondsSinceLastPong: 0.1,
                isFrameUnresponsive: false
            )
        case "unresponsive":
            discoveredFrames = [sampleFrame]
            discoveryState = .found
            isRunning = true
            connectionState = .ready
            locationPermission = .authorizedWhenInUse
            isBackgroundKeepAliveActive = true
            stats = StreamStatsSnapshot(
                sampleRateHz: 100.0,
                packetRateHz: 101.0,
                totalSamples: 3200,
                totalPackets: 3232,
                pongCount: 250,
                lastPongTurnaroundMs: 0.16,
                secondsSinceLastPong: 4.3,
                isFrameUnresponsive: true
            )
        case "denied_local_network":
            discoveredFrames = []
            discoveryState = .permissionDenied
            connectionState = .permissionDenied
            locationPermission = .authorizedWhenInUse
        case "denied_motion":
            discoveredFrames = [sampleFrame]
            discoveryState = .found
            motionPermissionDenied = true
            locationPermission = .authorizedWhenInUse
        case "denied_location":
            discoveredFrames = [sampleFrame]
            discoveryState = .found
            isRunning = true
            connectionState = .ready
            locationPermission = .denied
            isBackgroundKeepAliveActive = false
            stats = StreamStatsSnapshot(
                sampleRateHz: 100.0,
                packetRateHz: 101.0,
                totalSamples: 950,
                totalPackets: 960,
                pongCount: 95,
                lastPongTurnaroundMs: 0.12,
                secondsSinceLastPong: 0.1,
                isFrameUnresponsive: false
            )
        case "synthetic":
            suppressHostPersistence = true
            manualHost = "127.0.0.1"
            suppressHostPersistence = false
            isSynthetic = true
            isRunning = true
            connectionState = .ready
            locationPermission = .authorizedWhenInUse
            isBackgroundKeepAliveActive = true
            stats = StreamStatsSnapshot(
                sampleRateHz: 100.0,
                packetRateHz: 101.0,
                totalSamples: 2500,
                totalPackets: 2525,
                pongCount: 250,
                lastPongTurnaroundMs: 0.09,
                secondsSinceLastPong: 0.1,
                isFrameUnresponsive: false
            )
        default:
            break
        }
    }
}

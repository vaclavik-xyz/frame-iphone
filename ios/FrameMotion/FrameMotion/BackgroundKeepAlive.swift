import CoreLocation
import Foundation

/// Simplified CoreLocation authorization state for background keepalive UI.
enum LocationPermissionState: Equatable, Sendable {
    case notDetermined
    case authorizedWhenInUse
    case authorizedAlways
    case denied
    case restricted

    var isAuthorized: Bool {
        self == .authorizedWhenInUse || self == .authorizedAlways
    }

    var isDeniedOrRestricted: Bool {
        self == .denied || self == .restricted
    }
}

/// Maintains a low-power CoreLocation session while streaming so iOS keeps
/// CoreMotion and UDP delivery alive when the user switches to other apps.
///
/// Personal-use workaround: iOS does not expose a dedicated high-rate IMU
/// background mode, so `UIBackgroundModes = ["location"]` with
/// `allowsBackgroundLocationUpdates = true` is used to keep the process awake.
final class BackgroundKeepAlive: NSObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var shouldBeActive = false

    var onAuthorizationChange: ((LocationPermissionState) -> Void)?
    var onActiveChange: ((Bool) -> Void)?

    private(set) var isActive = false {
        didSet {
            if isActive != oldValue {
                onActiveChange?(isActive)
            }
        }
    }

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyThreeKilometers
        manager.distanceFilter = 1000
        manager.activityType = .other
        manager.pausesLocationUpdatesAutomatically = false

        #if os(iOS)
        if Self.hasLocationBackgroundMode {
            manager.allowsBackgroundLocationUpdates = true
            // Always show the blue status indicator while streaming in the
            // background, even under Always authorization, so the user notices
            // an active session and does not drain the battery unintentionally.
            manager.showsBackgroundLocationIndicator = true
        }
        #endif
    }

    var authorizationState: LocationPermissionState {
        Self.mapAuthorization(manager.authorizationStatus)
    }

    func start() {
        shouldBeActive = true
        let status = manager.authorizationStatus
        let mapped = Self.mapAuthorization(status)
        onAuthorizationChange?(mapped)

        switch mapped {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .authorizedWhenInUse, .authorizedAlways:
            manager.startUpdatingLocation()
            isActive = true
        case .denied, .restricted:
            isActive = false
        }
    }

    func stop() {
        shouldBeActive = false
        manager.stopUpdatingLocation()
        isActive = false
    }

    // MARK: - CLLocationManagerDelegate

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let mapped = Self.mapAuthorization(manager.authorizationStatus)
        onAuthorizationChange?(mapped)

        if shouldBeActive && mapped.isAuthorized {
            manager.startUpdatingLocation()
            isActive = true
        } else if !mapped.isAuthorized {
            manager.stopUpdatingLocation()
            isActive = false
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        // Location coordinates are intentionally ignored and never stored or transmitted.
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // Keep the session active across transient coarse-location errors.
    }

    private static var hasLocationBackgroundMode: Bool {
        guard let modes = Bundle.main.object(forInfoDictionaryKey: "UIBackgroundModes") as? [String] else {
            return false
        }
        return modes.contains("location")
    }

    private static func mapAuthorization(_ status: CLAuthorizationStatus) -> LocationPermissionState {
        switch status {
        case .notDetermined:
            return .notDetermined
        case .authorizedWhenInUse:
            return .authorizedWhenInUse
        case .authorizedAlways:
            return .authorizedAlways
        case .denied:
            return .denied
        case .restricted:
            return .restricted
        @unknown default:
            return .denied
        }
    }
}

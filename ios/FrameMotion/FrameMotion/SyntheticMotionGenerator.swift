import Foundation

/// Generates smooth, physically consistent synthetic IMU samples at 100 Hz
/// for Simulator testing and bring-up without physical motion hardware.
final class SyntheticMotionGenerator {
    static let nominalRateHz: Double = 100.0

    private let queue = DispatchQueue(
        label: "xyz.vaclavik.framemotion.synthetic",
        qos: .userInteractive
    )
    private var timer: DispatchSourceTimer?
    private var startTime: TimeInterval = 0
    private var onSample: ((WireProtocol.IMUSample) -> Void)?

    func start(handler: @escaping (WireProtocol.IMUSample) -> Void) {
        queue.async { [weak self] in
            guard let self else { return }
            self.stopOnQueue()
            self.onSample = handler
            self.startTime = MotionClock.now()

            let timer = DispatchSource.makeTimerSource(flags: .strict, queue: self.queue)
            let intervalNs = Int(1_000_000_000.0 / Self.nominalRateHz)
            timer.schedule(
                deadline: .now(),
                repeating: .nanoseconds(intervalNs),
                leeway: .microseconds(500)
            )
            timer.setEventHandler { [weak self] in
                guard let self, let callback = self.onSample else { return }
                let now = MotionClock.now()
                let sample = Self.sample(at: now, startTime: self.startTime)
                callback(sample)
            }
            self.timer = timer
            timer.resume()
        }
    }

    func stop() {
        queue.async { [weak self] in
            self?.stopOnQueue()
        }
    }

    private func stopOnQueue() {
        timer?.setEventHandler {}
        timer?.cancel()
        timer = nil
        onSample = nil
    }

    /// Pure deterministic sample generator for a given uptime and start time.
    ///
    /// Produces a smooth sinusoidal roll/pitch/yaw trajectory, body-frame
    /// angular velocity consistent with the attitude derivative, gravity
    /// rotated from world `(0, 0, -1)` g into the device body frame, and a
    /// gentle sinusoidal user acceleration.
    static func sample(at timestamp: TimeInterval, startTime: TimeInterval) -> WireProtocol.IMUSample {
        let elapsed = timestamp - startTime
        let qNow = attitudeQuaternion(elapsed: elapsed)

        // Central finite difference for body-frame angular velocity omega = 2 * conj(q) * dq/dt.
        let dt = 1e-4
        let qPrev = attitudeQuaternion(elapsed: elapsed - dt)
        let qNext = attitudeQuaternion(elapsed: elapsed + dt)
        let dq = (
            x: (qNext.x - qPrev.x) / (2.0 * dt),
            y: (qNext.y - qPrev.y) / (2.0 * dt),
            z: (qNext.z - qPrev.z) / (2.0 * dt),
            w: (qNext.w - qPrev.w) / (2.0 * dt)
        )
        // conj(q) = (-x, -y, -z, w); body-frame angular velocity omega = 2 * conj(q) * dq/dt
        let wx = 2.0 * (-qNow.x * dq.w + qNow.w * dq.x + qNow.z * dq.y - qNow.y * dq.z)
        let wy = 2.0 * (-qNow.y * dq.w + qNow.w * dq.y + qNow.x * dq.z - qNow.z * dq.x)
        let wz = 2.0 * (-qNow.z * dq.w + qNow.w * dq.z + qNow.y * dq.x - qNow.x * dq.y)

        // CoreMotion gravity for flat face-up device is (0, 0, -1) g in world frame.
        // Rotate world (0, 0, -1) into body frame using conj(q): v_body = conj(q) * v_world * q.
        let gx = -2.0 * (qNow.x * qNow.z - qNow.w * qNow.y)
        let gy = -2.0 * (qNow.y * qNow.z + qNow.w * qNow.x)
        let gz = -(1.0 - 2.0 * (qNow.x * qNow.x + qNow.y * qNow.y))

        let ax = 0.04 * sin(2.0 * .pi * 0.6 * elapsed)
        let ay = 0.03 * cos(2.0 * .pi * 0.45 * elapsed)
        let az = 0.02 * sin(2.0 * .pi * 0.3 * elapsed)

        return WireProtocol.IMUSample(
            t: timestamp,
            rotX: Float(wx),
            rotY: Float(wy),
            rotZ: Float(wz),
            gravX: Float(gx),
            gravY: Float(gy),
            gravZ: Float(gz),
            userAccX: Float(ax),
            userAccY: Float(ay),
            userAccZ: Float(az),
            quatX: Float(qNow.x),
            quatY: Float(qNow.y),
            quatZ: Float(qNow.z),
            quatW: Float(qNow.w)
        )
    }

    private static func attitudeQuaternion(elapsed: Double) -> (x: Double, y: Double, z: Double, w: Double) {
        let roll = 0.25 * sin(2.0 * .pi * 0.50 * elapsed)
        let pitch = 0.20 * sin(2.0 * .pi * 0.35 * elapsed + 0.7)
        let yaw = 0.40 * sin(2.0 * .pi * 0.25 * elapsed + 1.3)

        let cr = cos(roll * 0.5), sr = sin(roll * 0.5)
        let cp = cos(pitch * 0.5), sp = sin(pitch * 0.5)
        let cy = cos(yaw * 0.5), sy = sin(yaw * 0.5)

        let w = cr * cp * cy + sr * sp * sy
        let x = sr * cp * cy - cr * sp * sy
        let y = cr * sp * cy + sr * cp * sy
        let z = cr * cp * sy - sr * sp * cy
        let norm = sqrt(x * x + y * y + z * z + w * w)
        return (x / norm, y / norm, z / norm, w / norm)
    }
}

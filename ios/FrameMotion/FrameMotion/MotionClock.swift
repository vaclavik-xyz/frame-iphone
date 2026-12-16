import Foundation

/// Single canonical source for monotonic timestamps across FrameMotion.
///
/// `ProcessInfo.processInfo.systemUptime` returns seconds since boot excluding
/// system sleep (Mach absolute time / `CLOCK_UPTIME_RAW`). Per Apple's
/// `CoreMotion/CMLogItem.h` ("Mach absolute time at which the item is valid"),
/// `CMDeviceMotion.timestamp` uses the same Mach absolute timebase.
enum MotionClock {
    /// Current monotonic uptime in seconds.
    static func now() -> TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }
}

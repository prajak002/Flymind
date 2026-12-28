import Foundation
#if os(iOS)
import UIKit
#elseif os(watchOS)
import WatchKit
#endif

/// What the run log records about the device at a training step.
public struct DeviceStats {
    public var thermal: Int          // ProcessInfo.ThermalState: 0 nominal, 1 fair, 2 serious, 3 critical
    public var batteryPct: Int       // -1 when unknown (e.g. macOS, simulator)
    public var charging: Bool
    public var footprintMB: Double   // this process's physical memory footprint
    public var lowPower: Bool

    @MainActor
    public static func enableBattery() {
        #if os(iOS)
        UIDevice.current.isBatteryMonitoringEnabled = true
        #elseif os(watchOS)
        WKInterfaceDevice.current().isBatteryMonitoringEnabled = true
        #endif
    }

    /// Battery fields are read on the main actor by the apps and passed in; the rest is read here.
    public static func read(batteryPct: Int = -1, charging: Bool = false) -> DeviceStats {
        #if canImport(Darwin)
        return DeviceStats(thermal: ProcessInfo.processInfo.thermalState.rawValue, batteryPct: batteryPct,
                           charging: charging, footprintMB: footprint(),
                           lowPower: ProcessInfo.processInfo.isLowPowerModeEnabled)
        #else
        return DeviceStats(thermal: 0, batteryPct: batteryPct, charging: charging, footprintMB: footprint(),
                           lowPower: false)                       // Linux (tests on the box): neutral values
        #endif
    }

    @MainActor
    public static func battery() -> (Int, Bool) {
        #if os(iOS)
        let d = UIDevice.current
        return (d.batteryLevel < 0 ? -1 : Int(d.batteryLevel * 100), d.batteryState == .charging || d.batteryState == .full)
        #elseif os(watchOS)
        let d = WKInterfaceDevice.current()
        return (d.batteryLevel < 0 ? -1 : Int(d.batteryLevel * 100), d.batteryState == .charging || d.batteryState == .full)
        #else
        return (-1, false)
        #endif
    }

    static func footprint() -> Double {
        #if canImport(Darwin)
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : -1
        #else
        return -1
        #endif
    }
}

/// CSV run log next to the checkpoints, same idea as the Android app's log_<model>.csv.
public final class RunLog {
    public let url: URL

    public init(dir: URL, name: String) {
        url = dir.appendingPathComponent("log_\(name).csv")
        if !FileManager.default.fileExists(atPath: url.path) {
            try? "unix_ms,step,bytes,train_bpb,valid_bpb,bytes_per_s,ms_per_step,thermal,battery_pct,charging,low_power,footprint_mb\n"
                .write(to: url, atomically: true, encoding: .utf8)
        }
    }

    public func row(_ b: Brain, train: Double, valid: Double, bytesPerSec: Double, msPerStep: Double, _ s: DeviceStats) {
        // No %@ here: Swift strings are not CVarArg outside Apple platforms.
        let head = String(format: "%lld,%ld,%ld,%.4f,", Int64(Date().timeIntervalSince1970 * 1000), b.step, b.bytesSeen, train)
        let tail = String(format: ",%.1f,%.1f,%ld,%ld,%ld,%ld,%.1f\n", bytesPerSec, msPerStep, s.thermal,
                          s.batteryPct, s.charging ? 1 : 0, s.lowPower ? 1 : 0, s.footprintMB)
        let line = head + (valid.isNaN ? "" : String(format: "%.4f", valid)) + tail
        guard let data = line.data(using: .utf8), let h = try? FileHandle(forWritingTo: url) else { return }
        defer { try? h.close() }
        _ = try? h.seekToEnd()
        try? h.write(contentsOf: data)
    }
}

import Foundation
import FlyBrainCore
import SwiftUI
#if os(iOS)
import UIKit
#endif

/// App state around one Brain. All model work runs on one serial queue; the UI reads published copies.
/// Mirrors android/core TrainService: every 20 steps a CSV row, every 200 held-out bits/byte, every 500 and on
/// stop a checkpoint; training pauses while the device is thermally serious or worse.
@MainActor
final class BrainStore: ObservableObject {
    #if os(watchOS)
    static let modelName = "watch"
    #else
    static let modelName = "phone"
    #endif

    @Published var status = "loading"
    @Published var selfTest = "not run"
    @Published var running = false
    @Published var step = 0
    @Published var trainBpb = Double.nan
    @Published var validBpb = Double.nan
    @Published var bytesPerSec = Double.nan
    @Published var msPerStep = Double.nan
    @Published var thermal = 0
    @Published var battery = -1
    @Published var footprintMB = 0.0
    @Published var generated = ""
    @Published var params = 0
    @Published var logURL: URL?

    private var brain: Brain?
    private var log: RunLog?
    private let queue = DispatchQueue(label: "flybrain.train", qos: .userInitiated)
    private let flag = StopFlag()
    private let batteryBox = BatteryBox()
    private var timer: Timer?

    init() {
        DeviceStats.enableBattery()
        refreshBattery()
        timer = Timer.scheduledTimer(withTimeInterval: 10, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refreshBattery() }
        }
        let name = Self.modelName
        queue.async { [weak self] in
            do {
                guard let res = Bundle.main.resourceURL?.appendingPathComponent("brain") else { throw FlyError.format("no bundled brain") }
                let state = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                        appropriateFor: nil, create: true).appendingPathComponent("brain")
                let b = try Brain(name: name, resources: res, stateDir: state)
                let log = RunLog(dir: state, name: name)
                Task { @MainActor in
                    guard let self else { return }
                    self.brain = b; self.log = log; self.logURL = log.url
                    self.params = b.params; self.step = b.step
                    self.status = "ready: \(name) brain, \(b.params.formatted()) parameters" + (b.step > 0 ? ", resumed at step \(b.step)" : "")
                }
            } catch {
                Task { @MainActor in self?.status = "error: \(error)" }
            }
        }
    }

    private func refreshBattery() {
        let (pct, charging) = DeviceStats.battery()
        battery = pct
        batteryBox.set(pct, charging)
    }

    func runSelfTest() {
        guard let b = brain, !running else { return }
        selfTest = "running…"
        queue.async {
            let r = b.runSelfTest()
            Task { @MainActor in self.selfTest = r }
        }
    }

    func evaluate() {
        guard let b = brain, !running else { return }
        status = "evaluating…"
        queue.async {
            let v = b.evaluate()
            Task { @MainActor in self.validBpb = v; self.status = String(format: "held-out %.3f bits/byte", v) }
        }
    }

    /// n is in bytes: a Hindi or Bangla letter is 3 bytes of UTF-8, an English one 1.
    func generate(prompt: String, n: Int = 120, onDone: ((String) -> Void)? = nil) {
        guard let b = brain, !running else { return }
        generated = ""
        queue.async {
            let out = b.generate(prompt: prompt, n: n) { text in
                Task { @MainActor in self.generated = text }
            }
            Task { @MainActor in onDone?(out) }
        }
    }

    func reset() {
        guard let b = brain, !running else { return }
        queue.async {
            try? b.reset()
            Task { @MainActor in self.step = 0; self.trainBpb = .nan; self.validBpb = .nan; self.status = "reset to the initial weights" }
        }
    }

    func start() {
        guard let b = brain, let log, !running else { return }
        running = true
        flag.set(false)
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true       // iOS suspends apps in the background: keep the screen on
        #endif
        status = "training"
        let flag = self.flag, bat = batteryBox
        queue.async {
            if b.lastValidBpb.isNaN { _ = b.evaluate() }
            var window = 0.0, n = 0, t0 = Date()
            while !flag.get() {
                let (pct, ch) = bat.get()
                let s0 = DeviceStats.read(batteryPct: pct, charging: ch)
                if s0.thermal >= ProcessInfo.ThermalState.serious.rawValue {
                    Task { @MainActor in self.status = "paused: device hot (thermal \(s0.thermal))"; self.thermal = s0.thermal }
                    for _ in 0..<30 where !flag.get() { Thread.sleep(forTimeInterval: 1) }
                    t0 = Date(); window = 0; n = 0
                    continue
                }
                window += b.trainStep(); n += 1
                if n == 20 {
                    let dt = Date().timeIntervalSince(t0)
                    let tr = window / Double(n), bps = Double(n * b.seq) / dt, ms = dt / Double(n) * 1000
                    let valid = b.step % 200 == 0 ? b.evaluate() : .nan
                    let s = DeviceStats.read(batteryPct: pct, charging: ch)
                    log.row(b, train: tr, valid: valid, bytesPerSec: bps, msPerStep: ms, s)
                    if b.step % 500 == 0 { try? b.saveCheckpoint() }
                    let st = b.step, vb = b.lastValidBpb
                    Task { @MainActor in
                        self.step = st; self.trainBpb = tr; self.validBpb = vb; self.bytesPerSec = bps; self.msPerStep = ms
                        self.thermal = s.thermal; self.footprintMB = s.footprintMB; self.status = "training"
                    }
                    window = 0; n = 0; t0 = Date()
                }
            }
            try? b.saveCheckpoint()
            Task { @MainActor in
                self.running = false; self.status = "stopped at step \(b.step), checkpoint saved"
                #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = false
                #endif
            }
        }
    }

    func stop() { flag.set(true) }

    /// Called when the app leaves the foreground: stop and checkpoint (the system suspends the app soon after).
    func suspend() { if running { stop() } }
}

/// Thread-safe flag and battery copy shared between the main actor and the training queue.
final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var v = false
    func set(_ x: Bool) { lock.lock(); v = x; lock.unlock() }
    func get() -> Bool { lock.lock(); defer { lock.unlock() }; return v }
}

final class BatteryBox: @unchecked Sendable {
    private let lock = NSLock()
    private var pct = -1, charging = false
    func set(_ p: Int, _ c: Bool) { lock.lock(); pct = p; charging = c; lock.unlock() }
    func get() -> (Int, Bool) { lock.lock(); defer { lock.unlock() }; return (pct, charging) }
}

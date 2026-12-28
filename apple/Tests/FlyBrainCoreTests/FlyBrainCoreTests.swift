import FlyBrainCore
import Foundation
import XCTest

/// Checks FlyBrainCore against PyTorch on the files of scripts/apple_export.py (loss, every gradient with relative
/// error < 1e-3, and the loss after each of 5 AdamW steps). Fixtures: Tests/FlyBrainCoreTests/Fixtures, or the folder
/// in FLYBRAIN_FIXTURES. A size whose files are missing is skipped, not failed.
///     swift test -c release
final class FlyBrainCoreTests: XCTestCase {
    var fixtures: URL {
        if let p = ProcessInfo.processInfo.environment["FLYBRAIN_FIXTURES"] { return URL(fileURLWithPath: p) }
        return URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")
    }

    func check(_ size: String) throws {
        let man = fixtures.appendingPathComponent("\(size).json")
        guard FileManager.default.fileExists(atPath: man.path) else {
            throw XCTSkip("no \(size) fixtures in \(fixtures.path): run scripts/apple_export.py --size \(size)")
        }
        let m = try Manifest.load(man)
        let model = try makeFlyModel(manifest: m, graphURL: fixtures.appendingPathComponent(m.graph))
        XCTAssertEqual(model.params.count, m.paramsTotal)
        let r = try SelfTest.run(model: model, manifest: m, dir: fixtures)
        print("\(size): \(r)")
        XCTAssertLessThan(abs(r.loss - r.torchLoss), 1e-3, "loss")
        XCTAssertLessThan(r.worstGradError, 1e-3, "worst gradient: \(r.worstGradTensor)")
        XCTAssertLessThan(r.maxStepDrift, 1e-3, "AdamW losses \(r.losses) vs \(r.torchLosses)")
        XCTAssertLessThan(r.losses.last!, r.losses.first!, "5 AdamW steps on one batch must lower its loss")
    }

    func testTiny() throws { try check("tiny") }      // 2 temporal heads per population: exercises the general head code
    /// Byte-by-byte inference (generation) must give the probabilities of the full forward at every position.
    func stepperCheck(_ size: String) throws {
        let man = fixtures.appendingPathComponent("\(size).json")
        guard FileManager.default.fileExists(atPath: man.path) else { throw XCTSkip("no \(size) fixtures") }
        let m = try Manifest.load(man)
        let model = try makeFlyModel(manifest: m, graphURL: fixtures.appendingPathComponent(m.graph))
        try model.params.load(fixtures.appendingPathComponent(m.selftest!.weights))
        var rng = SystemRandomNumberGenerator()
        let T = m.config.seq
        let ids = (0..<T).map { _ in Int.random(in: 0..<256, using: &rng) }
        let t0 = Date()
        model.forward(ids, ids)
        let tFull = Date().timeIntervalSince(t0)
        let st = model.makeStepper()
        var worst: Float = 0
        let t1 = Date()
        for t in 0..<T {
            let row = st.feed(ids[t])
            let ref = model.probsRow(t)
            for v in 0..<256 { worst = max(worst, abs(row[v] - ref[v])) }
        }
        let tStep = Date().timeIntervalSince(t1) / Double(T)
        print(String(format: "\(size) stepper: worst probability difference %.1e; full window %.1f ms, one byte %.2f ms", worst, tFull * 1000, tStep * 1000))
        XCTAssertLessThan(worst, 1e-4)
        // a full window restarts from the newest half and keeps going
        let more = st.feed(7, history: ids + [7])
        XCTAssertEqual(more.reduce(0, +), 1, accuracy: 1e-3)
    }

    func testStepperTiny() throws { try stepperCheck("tiny") }
    func testStepperTinyMulti() throws { try stepperCheck("tinym") }
    func testStepperWatch() throws { try stepperCheck("watch") }
    func testStepperWatchMulti() throws { try stepperCheck("watchm") }

    func testTinySlice() throws { try check("tinys") }      // FlyFormer-S
    func testWatchSlice() throws { try check("watchs") }
    func testPhoneSlice() throws { try check("phones") }
    func testStepperTinySlice() throws { try stepperCheck("tinys") }
    func testStepperWatchSlice() throws { try stepperCheck("watchs") }
    func testBigSlice() throws { try check("bigs") }        // FlyFormer-S, D 256, 8 layers, window 512 (8.2M parameters)
    func testStepperBigSlice() throws { try stepperCheck("bigs") }

    func testTinyMulti() throws { try check("tinym") }   // 2 brains + central complex + mushroom body
    func testWatchMulti() throws { try check("watchm") } // the multi-brain watch brain, when exported
    func testPhoneMulti() throws { try check("phonem") }
    func testWatch() throws { try check("watch") }
    func testPhone() throws { try check("phone") }    // 80 MB of fixtures: kept on the box, skipped when absent

    /// Speed of one training step (forward + backward + AdamW) on the self-test window, printed, never failed.
    /// Only with FLYBRAIN_TIMING=1:   FLYBRAIN_TIMING=1 swift test -c release --filter testTiming
    func testTiming() throws {
        guard ProcessInfo.processInfo.environment["FLYBRAIN_TIMING"] == "1" else { throw XCTSkip("set FLYBRAIN_TIMING=1") }
        for size in ["tiny", "watch", "phone"] {
            let man = fixtures.appendingPathComponent("\(size).json")
            guard FileManager.default.fileExists(atPath: man.path) else { continue }
            let m = try Manifest.load(man)
            guard let st = m.selftest else { continue }
            let model = try makeFlyModel(manifest: m, graphURL: fixtures.appendingPathComponent(m.graph))
            try model.params.load(fixtures.appendingPathComponent(m.initWeights))
            let opt = AdamW(like: model.params.tensors)
            var best = Double.infinity, fwd = Double.infinity
            for _ in 0..<6 {
                let t0 = Date()
                model.forward(st.ids, st.targets)
                let t1 = Date()
                model.backward()
                opt.step(params: model.params.tensors, grads: model.grads.tensors, lr: 3e-4, clip: 1, wd: 0.01)
                best = min(best, Date().timeIntervalSince(t0)); fwd = min(fwd, t1.timeIntervalSince(t0))
            }
            print(String(format: "timing \(size): %.1f ms per training step (forward %.1f ms), window \(st.ids.count) bytes, best of 6",
                         best * 1000, fwd * 1000))
        }
    }

    /// The initial weights must give about ln(256) = 5.55 nats per byte on random bytes, and generation must run
    /// on a prompt shorter than the training window (no padding: the model is causal).
    func testInitAndShortForward() throws {
        let man = fixtures.appendingPathComponent("tiny.json")
        guard FileManager.default.fileExists(atPath: man.path) else { throw XCTSkip("no tiny fixtures") }
        let m = try Manifest.load(man)
        let model = try makeFlyModel(manifest: m, graphURL: fixtures.appendingPathComponent(m.graph))
        try model.params.load(fixtures.appendingPathComponent(m.initWeights))
        var rng = SystemRandomNumberGenerator()
        let T = m.config.seq
        let ids = (0..<T).map { _ in Int.random(in: 0..<256, using: &rng) }
        let tgt = (0..<T).map { _ in Int.random(in: 0..<256, using: &rng) }
        let full = model.forward(ids, tgt)
        XCTAssertEqual(full, log(256), accuracy: 0.5)
        let rowFull = Array(model.probsRow(4))
        model.forward(Array(ids.prefix(5)), Array(tgt.prefix(5)))
        let rowShort = Array(model.probsRow(4))
        let diff = zip(rowFull, rowShort).map { abs($0 - $1) }.max()!
        XCTAssertLessThan(diff, 1e-5, "causality: position 4 must not depend on later bytes")
    }
}

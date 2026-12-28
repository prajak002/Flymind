import Foundation

/// Small deterministic RNG (SplitMix64), so window choice is reproducible across runs and devices.
public struct SplitMix64: RandomNumberGenerator {
    var s: UInt64
    public init(seed: UInt64) { s = seed }
    public mutating func next() -> UInt64 {
        s &+= 0x9E37_79B9_7F4A_7C15
        var z = s
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// One fly brain that trains and generates on this device, the Apple twin of android/core FlyBrain.kt.
///
/// `resources` holds `<name>.json`, `<name>.init.bin`, `<name>.graph.bin`, the self-test files and `train.bin` /
/// `valid.bin` (raw UTF-8 bytes from scripts/device_corpus.py). Checkpoints go to `stateDir`.
/// Not thread-safe: call it from one queue (the apps use one serial training queue).
public final class Brain {
    public let name: String
    public let manifest: Manifest
    public let model: FlyModel
    public let opt: AdamW
    public let resources: URL
    public let stateDir: URL
    let train: [UInt8]
    let valid: [UInt8]
    var rng = SplitMix64(seed: 1)

    public private(set) var step = 0
    public private(set) var bytesSeen = 0
    public private(set) var lastValidBpb = Double.nan
    public private(set) var lastStepSeconds = Double.nan
    public private(set) var selfTest = "not run"
    public private(set) var selfTestPassed = false
    public var seq: Int { manifest.config.seq }
    public var params: Int { manifest.paramsTotal }

    // Training recipe of the Android app (what the box sweep found best): AdamW lr 3e-3 after a 100-step linear
    // warm-up, then constant; clip 1; weight decay 0.01.
    public var lr: Float = 3e-4   // fine-tuning a pretrained brain (pretraining ended at 3e-4); 3e-3 undoes it
    public var warmup = 100
    public var clip: Float = 1
    public var weightDecay: Float = 0.01

    public init(name: String, resources: URL, stateDir: URL) throws {
        self.name = name
        self.resources = resources
        self.stateDir = stateDir
        manifest = try Manifest.load(resources.appendingPathComponent("\(name).json"))
        model = try makeFlyModel(manifest: manifest, graphURL: resources.appendingPathComponent(manifest.graph))
        try model.params.load(resources.appendingPathComponent(manifest.initWeights))
        opt = AdamW(like: model.params.tensors)
        train = [UInt8](try Data(contentsOf: resources.appendingPathComponent("train.bin")))
        valid = [UInt8](try Data(contentsOf: resources.appendingPathComponent("valid.bin")))
        guard train.count > seq + 1, valid.count > seq + 1 else { throw FlyError.format("corpus shorter than one window") }
        try FileManager.default.createDirectory(at: stateDir, withIntermediateDirectories: true)
        loadCheckpoint()
    }

    var checkpointURL: URL { stateDir.appendingPathComponent("ckpt_\(name).bin") }

    /// PyTorch self-test (loss, every gradient, 5 AdamW steps), then the training weights are put back.
    @discardableResult
    public func runSelfTest() -> String {
        let keep = model.params.clone()
        do {
            let r = try SelfTest.run(model: model, manifest: manifest, dir: resources)
            selfTest = r.description
            selfTestPassed = r.passed
        } catch {
            selfTest = "FAIL: \(error)"
            selfTestPassed = false
        }
        model.params.copy(from: keep)
        return selfTest
    }

    func window(_ data: [UInt8], at i: Int) -> ([Int], [Int]) {
        let ids = (0..<seq).map { Int(data[i + $0]) }
        let tgt = (0..<seq).map { Int(data[i + $0 + 1]) }
        return (ids, tgt)
    }

    /// One AdamW step on a random window of train.bin; returns the training loss in bits per byte.
    @discardableResult
    public func trainStep() -> Double {
        let t0 = Date()
        let i = Int.random(in: 0..<(train.count - seq - 1), using: &rng)
        let (ids, tgt) = window(train, at: i)
        let loss = model.forward(ids, tgt)
        model.backward()
        let warm = min(1, Float(step + 1) / Float(max(warmup, 1)))
        opt.step(params: model.params.tensors, grads: model.grads.tensors, lr: lr * warm, clip: clip, wd: weightDecay)
        step += 1
        bytesSeen += seq
        lastStepSeconds = Date().timeIntervalSince(t0)
        return loss / log(2)
    }

    /// Held-out bits per byte on `windows` evenly spaced windows of valid.bin.
    @discardableResult
    public func evaluate(windows: Int = 16) -> Double {
        let stride = (valid.count - seq - 1) / windows
        var tot = 0.0
        for w in 0..<windows {
            let (ids, tgt) = window(valid, at: w * stride)
            tot += model.forward(ids, tgt)
        }
        lastValidBpb = tot / Double(windows) / log(2)
        return lastValidBpb
    }

    /// Continues `prompt` by `n` bytes, sampling with `temperature` from the `topK` most likely bytes.
    /// The model is causal, so it runs on the last (at most seq) bytes only, without padding.
    public func generate(prompt: String, n: Int = 120, temperature: Double = 0.8, topK: Int = 40,
                         onText: (String) -> Void = { _ in }) -> String {
        var ctx = Array(prompt.utf8).map { Int($0) }
        if ctx.isEmpty { ctx = [10] }
        var made: [UInt8] = []
        var gen = SystemRandomNumberGenerator()
        // Byte-by-byte: earlier bytes' keys and values are kept, so a new byte costs one position, not the window.
        let stepper = model.makeStepper()
        var row = stepper.prime(ctx)
        for _ in 0..<n {
            let top = (0..<row.count).sorted { row[$0] > row[$1] }.prefix(topK)
            let lp0 = log(Double(max(row[top.first!], 1e-30)))
            let wts = top.map { exp((log(Double(max(row[$0], 1e-30))) - lp0) / temperature) }
            var r = Double.random(in: 0..<wts.reduce(0, +), using: &gen)
            var pick = top.last!
            for (j, b) in top.enumerated() { r -= wts[j]; if r <= 0 { pick = b; break } }
            ctx.append(pick)
            row = stepper.feed(pick, history: ctx)
            made.append(UInt8(pick))
            onText(String(decoding: made, as: UTF8.self))
        }
        return String(decoding: made, as: UTF8.self)
    }

    // MARK: - checkpoints: magic, counters, then every tensor's weights, AdamW m and v (float32, manifest order)

    public func saveCheckpoint() throws {
        var d = Data()
        func put<T>(_ v: T) { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
        put(UInt32(0x464C_5943))              // "FLYC"
        put(Int64(params)); put(Int64(step)); put(Int64(bytesSeen)); put(Int64(opt.t))
        put(Int64(model.params.tensors.count))
        for (j, t) in model.params.tensors.enumerated() {
            put(Int64(t.n))
            for b in [t, opt.m[j], opt.v[j]] { d.append(UnsafeBufferPointer(start: b.p, count: b.n)) }
        }
        let tmp = checkpointURL.appendingPathExtension("tmp")
        try d.write(to: tmp, options: .atomic)
        _ = try? FileManager.default.removeItem(at: checkpointURL)
        try FileManager.default.moveItem(at: tmp, to: checkpointURL)
    }

    func loadCheckpoint() {
        guard let d = try? Data(contentsOf: checkpointURL) else { return }
        let expected = 4 + 5 * 8 + model.params.tensors.reduce(0) { $0 + 8 + 12 * $1.n }
        guard d.count == expected else { try? FileManager.default.removeItem(at: checkpointURL); return }
        var o = 0
        func get<T>(_: T.Type) -> T? {
            let n = MemoryLayout<T>.size
            guard o + n <= d.count else { return nil }
            defer { o += n }
            return d.subdata(in: o..<(o + n)).withUnsafeBytes { $0.loadUnaligned(as: T.self) }
        }
        guard get(UInt32.self) == 0x464C_5943, get(Int64.self) == Int64(params),
              let s = get(Int64.self), let b = get(Int64.self), let t = get(Int64.self),
              get(Int64.self) == Int64(model.params.tensors.count) else { return }
        for (j, w) in model.params.tensors.enumerated() {
            guard get(Int64.self) == Int64(w.n), o + 12 * w.n <= d.count else { return }
            for buf in [w, opt.m[j], opt.v[j]] {
                d.subdata(in: o..<(o + 4 * buf.n)).withUnsafeBytes { raw in
                    buf.p.update(from: raw.bindMemory(to: Float.self).baseAddress!, count: buf.n)
                }
                o += 4 * buf.n
            }
        }
        step = Int(s); bytesSeen = Int(b); opt.t = Int(t)
    }

    /// Back to the exported initial weights; deletes the checkpoint.
    public func reset() throws {
        try model.params.load(resources.appendingPathComponent(manifest.initWeights))
        for b in opt.m + opt.v { b.zero() }
        opt.t = 0; step = 0; bytesSeen = 0; lastValidBpb = .nan
        try? FileManager.default.removeItem(at: checkpointURL)
    }
}

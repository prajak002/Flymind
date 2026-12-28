import Foundation

/// Compares FlyBrainCore with PyTorch on the self-test files of scripts/apple_export.py:
/// the loss, every gradient (relative to the tensor's largest gradient) and the loss after each of 5 AdamW steps.
public struct SelfTestResult: CustomStringConvertible {
    public var loss = 0.0
    public var torchLoss = 0.0
    public var worstGradError = 0.0
    public var worstGradTensor = ""
    public var losses: [Double] = []
    public var torchLosses: [Double] = []
    public var maxStepDrift = 0.0
    public var seconds = 0.0

    public var lossOK: Bool { abs(loss - torchLoss) < 1e-3 }
    public var gradsOK: Bool { worstGradError < 1e-3 }
    public var stepsOK: Bool { maxStepDrift < 1e-3 && losses.count == torchLosses.count }
    public var passed: Bool { lossOK && gradsOK && stepsOK }

    public var description: String {
        // No %@ here: Swift strings are not CVarArg outside Apple platforms.
        let ls = losses.map { String(format: "%.4f", $0) }.joined(separator: " ")
        let ts = torchLosses.map { String(format: "%.4f", $0) }.joined(separator: " ")
        return (passed ? "PASS" : "FAIL") + String(format: ": loss %.5f (PyTorch %.5f); worst gradient error %.1e (", loss, torchLoss, worstGradError)
            + worstGradTensor + "); AdamW losses " + ls + " vs " + ts + String(format: ", drift %.1e; %.1f s", maxStepDrift, seconds)
    }
}

public enum SelfTest {
    /// Runs on `model`, whose weights it overwrites with the self-test weights (reload afterwards).
    public static func run(model: FlyModel, manifest m: Manifest, dir: URL) throws -> SelfTestResult {
        guard let st = m.selftest else { throw FlyError.format("manifest has no self-test") }
        let t0 = Date()
        var r = SelfTestResult()
        try model.params.load(dir.appendingPathComponent(st.weights))
        let ref = model.params.clone()
        try ref.load(dir.appendingPathComponent(st.grads))
        r.loss = model.forward(st.ids, st.targets) + model.lossOffset
        r.torchLoss = st.loss
        model.backward()
        for (j, name) in model.grads.names.enumerated() {
            let a = model.grads.tensors[j], b = ref.tensors[j]
            var mx: Float = 0, err: Float = 0
            for i in 0..<b.n { mx = max(mx, abs(b.p[i])); err = max(err, abs(a.p[i] - b.p[i])) }
            let rel = Double(err / (mx + 1e-12))
            if rel > r.worstGradError || !rel.isFinite { r.worstGradError = rel.isFinite ? rel : .infinity; r.worstGradTensor = name }
        }
        let a = st.adamw
        let opt = AdamW(like: model.params.tensors)
        r.losses = [r.loss]
        for _ in 0..<(st.lossesAfterSteps.count - 1) {
            opt.step(params: model.params.tensors, grads: model.grads.tensors, lr: Float(a.lr), clip: Float(a.clip), wd: Float(a.wd),
                     b1: Float(a.b1), b2: Float(a.b2), eps: Float(a.eps))
            r.losses.append(model.forward(st.ids, st.targets) + model.lossOffset)
            model.backward()
        }
        r.torchLosses = st.lossesAfterSteps
        r.maxStepDrift = zip(r.losses, r.torchLosses).map { abs($0 - $1) / abs($1) }.max() ?? .infinity
        r.seconds = Date().timeIntervalSince(t0)
        return r
    }
}

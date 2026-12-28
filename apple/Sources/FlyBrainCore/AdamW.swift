import Foundation

/// AdamW exactly as android/core FlyBrain.kt and scripts/apple_export.py run it: PyTorch defaults
/// (betas 0.9 / 0.999, eps 1e-8), decoupled weight decay on every tensor, global-norm gradient clipping.
public final class AdamW {
    public let m: [Buf]
    public let v: [Buf]
    public var t = 0

    public init(like params: [Buf]) {
        m = params.map { Buf($0.n) }
        v = params.map { Buf($0.n) }
    }

    /// Returns the gradient norm before clipping.
    @discardableResult
    public func step(params: [Buf], grads: [Buf], lr: Float, clip: Float, wd: Float,
                     b1: Float = 0.9, b2: Float = 0.999, eps: Float = 1e-8) -> Double {
        var sq = 0.0
        for g in grads { for i in 0..<g.n { let y = Double(g.p[i]); sq += y * y } }
        let norm = sq.squareRoot()
        let scale: Float = clip > 0 && norm > Double(clip) ? Float(Double(clip) / norm) : 1
        t += 1
        let bc1 = 1 - Float(pow(Double(b1), Double(t)))
        let bc2 = 1 - Float(pow(Double(b2), Double(t)))
        let decay = 1 - lr * wd
        for j in params.indices {
            let p = params[j].p, g = grads[j].p, mj = m[j].p, vj = v[j].p
            for i in 0..<params[j].n {
                let gi = g[i] * scale
                mj[i] = b1 * mj[i] + (1 - b1) * gi
                vj[i] = b2 * vj[i] + (1 - b2) * gi * gi
                p[i] = p[i] * decay - lr * (mj[i] / bc1) / ((vj[i] / bc2).squareRoot() + eps)
            }
        }
        return norm
    }
}

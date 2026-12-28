import Foundation

/// Byte-level FlyFormer, one male fly brain: the model scripts/device_export.py exports for Android
/// (src/flymind.py FlyFormer + DeviceStep, FLYMIND_EXPORT_SAFE=1 path, K = 1 brain, so the load-balance term is 0).
///
///   bytes -> embedding -> only the sensory populations (inject) on top of every population's resting state
///   L x FlyBlock: PopNorm -> membrane kernel -> temporal attention inside each population (RoPE, causal)
///                 PopNorm -> synaptic attention across the connectome's population graph, per byte
///                            (mask, log prior, Dale sign, learned strength, dopamine-style modulation)
///                 PopNorm -> population MLP (relu^2)
///   descending populations -> PopNorm -> readout -> LayerNorm -> logits against the tied embedding
///
/// Forward and backward are written by hand (apple/tools/reference.py is the same algorithm in NumPy, checked
/// against PyTorch autograd). Layouts, row-major: state [P][T][d]; qkv [P][T][3d]; temporal attention
/// [P][th][T][T]; synaptic attention [T][sh][P][P]; MLP hidden [P][T][f]. One sequence at a time (batch 1).
/// Not thread-safe.
public final class FlyBrainModel: FlyModel {
    public let cfg: FlyConfig
    public let w: Weights          // parameters
    public let g: Weights          // gradients (filled by backward)
    public var params: TensorSet { w }
    public var grads: TensorSet { g }
    public var seq: Int { cfg.seq }
    public func makeStepper() -> FlyStepper { FlyBrainStepper(model: self) }
    let inp: [Int], outp: [Int], mod: [Int]
    let mask: [Bool], prior: Buf, dale: Buf    // [P, P]
    let maxT: Int
    let cosT: Buf, sinT: Buf                   // RoPE tables [maxT][dh/2]

    final class LayerCache {
        let x0, r1, hm, qkv, qr, kr, att, yt, x1, r2, qkvs, mvec, mt, alpha, S, sig, ys, x2, r3, u: Buf
        init(_ c: FlyConfig, _ T: Int) {
            let PTd = c.P * T * c.d
            x0 = Buf(PTd); r1 = Buf(c.P * T); hm = Buf(PTd); qkv = Buf(3 * PTd); qr = Buf(PTd); kr = Buf(PTd)
            att = Buf(c.P * c.th * T * T); yt = Buf(PTd); x1 = Buf(PTd); r2 = Buf(c.P * T); qkvs = Buf(3 * PTd)
            mvec = Buf(T * c.d); mt = Buf(T * c.sh); alpha = Buf(T * c.sh * c.P * c.P); S = Buf(c.P * c.P)
            sig = Buf(c.P * c.P); ys = Buf(PTd); x2 = Buf(PTd); r3 = Buf(c.P * T); u = Buf(c.P * T * c.f)
        }
    }
    let cache: [LayerCache]
    // whole-model activations
    let e: Buf, inj: Buf, xL: Buf, ro: Buf, F: Buf, y: Buf, xhat: Buf, rstd: Buf, ln: Buf, G: Buf, probs: Buf
    // backward scratch
    let dX: Buf, dTmp: Buf, dQKV: Buf, dA: Buf, aTmp: Buf, hTmp: Buf, dPP: Buf, dPP2: Buf, A2: Buf, dTT: Buf,
        dQr: Buf, dKr: Buf, dSacc: Buf, dm: Buf, dmvec: Buf, dl: Buf, dln: Buf, dy: Buf, dF: Buf, dinj: Buf, de: Buf

    // several brains: router gate [T][K]; central complex / mushroom body by the hop they follow
    let K: Int
    let gate: Buf, drl: Buf
    var cxs: [Int: CXMixer] = [:]
    var mbs: [Int: MBMemory] = [:]
    /// Constant PyTorch adds to the loss with several brains (the router's load-balance term); not in `forward`'s result.
    public let lossOffset: Double

    var T = 0
    var ids: [Int] = []
    var tgt: [Int] = []
    public private(set) var lastLoss: Double = .nan

    /// Loads the manifest's graph; parameters start at zero: call `w.load(...)`.
    public init(manifest m: Manifest, graphURL: URL, maxT: Int? = nil) throws {
        let c = m.config
        cfg = c
        guard c.d % c.th == 0, c.d % c.sh == 0, (c.d / c.th) % 2 == 0 else { throw FlyError.format("bad head sizes") }
        K = c.brains
        lossOffset = m.lb ?? 0
        guard K >= 1, c.nIn % K == 0 else { throw FlyError.format("sensory populations do not divide into brains") }
        guard m.inp.count == c.nIn, m.outp.count == c.nOut else { throw FlyError.format("population lists do not match config") }
        w = try Weights(manifest: m)
        g = try Weights(manifest: m)
        inp = m.inp; outp = m.outp; mod = m.mod
        let gr = try readFloats(graphURL)
        let PP = c.P * c.P
        guard gr.count == 3 * PP else { throw FlyError.format("graph file: \(gr.count) values, expected \(3 * PP)") }
        let mk = (0..<PP).map { gr[$0] > 0.5 }
        for i in 0..<c.P where !mk[i * c.P + i] { throw FlyError.format("population \(i) has no self link") }
        mask = mk
        prior = Buf(Array(gr[PP..<2 * PP]))
        dale = Buf(Array(gr[2 * PP..<3 * PP]))
        let T = maxT ?? c.seq
        self.maxT = T
        let dh = c.d / c.th, half = dh / 2
        let cs = Buf(T * half), sn = Buf(T * half)
        for t in 0..<T {
            for i in 0..<half {   // as PyTorch: freq = 10000 ** (-i / half) in float32, angle = t * freq
                let freq = powf(10000, -Float(i) / Float(half))
                let ang = Float(t) * freq
                cs[t * half + i] = cosf(ang); sn[t * half + i] = sinf(ang)
            }
        }
        cosT = cs; sinT = sn
        cache = (0..<c.layers).map { _ in LayerCache(c, T) }
        let PTd = c.P * T * c.d, nod = c.nOut * c.d
        e = Buf(T * c.D); inj = Buf(T * c.nIn * c.d); xL = Buf(PTd); ro = Buf(c.nOut * T); F = Buf(T * nod)
        y = Buf(T * c.D); xhat = Buf(T * c.D); rstd = Buf(T); ln = Buf(T * c.D); G = Buf(T * c.vocab)
        probs = Buf(T * c.vocab)
        dX = Buf(PTd); dTmp = Buf(PTd); dQKV = Buf(3 * PTd); dA = Buf(c.P * T * c.f); aTmp = Buf(c.P * T * c.f)
        hTmp = Buf(PTd); dPP = Buf(PP); dPP2 = Buf(PP); A2 = Buf(PP); dTT = Buf(T * T); dQr = Buf(PTd); dKr = Buf(PTd)
        dSacc = Buf(PP); dm = Buf(T * c.sh); dmvec = Buf(T * c.d); dl = Buf(T * c.vocab); dln = Buf(T * c.D)
        dy = Buf(T * c.D); dF = Buf(T * nod); dinj = Buf(T * c.nIn * c.d); de = Buf(T * c.D)
        gate = Buf(T * K); drl = Buf(T * K)
        if let cx = m.cx {
            for l in cx.at {
                guard l >= 0, l < c.layers else { throw FlyError.format("central complex after hop \(l)") }
                cxs[l] = try CXMixer(layer: l, info: cx, d: c.d, maxT: T, w: w, g: g)
            }
        }
        if let mb = m.mb {
            for l in mb.at {
                guard l >= 0, l < c.layers else { throw FlyError.format("mushroom body after hop \(l)") }
                mbs[l] = try MBMemory(layer: l, info: mb, d: c.d, maxT: T, w: w, g: g)
            }
        }
    }

    // MARK: - helpers

    /// PopNorm over rows of length d: out = x * rsqrt(mean(x^2) + 1e-6) * w[row / T]; r gets the rsqrt factors.
    @inline(__always)
    func popNorm(_ x: UnsafePointer<Float>, _ wt: UnsafePointer<Float>, _ rows: Int, _ T: Int,
                 _ out: UnsafeMutablePointer<Float>, _ r: UnsafeMutablePointer<Float>) {
        let d = cfg.d
        for row in 0..<rows {
            let xb = x + row * d, ob = out + row * d, wb = wt + (row / T) * d
            var s: Float = 0
            for c in 0..<d { s += xb[c] * xb[c] }
            let rr = 1 / (s / Float(d) + 1e-6).squareRoot()
            r[row] = rr
            for c in 0..<d { ob[c] = xb[c] * rr * wb[c] }
        }
    }

    /// Backward of popNorm: dx += ..., dw[row / T] += ...
    @inline(__always)
    func popNormBack(_ dout: UnsafePointer<Float>, _ x: UnsafePointer<Float>, _ r: UnsafePointer<Float>,
                     _ wt: UnsafePointer<Float>, _ rows: Int, _ T: Int,
                     _ dx: UnsafeMutablePointer<Float>, _ dw: UnsafeMutablePointer<Float>) {
        let d = cfg.d
        for row in 0..<rows {
            let db = dout + row * d, xb = x + row * d, wb = wt + (row / T) * d, gw = dw + (row / T) * d
            let xo = dx + row * d
            let rr = r[row]
            var s: Float = 0
            for c in 0..<d {
                let dxh = db[c] * wb[c]
                gw[c] += db[c] * xb[c] * rr
                s += dxh * xb[c]
            }
            s /= Float(d)
            let r3 = rr * rr * rr
            for c in 0..<d { xo[c] += rr * db[c] * wb[c] - xb[c] * r3 * s }
        }
    }

    /// Per-population linear map: out[p] (T x e) = x[p] (T x k) * W[p] (k x e) (+ out if accumulate).
    @inline(__always)
    func pmm(_ x: UnsafePointer<Float>, _ W: UnsafePointer<Float>, _ k: Int, _ e: Int, _ T: Int,
             _ out: UnsafeMutablePointer<Float>, accumulate: Bool = false) {
        for p in 0..<cfg.P {
            gemm(false, false, T, e, k, 1, x + p * T * k, k, W + p * k * e, e, accumulate ? 1 : 0, out + p * T * e, e)
        }
    }

    /// Softmax of row [n] over the allowed entries (allowed(j) true); others get exactly 0.
    @inline(__always)
    static func softmaxRow(_ v: UnsafeMutablePointer<Float>, _ n: Int, _ allowed: (Int) -> Bool) {
        var mx = -Float.infinity
        for j in 0..<n where allowed(j) { mx = max(mx, v[j]) }
        var s: Float = 0
        for j in 0..<n {
            if allowed(j) { let ex = expf(v[j] - mx); v[j] = ex; s += ex } else { v[j] = 0 }
        }
        let inv = 1 / s
        for j in 0..<n { v[j] *= inv }
    }

    // MARK: - forward

    /// Runs the model on `ids` (length T <= maxT) and returns the mean cross-entropy in nats per byte against
    /// `targets`, keeping what backward needs. Next-byte probabilities of position t: `probsRow(t)`.
    @discardableResult
    public func forward(_ ids: [Int], _ targets: [Int]) -> Double {
        precondition(ids.count == targets.count && ids.count >= 1 && ids.count <= maxT)
        let c = cfg, P = c.P, d = c.d, D = c.D, V = c.vocab
        let T = ids.count
        self.T = T; self.ids = ids; self.tgt = targets
        // ---- embed: tokens -> sensory populations, on top of every population's resting state
        for t in 0..<T { (e.p + t * D).update(from: w.emb.p + ids[t] * D, count: D) }
        let nper = c.nIn / K, nid = nper * d                             // sensory populations per brain
        for b in 0..<K {                                                 // inj [K][T][nid]
            gemm(false, false, T, nid, D, 1, e.p, D, w.inject.p + b * D * nid, nid, 0, inj.p + b * T * nid, nid)
        }
        if let r = w.router {                                            // how strongly each brain hears each byte
            gemm(false, true, T, K, D, 1, e.p, D, r.p, D, 0, gate.p, K)
            for t in 0..<T { FlyBrainModel.softmaxRow(gate.p + t * K, K) { _ in true } }
        }
        let x = cache[0].x0.p                                            // state entering block 0
        for p in 0..<P { for t in 0..<T { (x + (p * T + t) * d).update(from: w.rest.p + p * d, count: d) } }
        for b in 0..<K {
            for j in 0..<nper {
                let p = inp[b * nper + j]
                for t in 0..<T {
                    let xb = x + (p * T + t) * d, ib = inj.p + (b * T + t) * nid + j * d
                    let gt: Float = K > 1 ? gate[t * K + b] : 1
                    for k in 0..<d { xb[k] += gt * ib[k] }
                }
            }
        }
        for l in 0..<c.layers {
            let out = l + 1 < c.layers ? cache[l + 1].x0.p : xL.p
            blockForward(l, out)
            cxs[l]?.forward(out, T)
            mbs[l]?.forward(out, T)
        }
        // ---- head: descending populations -> readout -> LayerNorm -> tied logits
        let nod = c.nOut * d
        for (j, p) in outp.enumerated() {
            for t in 0..<T {
                let xb = xL.p + (p * T + t) * d, fb = F.p + t * nod + j * d, wb = w.nOutW.p + j * d
                var s: Float = 0
                for k in 0..<d { s += xb[k] * xb[k] }
                let rr = 1 / (s / Float(d) + 1e-6).squareRoot()
                ro[j * T + t] = rr
                for k in 0..<d { fb[k] = xb[k] * rr * wb[k] }
            }
        }
        gemm(false, true, T, D, nod, 1, F.p, nod, w.readout.p, nod, 0, y.p, D)
        for t in 0..<T {
            let yb = y.p + t * D, xh = xhat.p + t * D, lb = ln.p + t * D
            var mu: Float = 0
            for k in 0..<D { mu += yb[k] }
            mu /= Float(D)
            var v: Float = 0
            for k in 0..<D { let q = yb[k] - mu; v += q * q }
            let rs = 1 / (v / Float(D) + 1e-5).squareRoot()
            rstd[t] = rs
            for k in 0..<D { xh[k] = (yb[k] - mu) * rs; lb[k] = xh[k] * w.normW[k] + w.normB[k] }
        }
        gemm(false, true, T, V, D, 1, ln.p, D, w.emb.p, D, 0, G.p, V)
        let sc = w.logitScale[0] / Float(D).squareRoot()
        var loss = 0.0
        for t in 0..<T {
            let gb = G.p + t * V, pb = probs.p + t * V
            var mx = -Float.infinity
            for v in 0..<V { pb[v] = sc * gb[v] + w.outBias[v]; mx = max(mx, pb[v]) }
            let target = pb[targets[t]]
            var s: Float = 0
            for v in 0..<V { pb[v] = expf(pb[v] - mx); s += pb[v] }
            let inv = 1 / s
            for v in 0..<V { pb[v] *= inv }
            loss += Double(logf(s) + mx - target)
        }
        lastLoss = loss / Double(T)
        return lastLoss
    }

    /// Next-byte probabilities at position t of the last forward.
    public func probsRow(_ t: Int) -> UnsafeBufferPointer<Float> {
        UnsafeBufferPointer(start: probs.p + t * cfg.vocab, count: cfg.vocab)
    }

    func blockForward(_ l: Int, _ out: UnsafeMutablePointer<Float>) {
        let c = cfg, P = c.P, d = c.d, T = self.T, th = c.th, sh = c.sh
        let C = cache[l], B = w.blocks[l]
        let dh = d / th, half = dh / 2, rows = P * T
        // ---- temporal attention inside each population
        popNorm(C.x0.p, B.n1.p, rows, T, hTmp.p, C.r1.p)                 // h1
        C.hm.p.update(from: hTmp.p, count: rows * d)
        for s in 1...c.membrane {                                          // hm_t = h1_t + sum_s mem_s * h1_{t-s}
            let mem = B.membrane.p + (s - 1) * P * d
            for p in 0..<P where T > s {
                for t in s..<T {
                    let hb = C.hm.p + (p * T + t) * d, src = hTmp.p + (p * T + t - s) * d, mb = mem + p * d
                    for k in 0..<d { hb[k] += mb[k] * src[k] }
                }
            }
        }
        pmm(C.hm.p, B.Wqkv.p, d, 3 * d, T, C.qkv.p)
        for p in 0..<P {                                                   // RoPE on q and k, per head
            for t in 0..<T {
                let src = C.qkv.p + (p * T + t) * 3 * d, qo = C.qr.p + (p * T + t) * d, ko = C.kr.p + (p * T + t) * d
                let cs = cosT.p + t * half, sn = sinT.p + t * half
                for hh in 0..<th {
                    let o = hh * dh
                    for i in 0..<half {
                        let a = src[o + i], b = src[o + half + i]
                        qo[o + i] = a * cs[i] - b * sn[i]; qo[o + half + i] = a * sn[i] + b * cs[i]
                        let ka = src[d + o + i], kb = src[d + o + half + i]
                        ko[o + i] = ka * cs[i] - kb * sn[i]; ko[o + half + i] = ka * sn[i] + kb * cs[i]
                    }
                }
            }
        }
        let scT = 1 / Float(dh).squareRoot()
        for p in 0..<P {
            for hh in 0..<th {
                let att = C.att.p + (p * th + hh) * T * T
                gemm(false, true, T, T, dh, scT, C.qr.p + p * T * d + hh * dh, d, C.kr.p + p * T * d + hh * dh, d,
                     0, att, T)
                for i in 0..<T { FlyBrainModel.softmaxRow(att + i * T, T) { $0 <= i } }
                gemm(false, false, T, dh, T, 1, att, T, C.qkv.p + p * T * 3 * d + 2 * d + hh * dh, 3 * d,
                     0, C.yt.p + p * T * d + hh * dh, d)
            }
        }
        C.x1.p.update(from: C.x0.p, count: rows * d)
        pmm(C.yt.p, B.WoT.p, d, d, T, C.x1.p, accumulate: true)
        // ---- synaptic attention across the population graph, per byte
        popNorm(C.x1.p, B.n2.p, rows, T, hTmp.p, C.r2.p)                 // h2
        pmm(hTmp.p, B.WqkvS.p, d, 3 * d, T, C.qkvs.p)
        if let mg = B.modGain {
            let inv = 1 / Float(mod.count)
            C.mvec.zero()
            for p in mod { for t in 0..<T { for k in 0..<d { C.mvec[t * d + k] += hTmp[(p * T + t) * d + k] * inv } } }
            gemm(false, false, T, sh, d, 1, C.mvec.p, d, mg.p, sh, 0, C.mt.p, sh)
            for i in 0..<(T * sh) { C.mt[i] = tanhf(C.mt[i]) }
        }
        let PP = P * P
        for i in 0..<PP {
            let sg = 1 / (1 + expf(-B.rho[i]))
            C.sig[i] = sg
            C.S[i] = dale[i] * (0.1 + 4.9 * sg)
        }
        let dhs = d / sh, ld3 = T * 3 * d, scS = 1 / Float(dhs).squareRoot()
        for t in 0..<T {
            for h in 0..<sh {
                let al = C.alpha.p + (t * sh + h) * PP
                let Q = C.qkvs.p + t * 3 * d + h * dhs
                gemm(false, true, P, P, dhs, scS, Q, ld3, Q + d, ld3, 0, al, P)
                let gain = B.priorGain[h] + (B.modGain != nil ? C.mt[t * sh + h] : 0)
                let eb = B.edgeBias.p + h * PP
                for i in 0..<PP { al[i] += eb[i] + gain * prior[i] }
                for i in 0..<P { FlyBrainModel.softmaxRow(al + i * P, P) { self.mask[i * P + $0] } }
                for i in 0..<PP { A2[i] = al[i] * C.S[i] }
                gemm(false, false, P, dhs, P, 1, A2.p, P, Q + 2 * d, ld3, 0, C.ys.p + t * d + h * dhs, T * d)
            }
        }
        C.x2.p.update(from: C.x1.p, count: rows * d)
        pmm(C.ys.p, B.WoS.p, d, d, T, C.x2.p, accumulate: true)
        // ---- population MLP (relu^2)
        popNorm(C.x2.p, B.n3.p, rows, T, hTmp.p, C.r3.p)                 // h3
        pmm(hTmp.p, B.W1.p, d, c.f, T, C.u.p)
        let nf = rows * c.f
        for i in 0..<nf { let r = max(C.u[i], 0); aTmp[i] = r * r }
        out.update(from: C.x2.p, count: rows * d)
        pmm(aTmp.p, B.W2.p, c.f, d, T, out, accumulate: true)
    }

    // MARK: - backward

    /// Gradients of the last forward's loss with respect to every parameter, into `g` (overwritten).
    public func backward() {
        let c = cfg, P = c.P, d = c.d, D = c.D, V = c.vocab, T = self.T
        g.zero()
        // ---- head
        let invT = 1 / Float(T)
        for t in 0..<T {
            let pb = probs.p + t * V, db = dl.p + t * V
            for v in 0..<V { db[v] = pb[v] * invT }
            db[tgt[t]] -= invT
        }
        let rootD = Float(D).squareRoot(), s = w.logitScale[0]
        var dsc: Float = 0
        for t in 0..<T {
            let db = dl.p + t * V, gb = G.p + t * V
            for v in 0..<V { g.outBias[v] += db[v]; dsc += db[v] * gb[v] }
        }
        g.logitScale[0] += dsc / rootD
        let k = s / rootD
        for i in 0..<(T * V) { dl[i] *= k }                                  // dl is now dG
        gemm(false, false, T, D, V, 1, dl.p, V, w.emb.p, D, 0, dln.p, D)
        gemm(true, false, V, D, T, 1, dl.p, V, ln.p, D, 1, g.emb.p, D)
        for t in 0..<T {
            let dlb = dln.p + t * D, xh = xhat.p + t * D, dyb = dy.p + t * D
            var m1: Float = 0, m2: Float = 0
            for q in 0..<D {
                g.normW[q] += dlb[q] * xh[q]; g.normB[q] += dlb[q]
                let dxh = dlb[q] * w.normW[q]
                m1 += dxh; m2 += dxh * xh[q]
            }
            m1 /= Float(D); m2 /= Float(D)
            let rs = rstd[t]
            for q in 0..<D { dyb[q] = rs * (dlb[q] * w.normW[q] - m1 - xh[q] * m2) }
        }
        let nod = c.nOut * d
        gemm(true, false, D, nod, T, 1, dy.p, D, F.p, nod, 1, g.readout.p, nod)
        gemm(false, false, T, nod, D, 1, dy.p, D, w.readout.p, nod, 0, dF.p, nod)
        dX.zero()
        for (j, p) in outp.enumerated() {
            for t in 0..<T {
                let db = dF.p + t * nod + j * d, xb = xL.p + (p * T + t) * d, wb = w.nOutW.p + j * d
                let gw = g.nOutW.p + j * d, xo = dX.p + (p * T + t) * d
                let rr = ro[j * T + t]
                var sum: Float = 0
                for q in 0..<d { gw[q] += db[q] * xb[q] * rr; sum += db[q] * wb[q] * xb[q] }
                sum /= Float(d)
                let r3 = rr * rr * rr
                for q in 0..<d { xo[q] += rr * db[q] * wb[q] - xb[q] * r3 * sum }
            }
        }
        // ---- blocks, last to first; dX holds the gradient of the state
        for l in stride(from: c.layers - 1, through: 0, by: -1) {
            mbs[l]?.backward(dX.p, T)
            cxs[l]?.backward(dX.p, T)
            blockBackward(l)
        }
        // ---- embed
        for p in 0..<P {
            for t in 0..<T { for q in 0..<d { g.rest[p * d + q] += dX[(p * T + t) * d + q] } }
        }
        let nper = c.nIn / K, nid = nper * d
        for b in 0..<K {                                                 // dinj [K][T][nid]
            for j in 0..<nper {
                let p = inp[b * nper + j]
                for t in 0..<T { (dinj.p + (b * T + t) * nid + j * d).update(from: dX.p + (p * T + t) * d, count: d) }
            }
        }
        de.zero()
        if let r = w.router, let gr = g.router {                         // through the gate, then the router's softmax
            for t in 0..<T {
                var mean: Float = 0
                for b in 0..<K {
                    let db = dinj.p + (b * T + t) * nid, ib = inj.p + (b * T + t) * nid
                    var s: Float = 0
                    for q in 0..<nid { s += db[q] * ib[q] }
                    drl[t * K + b] = s
                    mean += gate[t * K + b] * s
                    let gt = gate[t * K + b]
                    for q in 0..<nid { db[q] *= gt }
                }
                for b in 0..<K { drl[t * K + b] = gate[t * K + b] * (drl[t * K + b] - mean) }
            }
            gemm(true, false, K, D, T, 1, drl.p, K, e.p, D, 1, gr.p, D)
            gemm(false, false, T, D, K, 1, drl.p, K, r.p, D, 1, de.p, D)
        }
        for b in 0..<K {
            gemm(true, false, D, nid, T, 1, e.p, D, dinj.p + b * T * nid, nid, 1, g.inject.p + b * D * nid, nid)
            gemm(false, true, T, D, nid, 1, dinj.p + b * T * nid, nid, w.inject.p + b * D * nid, nid, 1, de.p, D)
        }
        for t in 0..<T {
            let gb = g.emb.p + ids[t] * D, db = de.p + t * D
            for q in 0..<D { gb[q] += db[q] }
        }
    }

    func blockBackward(_ l: Int) {
        let c = cfg, P = c.P, d = c.d, T = self.T, th = c.th, sh = c.sh, f = c.f
        let C = cache[l], B = w.blocks[l], GB = g.blocks[l]
        let rows = P * T, dh = d / th, half = dh / 2, PP = P * P
        // ---- MLP: x3 = x2 + relu(h3 W1)^2 W2
        let nf = rows * f
        for i in 0..<nf { let r = max(C.u[i], 0); aTmp[i] = r * r }
        for p in 0..<P {
            gemm(true, false, f, d, T, 1, aTmp.p + p * T * f, f, dX.p + p * T * d, d, 1, GB.W2.p + p * f * d, d)
            gemm(false, true, T, f, d, 1, dX.p + p * T * d, d, B.W2.p + p * f * d, d, 0, dA.p + p * T * f, f)
        }
        for i in 0..<nf { dA[i] *= 2 * max(C.u[i], 0) }                       // du
        popNorm(C.x2.p, B.n3.p, rows, T, hTmp.p, dTmp.p)                      // h3 (dTmp: r, unused)
        for p in 0..<P {
            gemm(true, false, d, f, T, 1, hTmp.p + p * T * d, d, dA.p + p * T * f, f, 1, GB.W1.p + p * d * f, f)
            gemm(false, true, T, d, f, 1, dA.p + p * T * f, f, B.W1.p + p * d * f, f, 0, dTmp.p + p * T * d, d)
        }
        popNormBack(dTmp.p, C.x2.p, C.r3.p, B.n3.p, rows, T, dX.p, GB.n3.p)
        // ---- synaptic: x2 = x1 + ys Wo_s
        for p in 0..<P {
            gemm(true, false, d, d, T, 1, C.ys.p + p * T * d, d, dX.p + p * T * d, d, 1, GB.WoS.p + p * d * d, d)
            gemm(false, true, T, d, d, 1, dX.p + p * T * d, d, B.WoS.p + p * d * d, d, 0, dTmp.p + p * T * d, d)  // dys
        }
        dQKV.zero(); dSacc.zero(); dm.zero()
        let dhs = d / sh, ld3 = T * 3 * d, scS = 1 / Float(dhs).squareRoot()
        for t in 0..<T {
            for h in 0..<sh {
                let al = C.alpha.p + (t * sh + h) * PP
                let Q = C.qkvs.p + t * 3 * d + h * dhs
                let dYs = dTmp.p + t * d + h * dhs
                let dQ = dQKV.p + t * 3 * d + h * dhs
                for i in 0..<PP { A2[i] = al[i] * C.S[i] }
                gemm(false, true, P, P, dhs, 1, dYs, T * d, Q + 2 * d, ld3, 0, dPP.p, P)          // dA2
                gemm(true, false, P, dhs, P, 1, A2.p, P, dYs, T * d, 0, dQ + 2 * d, ld3)          // dV
                for i in 0..<PP { dSacc[i] += dPP[i] * al[i]; dPP[i] *= C.S[i] }               // dalpha
                var acc: Float = 0
                let geb = GB.edgeBias.p + h * PP
                for i in 0..<P {
                    let ar = al + i * P, dr = dPP.p + i * P, out = dPP2.p + i * P
                    var sum: Float = 0
                    for j in 0..<P { sum += ar[j] * dr[j] }
                    for j in 0..<P {
                        let v = ar[j] * (dr[j] - sum)
                        out[j] = v; geb[i * P + j] += v; acc += v * prior[i * P + j]
                    }
                }
                GB.priorGain[h] += acc
                if B.modGain != nil { let m = C.mt[t * sh + h]; dm[t * sh + h] = acc * (1 - m * m) }
                gemm(false, false, P, dhs, P, scS, dPP2.p, P, Q + d, ld3, 0, dQ, ld3)              // dQ
                gemm(true, false, P, dhs, P, scS, dPP2.p, P, Q, ld3, 0, dQ + d, ld3)               // dK
            }
        }
        for i in 0..<PP {
            let sg = C.sig[i]
            GB.rho[i] += dSacc[i] * dale[i] * 4.9 * sg * (1 - sg)
        }
        popNorm(C.x1.p, B.n2.p, rows, T, hTmp.p, dTmp.p)                      // h2 (dTmp: r, unused)
        for p in 0..<P {
            gemm(true, false, d, 3 * d, T, 1, hTmp.p + p * T * d, d, dQKV.p + p * T * 3 * d, 3 * d, 1,
                 GB.WqkvS.p + p * d * 3 * d, 3 * d)
            gemm(false, true, T, d, 3 * d, 1, dQKV.p + p * T * 3 * d, 3 * d, B.WqkvS.p + p * d * 3 * d, 3 * d, 0,
                 dTmp.p + p * T * d, d)                                       // dh2
        }
        if let mg = B.modGain, let gmg = GB.modGain {
            gemm(true, false, d, sh, T, 1, C.mvec.p, d, dm.p, sh, 1, gmg.p, sh)
            gemm(false, true, T, d, sh, 1, dm.p, sh, mg.p, sh, 0, dmvec.p, d)
            let inv = 1 / Float(mod.count)
            for p in mod { for t in 0..<T { for q in 0..<d { dTmp[(p * T + t) * d + q] += dmvec[t * d + q] * inv } } }
        }
        popNormBack(dTmp.p, C.x1.p, C.r2.p, B.n2.p, rows, T, dX.p, GB.n2.p)
        // ---- temporal: x1 = x0 + attention(RoPE(q), RoPE(k), v) Wo_t
        for p in 0..<P {
            gemm(true, false, d, d, T, 1, C.yt.p + p * T * d, d, dX.p + p * T * d, d, 1, GB.WoT.p + p * d * d, d)
            gemm(false, true, T, d, d, 1, dX.p + p * T * d, d, B.WoT.p + p * d * d, d, 0, dTmp.p + p * T * d, d)  // dyt
        }
        dQKV.zero()
        let scT = 1 / Float(dh).squareRoot()
        for p in 0..<P {
            for hh in 0..<th {
                let att = C.att.p + (p * th + hh) * T * T
                let dyh = dTmp.p + p * T * d + hh * dh
                let vh = C.qkv.p + p * T * 3 * d + 2 * d + hh * dh
                gemm(false, true, T, T, dh, 1, dyh, d, vh, 3 * d, 0, dTT.p, T)                         // dP
                gemm(true, false, T, dh, T, 1, att, T, dyh, d, 0, dQKV.p + p * T * 3 * d + 2 * d + hh * dh, 3 * d)  // dv
                for i in 0..<T {
                    let ar = att + i * T, dr = dTT.p + i * T
                    var sum: Float = 0
                    for j in 0...i { sum += ar[j] * dr[j] }
                    for j in 0..<T { dr[j] = j <= i ? ar[j] * (dr[j] - sum) : 0 }
                }
                gemm(false, false, T, dh, T, scT, dTT.p, T, C.kr.p + p * T * d + hh * dh, d, 0, dQr.p + p * T * d + hh * dh, d)
                gemm(true, false, T, dh, T, scT, dTT.p, T, C.qr.p + p * T * d + hh * dh, d, 0, dKr.p + p * T * d + hh * dh, d)
            }
        }
        for p in 0..<P {                                                       // RoPE backward into dq, dk
            for t in 0..<T {
                let dq = dQKV.p + (p * T + t) * 3 * d, a = dQr.p + (p * T + t) * d, b = dKr.p + (p * T + t) * d
                let cs = cosT.p + t * half, sn = sinT.p + t * half
                for hh in 0..<th {
                    let o = hh * dh
                    for i in 0..<half {
                        let d1 = a[o + i], d2 = a[o + half + i]
                        dq[o + i] = d1 * cs[i] + d2 * sn[i]; dq[o + half + i] = -d1 * sn[i] + d2 * cs[i]
                        let e1 = b[o + i], e2 = b[o + half + i]
                        dq[d + o + i] = e1 * cs[i] + e2 * sn[i]; dq[d + o + half + i] = -e1 * sn[i] + e2 * cs[i]
                    }
                }
            }
        }
        for p in 0..<P {
            gemm(true, false, d, 3 * d, T, 1, C.hm.p + p * T * d, d, dQKV.p + p * T * 3 * d, 3 * d, 1,
                 GB.Wqkv.p + p * d * 3 * d, 3 * d)
            gemm(false, true, T, d, 3 * d, 1, dQKV.p + p * T * 3 * d, 3 * d, B.Wqkv.p + p * d * 3 * d, 3 * d, 0,
                 dTmp.p + p * T * d, d)                                        // dhm
        }
        // membrane backward: dh1_t = dhm_t + sum_s mem_s * dhm_{t+s}; dmem_s += sum_{t>=s} dhm_t * h1_{t-s}
        popNorm(C.x0.p, B.n1.p, rows, T, hTmp.p, dQr.p)                       // h1 (dQr: r, unused)
        dKr.p.update(from: dTmp.p, count: rows * d)                            // dKr: dh1
        for s in 1...c.membrane {
            let mem = B.membrane.p + (s - 1) * P * d, gm = GB.membrane.p + (s - 1) * P * d
            for p in 0..<P where T > s {
                for t in s..<T {
                    let dhb = dTmp.p + (p * T + t) * d, h1b = hTmp.p + (p * T + t - s) * d
                    let o = dKr.p + (p * T + t - s) * d
                    for q in 0..<d { o[q] += mem[p * d + q] * dhb[q]; gm[p * d + q] += dhb[q] * h1b[q] }
                }
            }
        }
        popNormBack(dKr.p, C.x0.p, C.r1.p, B.n1.p, rows, T, dX.p, GB.n1.p)
    }
}

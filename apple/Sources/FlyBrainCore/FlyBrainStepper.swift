import Foundation

/// Byte-by-byte inference for generation: the same numbers as `FlyBrainModel.forward`, but each new byte costs one
/// position instead of the whole window, because the keys and values of earlier bytes are kept.
///
/// The model is causal, so position t of a full forward depends only on bytes 0...t. `feed` computes exactly that
/// position and returns the next-byte probabilities. Tests compare it with the full forward.
/// It reads the model's weights (no copy), keeps no gradients, and is not thread-safe.
public final class FlyBrainStepper: FlyStepper {
    let m: FlyBrainModel
    public let maxT: Int
    public private(set) var t = 0                 // bytes fed since the last reset

    // per block: PopNorm'd inputs (for the membrane kernel), rotated keys and values of every earlier byte, [t][P][d]
    let h1Hist: [Buf], krHist: [Buf], vHist: [Buf]
    // central complex [t][Dc]; mushroom body keys [t][H * Kh], values [t][H * vd], write strengths [t][H]
    var cxK: [Int: Buf] = [:], cxV: [Int: Buf] = [:]
    var mbK: [Int: Buf] = [:], mbV: [Int: Buf] = [:], mbB: [Int: Buf] = [:]
    // scratch
    let x: Buf, x1: Buf, h: Buf, hm: Buf, qkv: Buf, y: Buf, ys: Buf, al: Buf, A2: Buf, S: Buf, u: Buf
    let e: Buf, inj: Buf, gate: Buf, F: Buf, yv: Buf, ln: Buf, probs: Buf, sc: Buf
    let cz: Buf, czn: Buf, czh: Buf, ch: Buf, cqkv: Buf, cq: Buf, cy: Buf
    let mz: Buf, mzn: Buf, mzh: Buf, mk: Buf, mv: Buf, my: Buf, mo: Buf, md: Buf
    var sortBuf: [Float] = []

    public init(model: FlyBrainModel) {
        m = model
        maxT = model.maxT
        let c = model.cfg, P = c.P, d = c.d, T = maxT
        h1Hist = (0..<c.layers).map { _ in Buf(T * P * d) }
        krHist = (0..<c.layers).map { _ in Buf(T * P * d) }
        vHist = (0..<c.layers).map { _ in Buf(T * P * d) }
        x = Buf(P * d); x1 = Buf(P * d); h = Buf(P * d); hm = Buf(P * d); qkv = Buf(P * 3 * d); y = Buf(P * d)
        ys = Buf(P * d); al = Buf(P * P); A2 = Buf(P * P); S = Buf(P * P); u = Buf(P * c.f)
        e = Buf(c.D); inj = Buf(c.nIn * d); gate = Buf(c.brains); F = Buf(c.nOut * d); yv = Buf(c.D); ln = Buf(c.D)
        probs = Buf(c.vocab); sc = Buf(T)
        var nd = 1, Dc = 1, nz = 1, HK = 1, Hv = 1, nmd = 1, ndd = 1
        for (l, cx) in model.cxs {
            cxK[l] = Buf(T * cx.Dc); cxV[l] = Buf(T * cx.Dc)
            nd = cx.nd; Dc = cx.Dc
        }
        for (l, mb) in model.mbs {
            mbK[l] = Buf(T * mb.H * mb.Kh); mbV[l] = Buf(T * mb.H * mb.vd); mbB[l] = Buf(T * mb.H)
            nz = mb.nz; HK = mb.H * mb.Kh; Hv = mb.H * mb.vd; nmd = mb.nmd; ndd = mb.ndd
            sortBuf = [Float](repeating: 0, count: mb.Kh)
        }
        cz = Buf(nd); czn = Buf(nd); czh = Buf(nd); ch = Buf(Dc); cqkv = Buf(3 * Dc); cq = Buf(Dc); cy = Buf(Dc)
        mz = Buf(nz); mzn = Buf(nz); mzh = Buf(nz); mk = Buf(HK); mv = Buf(Hv); my = Buf(Hv); mo = Buf(nmd); md = Buf(ndd)
    }

    /// Forget every byte fed so far.
    public func reset() { t = 0 }

    /// Next-byte probabilities after the last `feed` (valid until the next call).
    public var probabilities: UnsafeBufferPointer<Float> { UnsafeBufferPointer(start: probs.p, count: m.cfg.vocab) }

    /// Feeds a whole context from scratch (its last `maxT` bytes) and returns the probabilities of the byte after it.
    @discardableResult
    public func prime(_ ids: [Int]) -> UnsafeBufferPointer<Float> {
        reset()
        for b in ids.suffix(maxT) { feed(b) }
        return probabilities
    }

    /// Adds one byte and returns the probabilities of the next one. When the window is full it starts again from
    /// the newest half of the window, given in `history` (the bytes fed so far, oldest first, including `id`).
    @discardableResult
    public func feed(_ id: Int, history: [Int]?) -> UnsafeBufferPointer<Float> {
        if t >= maxT {
            guard let hist = history else { preconditionFailure("window full: pass the history or reset") }
            reset()
            for b in hist.suffix(maxT / 2) { step(b) }
            return probabilities
        }
        step(id)
        return probabilities
    }

    @inline(__always)
    func norm(_ src: UnsafePointer<Float>, _ w: UnsafePointer<Float>, _ rows: Int, _ d: Int, _ out: UnsafeMutablePointer<Float>) {
        for r in 0..<rows {
            let xb = src + r * d, ob = out + r * d, wb = w + r * d
            var s: Float = 0
            for k in 0..<d { s += xb[k] * xb[k] }
            let rr = 1 / (s / Float(d) + 1e-6).squareRoot()
            for k in 0..<d { ob[k] = xb[k] * rr * wb[k] }
        }
    }

    func step(_ id: Int) {
        let c = m.cfg, w = m.w, P = c.P, d = c.d, D = c.D, V = c.vocab, K = m.K
        let pos = t
        // ---- embed
        e.p.update(from: w.emb.p + id * D, count: D)
        let nper = c.nIn / K, nid = nper * d
        for b in 0..<K { gemm(false, false, 1, nid, D, 1, e.p, D, w.inject.p + b * D * nid, nid, 0, inj.p + b * nid, nid) }
        if let r = w.router {
            gemm(false, true, 1, K, D, 1, e.p, D, r.p, D, 0, gate.p, K)
            FlyBrainModel.softmaxRow(gate.p, K) { _ in true }
        }
        x.p.update(from: w.rest.p, count: P * d)
        for b in 0..<K {
            let gt: Float = K > 1 ? gate[b] : 1
            for j in 0..<nper {
                let xb = x.p + m.inp[b * nper + j] * d, ib = inj.p + b * nid + j * d
                for k in 0..<d { xb[k] += gt * ib[k] }
            }
        }
        for l in 0..<c.layers {
            block(l, pos)
            if let cx = m.cxs[l] { centralComplex(cx, l, pos) }
            if let mb = m.mbs[l] { mushroomBody(mb, l, pos) }
        }
        // ---- head
        for (j, p) in m.outp.enumerated() {
            let xb = x.p + p * d, fb = F.p + j * d, wb = w.nOutW.p + j * d
            var s: Float = 0
            for k in 0..<d { s += xb[k] * xb[k] }
            let rr = 1 / (s / Float(d) + 1e-6).squareRoot()
            for k in 0..<d { fb[k] = xb[k] * rr * wb[k] }
        }
        let nod = c.nOut * d
        gemm(false, true, 1, D, nod, 1, F.p, nod, w.readout.p, nod, 0, yv.p, D)
        var mu: Float = 0
        for k in 0..<D { mu += yv[k] }
        mu /= Float(D)
        var va: Float = 0
        for k in 0..<D { let q = yv[k] - mu; va += q * q }
        let rs = 1 / (va / Float(D) + 1e-5).squareRoot()
        for k in 0..<D { ln[k] = (yv[k] - mu) * rs * w.normW[k] + w.normB[k] }
        gemm(false, true, 1, V, D, w.logitScale[0] / Float(D).squareRoot(), ln.p, D, w.emb.p, D, 0, probs.p, V)
        for v in 0..<V { probs[v] += w.outBias[v] }
        FlyBrainModel.softmaxRow(probs.p, V) { _ in true }
        t += 1
    }

    func block(_ l: Int, _ pos: Int) {
        let c = m.cfg, B = m.w.blocks[l], P = c.P, d = c.d, th = c.th, sh = c.sh
        let dh = d / th, half = dh / 2, PP = P * P
        // ---- temporal attention inside each population
        let h1 = h1Hist[l].p + pos * P * d
        norm(x.p, B.n1.p, P, d, h1)
        hm.p.update(from: h1, count: P * d)
        if c.membrane >= 1 {
            for s in 1...c.membrane where pos >= s {
                let mem = B.membrane.p + (s - 1) * P * d, src = h1Hist[l].p + (pos - s) * P * d
                for i in 0..<(P * d) { hm[i] += mem[i] * src[i] }
            }
        }
        let kr = krHist[l].p + pos * P * d, vv = vHist[l].p + pos * P * d
        let cs = m.cosT.p + pos * half, sn = m.sinT.p + pos * half
        let scT = 1 / Float(dh).squareRoot()
        for p in 0..<P {
            let q = qkv.p + p * 3 * d
            gemm(false, false, 1, 3 * d, d, 1, hm.p + p * d, d, B.Wqkv.p + p * d * 3 * d, 3 * d, 0, q, 3 * d)
            let ko = kr + p * d
            for hh in 0..<th {                                             // RoPE at this position, q in place
                let o = hh * dh
                for i in 0..<half {
                    let a = q[o + i], b = q[o + half + i]
                    q[o + i] = a * cs[i] - b * sn[i]; q[o + half + i] = a * sn[i] + b * cs[i]
                    let ka = q[d + o + i], kb = q[d + o + half + i]
                    ko[o + i] = ka * cs[i] - kb * sn[i]; ko[o + half + i] = ka * sn[i] + kb * cs[i]
                }
            }
            (vv + p * d).update(from: q + 2 * d, count: d)
            for hh in 0..<th {
                let o = hh * dh
                var mx = -Float.infinity
                for s in 0...pos {
                    let kb = krHist[l].p + (s * P + p) * d + o
                    var dot: Float = 0
                    for i in 0..<dh { dot += q[o + i] * kb[i] }
                    sc[s] = dot * scT; mx = max(mx, sc[s])
                }
                var sum: Float = 0
                for s in 0...pos { sc[s] = expf(sc[s] - mx); sum += sc[s] }
                let yb = y.p + p * d + o
                for i in 0..<dh { yb[i] = 0 }
                let inv = 1 / sum
                for s in 0...pos {
                    let vb = vHist[l].p + (s * P + p) * d + o, a = sc[s] * inv
                    for i in 0..<dh { yb[i] += a * vb[i] }
                }
            }
            gemm(false, false, 1, d, d, 1, y.p + p * d, d, B.WoT.p + p * d * d, d, 0, x1.p + p * d, d)
        }
        for i in 0..<(P * d) { x1[i] += x[i] }
        // ---- synaptic attention across the population graph
        norm(x1.p, B.n2.p, P, d, h.p)
        for p in 0..<P { gemm(false, false, 1, 3 * d, d, 1, h.p + p * d, d, B.WqkvS.p + p * d * 3 * d, 3 * d, 0, qkv.p + p * 3 * d, 3 * d) }
        let dhs = d / sh, scS = 1 / Float(dhs).squareRoot()
        for i in 0..<PP { S[i] = m.dale[i] * (0.1 + 4.9 / (1 + expf(-B.rho[i]))) }
        for hh in 0..<sh {
            var gain = B.priorGain[hh]
            if let mg = B.modGain {
                var acc: Float = 0
                let inv = 1 / Float(m.mod.count)
                for k in 0..<d {
                    var mvec: Float = 0
                    for p in m.mod { mvec += h[p * d + k] }
                    acc += mvec * inv * mg[k * sh + hh]
                }
                gain += tanhf(acc)
            }
            let Q = qkv.p + hh * dhs
            gemm(false, true, P, P, dhs, scS, Q, 3 * d, Q + d, 3 * d, 0, al.p, P)
            let eb = B.edgeBias.p + hh * PP
            for i in 0..<PP { al[i] += eb[i] + gain * m.prior[i] }
            for i in 0..<P { FlyBrainModel.softmaxRow(al.p + i * P, P) { self.m.mask[i * P + $0] } }
            for i in 0..<PP { A2[i] = al[i] * S[i] }
            gemm(false, false, P, dhs, P, 1, A2.p, P, Q + 2 * d, 3 * d, 0, ys.p + hh * dhs, d)
        }
        for p in 0..<P { gemm(false, false, 1, d, d, 1, ys.p + p * d, d, B.WoS.p + p * d * d, d, 1, x1.p + p * d, d) }
        // ---- population MLP (relu^2); x1 is x2 now
        norm(x1.p, B.n3.p, P, d, h.p)
        let f = c.f
        for p in 0..<P {
            let ub = u.p + p * f
            gemm(false, false, 1, f, d, 1, h.p + p * d, d, B.W1.p + p * d * f, f, 0, ub, f)
            for i in 0..<f { let r = max(ub[i], 0); ub[i] = r * r }
            (x.p + p * d).update(from: x1.p + p * d, count: d)
            gemm(false, false, 1, d, f, 1, ub, f, B.W2.p + p * f * d, d, 1, x.p + p * d, d)
        }
    }

    func centralComplex(_ cx: CXMixer, _ l: Int, _ pos: Int) {
        let d = cx.d, nd = cx.nd, Dc = cx.Dc, H = cx.H, dh = cx.dh, half = dh / 2
        for (j, p) in cx.idx.enumerated() { (cz.p + j * d).update(from: x.p + p * d, count: d) }
        var r: Float = 0
        layerNormRows(cz.p, 1, nd, cx.normW.p, cx.normB.p, czn.p, czh.p, &r)
        gemm(false, true, 1, Dc, nd, 1, czn.p, nd, cx.up.p, nd, 0, ch.p, Dc)
        gemm(false, true, 1, 3 * Dc, Dc, 1, ch.p, Dc, cx.qkvW.p, Dc, 0, cqkv.p, 3 * Dc)
        let kh = cxK[l]!, vh = cxV[l]!
        let ko = kh.p + pos * Dc
        let cs = cx.cosT.p + pos * half, sn = cx.sinT.p + pos * half
        for hh in 0..<H {
            let b = hh * dh
            for i in 0..<half {
                let a1 = cqkv[b + i], a2 = cqkv[b + half + i]
                cq[b + i] = a1 * cs[i] - a2 * sn[i]; cq[b + half + i] = a1 * sn[i] + a2 * cs[i]
                let k1 = cqkv[Dc + b + i], k2 = cqkv[Dc + b + half + i]
                ko[b + i] = k1 * cs[i] - k2 * sn[i]; ko[b + half + i] = k1 * sn[i] + k2 * cs[i]
            }
        }
        (vh.p + pos * Dc).update(from: cqkv.p + 2 * Dc, count: Dc)
        let scale = 1 / Float(dh).squareRoot()
        for hh in 0..<H {
            let o = hh * dh
            var mx = -Float.infinity
            for s in 0...pos {
                let kb = kh.p + s * Dc + o
                var dot: Float = 0
                for i in 0..<dh { dot += cq[o + i] * kb[i] }
                sc[s] = dot * scale; mx = max(mx, sc[s])
            }
            var sum: Float = 0
            for s in 0...pos { sc[s] = expf(sc[s] - mx); sum += sc[s] }
            for i in 0..<dh { cy[o + i] = 0 }
            let inv = 1 / sum
            for s in 0...pos {
                let vb = vh.p + s * Dc + o, a = sc[s] * inv
                for i in 0..<dh { cy[o + i] += a * vb[i] }
            }
        }
        gemm(false, true, 1, Dc, Dc, 1, cy.p, Dc, cx.o.p, Dc, 1, ch.p, Dc)             // h2 = h + y o^T
        gemm(false, true, 1, nd, Dc, 1, ch.p, Dc, cx.down.p, Dc, 0, cz.p, nd)
        for (j, p) in cx.idx.enumerated() { for k in 0..<d { x[p * d + k] += cz[j * d + k] } }
    }

    func mushroomBody(_ mb: MBMemory, _ l: Int, _ pos: Int) {
        let d = mb.d, H = mb.H, Kh = mb.Kh, vd = mb.vd, nz = mb.nz, HK = H * Kh, Hv = H * vd
        for (j, p) in mb.zIdx.enumerated() { (mz.p + j * d).update(from: x.p + p * d, count: d) }
        for (j, p) in mb.dan.enumerated() { (md.p + j * d).update(from: x.p + p * d, count: d) }
        var r: Float = 0
        layerNormRows(mz.p, 1, nz, mb.normW.p, mb.normB.p, mzn.p, mzh.p, &r)
        let kh = mbK[l]!, vh = mbV[l]!, bh = mbB[l]!
        let kt = kh.p + pos * HK
        gemm(false, true, 1, HK, mb.nkd, 1, mzn.p, nz, mb.key.p, mb.nkd, 0, kt, HK)
        for hh in 0..<H {
            let kb = kt + hh * Kh
            for i in 0..<Kh { let v = max(kb[i], 0); kb[i] = v; sortBuf[i] = v }
            sortBuf.sort(by: >)
            let thr = sortBuf[mb.keep - 1]
            var s: Float = 0
            for i in 0..<Kh {
                if !(kb[i] >= thr && kb[i] > 0) { kb[i] = 0 }
                s += kb[i] * kb[i]
            }
            let inv = 1 / (s.squareRoot() + 1e-6)
            for i in 0..<Kh { kb[i] *= inv }
        }
        gemm(false, true, 1, Hv, nz, 1, mzn.p, nz, mb.val.p, nz, 0, vh.p + pos * Hv, Hv)
        gemm(false, true, 1, H, mb.ndd, 1, md.p, mb.ndd, mb.betaW.p, mb.ndd, 0, bh.p + pos * H, H)
        for hh in 0..<H { bh[pos * H + hh] = 1 / (1 + expf(-(bh[pos * H + hh] + mb.betaB[hh]))) }
        my.zero()
        for hh in 0..<H {                                                      // recall from the earlier bytes only
            let ls = -log1pf(expf(-mb.decay[hh]))
            let kb = kt + hh * Kh
            for s in 0..<pos {
                let ks = kh.p + s * HK + hh * Kh
                var dot: Float = 0
                for i in 0..<Kh { dot += kb[i] * ks[i] }
                let wgt = expf(ls * Float(pos - s)) * dot * bh[s * H + hh]
                if wgt == 0 { continue }
                let vs = vh.p + s * Hv + hh * vd
                for i in 0..<vd { my[hh * vd + i] += wgt * vs[i] }
            }
        }
        gemm(false, true, 1, mb.nmd, Hv, 1, my.p, Hv, mb.out.p, Hv, 0, mo.p, mb.nmd)
        for (j, p) in mb.mbon.enumerated() { for k in 0..<d { x[p * d + k] += mo[j * d + k] } }
    }
}

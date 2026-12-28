import Foundation

/// `slice` in the manifest of a FlyFormer-S brain.
public struct SliceInfo: Codable {
    public let heads: Int
    public let headDim: Int
    public let hidden: Int       // SwiGLU width
    public let cx: [Int]         // stream dims of the central-complex populations (set the attention positions)
    public let dan: [Int]        // stream dims of the dopamine populations (set the attention head gains)
}

/// FlyFormer-S (src/flymind.py FlySlice, --fs-io full): a transformer-width stream [T][D] in which every dim belongs
/// to one fly population. Per block:
///   state      u = LN(x); cand = u (M * gain * Ws)^T; z = u (M * Wa)^T + ba; a = sigmoid(z), 0 at the first byte;
///              h_t = a_t h_{t-1} + (1 - sigmoid(z_t)) cand_t; x += h (own * Wo)^T
///              (M: wiring between populations, gain: Dale sign x learned synapse strength, own: same population)
///   attention  u = LN(x); positions p_t = sum_{s=1..t} (1 + 0.5 tanh(u_s[cx] . wc)), central-complex path integration;
///              causal attention with RoPE at those positions; head h scaled by 1 + tanh(u[dan] . Wd[:, h]), dopamine
///   MLP        SwiGLU
/// Forward and backward follow apple/tools/reference_slice.py, which is checked against PyTorch autograd.
public final class FlySliceModel: FlyModel {
    public let cfg: FlyConfig
    public let info: SliceInfo
    public let w: PlainWeights, g: PlainWeights
    public var params: TensorSet { w }
    public var grads: TensorSet { g }
    public var seq: Int { cfg.seq }
    public let lossOffset = 0.0
    let D: Int, L: Int, H: Int, hd: Int, Dq: Int, Hm: Int, maxT: Int
    let M: Buf, own: Buf, sign: Buf            // [D][D], row = receiving dim
    let freq: [Float]

    struct Block {
        let n1W, n1B, rho, Ws, Wa, ba, Wo, lnW, lnB, wc, Wd, qkv, out, mnW, mnB, up, down: Buf
        init(_ t: PlainWeights, _ l: Int, _ D: Int, _ Dq: Int, _ Hm: Int, _ ncx: Int, _ ndan: Int, _ H: Int) throws {
            let p = "blocks.\(l)."
            n1W = try t.get(p + "n1.weight", D); n1B = try t.get(p + "n1.bias", D)
            rho = try t.get(p + "rho", D * D); Ws = try t.get(p + "Ws", D * D); Wa = try t.get(p + "Wa", D * D)
            ba = try t.get(p + "ba", D); Wo = try t.get(p + "Wo", D * D)
            lnW = try t.get(p + "ln.weight", D); lnB = try t.get(p + "ln.bias", D)
            wc = try t.get(p + "wc", ncx); Wd = try t.get(p + "Wd", ndan * H)
            qkv = try t.get(p + "attn.qkv.weight", 3 * Dq * D); out = try t.get(p + "attn.out.weight", D * Dq)
            mnW = try t.get(p + "mlp.norm.weight", D); mnB = try t.get(p + "mlp.norm.bias", D)
            up = try t.get(p + "mlp.up.weight", 2 * Hm * D); down = try t.get(p + "mlp.down.weight", D * Hm)
        }
        static let tensors = 17
    }
    let wb: [Block], gb: [Block]
    let emb: Buf, normW: Buf, normB: Buf, outBias: Buf, logitScale: Buf
    let gEmb: Buf, gNormW: Buf, gNormB: Buf, gOutBias: Buf, gLogitScale: Buf

    final class Cache {
        let u1, u1hat, u1r, sg, A, Bm, cand, sz, hs, u2, u2hat, u2r, th, pos, cs, sn, tg, qkv, qr, kr, att, y, yg,
            n, u3hat, u3r, ab: Buf
        init(_ T: Int, _ D: Int, _ Dq: Int, _ Hm: Int, _ H: Int, _ hd: Int) {
            u1 = Buf(T * D); u1hat = Buf(T * D); u1r = Buf(T); sg = Buf(D * D); A = Buf(D * D); Bm = Buf(D * D)
            cand = Buf(T * D); sz = Buf(T * D); hs = Buf(T * D); u2 = Buf(T * D); u2hat = Buf(T * D); u2r = Buf(T)
            th = Buf(T); pos = Buf(T); cs = Buf(T * hd / 2); sn = Buf(T * hd / 2); tg = Buf(T * H)
            qkv = Buf(T * 3 * Dq); qr = Buf(T * Dq); kr = Buf(T * Dq); att = Buf(H * T * T); y = Buf(T * Dq)
            yg = Buf(T * Dq); n = Buf(T * D); u3hat = Buf(T * D); u3r = Buf(T); ab = Buf(T * 2 * Hm)
        }
    }
    let cache: [Cache]
    let x: Buf, x2: Buf, xhat: Buf, rstd: Buf, ln: Buf, G: Buf, probs: Buf
    let dX: Buf, tmp: Buf, du: Buf, act: Buf, dact: Buf, dab: Buf, dyg: Buf, dqkv: Buf, dQr: Buf, dKr: Buf, dTT: Buf,
        dpos: Buf, dm: Buf, sDD: Buf, OW: Buf, dh: Buf, dcand: Buf, dz: Buf, dl: Buf, carry: Buf

    var T = 0
    var ids: [Int] = [], tgt: [Int] = []

    public init(manifest m: Manifest, graphURL: URL, maxT: Int? = nil) throws {
        guard let s = m.slice else { throw FlyError.format("manifest has no slice section") }
        cfg = m.config; info = s
        D = cfg.D; L = cfg.layers; H = s.heads; hd = s.headDim; Dq = s.heads * s.headDim; Hm = s.hidden
        guard hd % 2 == 0, H >= 1, !s.cx.isEmpty, !s.dan.isEmpty else { throw FlyError.format("bad FlyFormer-S sizes") }
        w = PlainWeights(manifest: m); g = PlainWeights(manifest: m)
        let gr = try readFloats(graphURL)
        guard gr.count == 3 * D * D else { throw FlyError.format("graph file: \(gr.count) values, expected \(3 * D * D)") }
        M = Buf(Array(gr[0..<(D * D)])); own = Buf(Array(gr[(D * D)..<(2 * D * D)])); sign = Buf(Array(gr[(2 * D * D)...]))
        let T = maxT ?? cfg.seq
        self.maxT = T
        let half = hd / 2
        freq = (0..<half).map { powf(10000, -Float($0) / Float(half)) }
        var a: [Block] = [], b: [Block] = []
        for l in 0..<L {
            a.append(try Block(w, l, D, Dq, Hm, s.cx.count, s.dan.count, H))
            b.append(try Block(g, l, D, Dq, Hm, s.cx.count, s.dan.count, H))
        }
        wb = a; gb = b
        let V = cfg.vocab
        emb = try w.get("emb.weight", V * D); normW = try w.get("norm.weight", D); normB = try w.get("norm.bias", D)
        outBias = try w.get("out_bias", V); logitScale = try w.get("logit_scale", 1)
        gEmb = try g.get("emb.weight", V * D); gNormW = try g.get("norm.weight", D); gNormB = try g.get("norm.bias", D)
        gOutBias = try g.get("out_bias", V); gLogitScale = try g.get("logit_scale", 1)
        guard w.names.count == 5 + L * Block.tensors else {
            throw FlyError.format("manifest has \(w.names.count) tensors, the model uses \(5 + L * Block.tensors)")
        }
        let nL = m.config.layers, wD = m.config.D
        cache = (0..<nL).map { _ in Cache(T, wD, s.heads * s.headDim, s.hidden, s.heads, s.headDim) }
        x = Buf(T * D); x2 = Buf(T * D); xhat = Buf(T * D); rstd = Buf(T); ln = Buf(T * D); G = Buf(T * V); probs = Buf(T * V)
        dX = Buf(T * D); tmp = Buf(T * D); du = Buf(T * D); act = Buf(T * Hm); dact = Buf(T * Hm); dab = Buf(T * 2 * Hm)
        dyg = Buf(T * Dq); dqkv = Buf(T * 3 * Dq); dQr = Buf(T * Dq); dKr = Buf(T * Dq); dTT = Buf(T * T); dpos = Buf(T)
        dm = Buf(T * H); sDD = Buf(D * D); OW = Buf(D * D); dh = Buf(T * D); dcand = Buf(T * D); dz = Buf(T * D)
        dl = Buf(T * V); carry = Buf(D)
    }

    /// A = M * sign * (0.1 + 4.9 sigmoid(rho)) * Ws, Bm = M * Wa, OW = own * Wo (sg, when given, keeps sigmoid(rho)).
    func masked(_ B: Block, _ A: Buf, _ Bm: Buf, _ OW: Buf, _ sg: Buf?) {
        for i in 0..<(D * D) {
            let s = 1 / (1 + expf(-B.rho[i]))
            sg?[i] = s
            A[i] = M[i] * sign[i] * (0.1 + 4.9 * s) * B.Ws[i]
            Bm[i] = M[i] * B.Wa[i]
            OW[i] = own[i] * B.Wo[i]
        }
    }

    // MARK: - forward

    @discardableResult
    public func forward(_ ids: [Int], _ targets: [Int]) -> Double {
        precondition(ids.count == targets.count && ids.count >= 1 && ids.count <= maxT)
        let T = ids.count, V = cfg.vocab
        self.T = T; self.ids = ids; self.tgt = targets
        for t in 0..<T { (x.p + t * D).update(from: emb.p + ids[t] * D, count: D) }
        for l in 0..<L { blockForward(l) }
        layerNormRows(x.p, T, D, normW.p, normB.p, ln.p, xhat.p, rstd.p)
        gemm(false, true, T, V, D, 1, ln.p, D, emb.p, D, 0, G.p, V)
        let sc = logitScale[0] / Float(D).squareRoot()
        var loss = 0.0
        for t in 0..<T {
            let gbp = G.p + t * V, pb = probs.p + t * V
            var mx = -Float.infinity
            for v in 0..<V { pb[v] = sc * gbp[v] + outBias[v]; mx = max(mx, pb[v]) }
            let target = pb[targets[t]]
            var s: Float = 0
            for v in 0..<V { pb[v] = expf(pb[v] - mx); s += pb[v] }
            let inv = 1 / s
            for v in 0..<V { pb[v] *= inv }
            loss += Double(logf(s) + mx - target)
        }
        return loss / Double(T)
    }

    public func probsRow(_ t: Int) -> UnsafeBufferPointer<Float> {
        UnsafeBufferPointer(start: probs.p + t * cfg.vocab, count: cfg.vocab)
    }

    func blockForward(_ l: Int) {
        let B = wb[l], C = cache[l], T = self.T, half = hd / 2
        // ---- synaptic state
        layerNormRows(x.p, T, D, B.n1W.p, B.n1B.p, C.u1.p, C.u1hat.p, C.u1r.p)
        masked(B, C.A, C.Bm, OW, C.sg)
        gemm(false, true, T, D, D, 1, C.u1.p, D, C.A.p, D, 0, C.cand.p, D)
        gemm(false, true, T, D, D, 1, C.u1.p, D, C.Bm.p, D, 0, C.sz.p, D)
        for t in 0..<T {
            let zb = C.sz.p + t * D, cb = C.cand.p + t * D, hb = C.hs.p + t * D
            for i in 0..<D {
                let s = 1 / (1 + expf(-(zb[i] + B.ba[i])))
                zb[i] = s
                hb[i] = (t > 0 ? s * (hb - D)[i] : 0) + (1 - s) * cb[i]
            }
        }
        gemm(false, true, T, D, D, 1, C.hs.p, D, OW.p, D, 1, x.p, D)
        // ---- attention at central-complex positions, with dopamine head gains
        layerNormRows(x.p, T, D, B.lnW.p, B.lnB.p, C.u2.p, C.u2hat.p, C.u2r.p)
        var p: Float = 0
        for t in 0..<T {
            let ub = C.u2.p + t * D
            var m: Float = 0
            for (j, i) in info.cx.enumerated() { m += ub[i] * B.wc[j] }
            let th = tanhf(m)
            C.th[t] = th
            if t > 0 { p += 1 + 0.5 * th }
            C.pos[t] = p
            for i in 0..<half { let ang = p * freq[i]; C.cs[t * half + i] = cosf(ang); C.sn[t * half + i] = sinf(ang) }
            for h in 0..<H {
                var a: Float = 0
                for (j, i) in info.dan.enumerated() { a += ub[i] * B.Wd[j * H + h] }
                C.tg[t * H + h] = tanhf(a)
            }
        }
        gemm(false, true, T, 3 * Dq, D, 1, C.u2.p, D, B.qkv.p, D, 0, C.qkv.p, 3 * Dq)
        for t in 0..<T {
            let src = C.qkv.p + t * 3 * Dq, qo = C.qr.p + t * Dq, ko = C.kr.p + t * Dq
            let cs = C.cs.p + t * half, sn = C.sn.p + t * half
            for h in 0..<H {
                let o = h * hd
                for i in 0..<half {
                    let a1 = src[o + i], a2 = src[o + half + i]
                    qo[o + i] = a1 * cs[i] - a2 * sn[i]; qo[o + half + i] = a1 * sn[i] + a2 * cs[i]
                    let k1 = src[Dq + o + i], k2 = src[Dq + o + half + i]
                    ko[o + i] = k1 * cs[i] - k2 * sn[i]; ko[o + half + i] = k1 * sn[i] + k2 * cs[i]
                }
            }
        }
        let sc = 1 / Float(hd).squareRoot()
        for h in 0..<H {
            let a = C.att.p + h * T * T, o = h * hd
            gemm(false, true, T, T, hd, sc, C.qr.p + o, Dq, C.kr.p + o, Dq, 0, a, T)
            for i in 0..<T { FlyBrainModel.softmaxRow(a + i * T, T) { $0 <= i } }
            gemm(false, false, T, hd, T, 1, a, T, C.qkv.p + 2 * Dq + o, 3 * Dq, 0, C.y.p + o, Dq)
            for t in 0..<T {
                let gain = 1 + C.tg[t * H + h]
                for i in 0..<hd { C.yg[t * Dq + o + i] = C.y[t * Dq + o + i] * gain }
            }
        }
        gemm(false, true, T, D, Dq, 1, C.yg.p, Dq, B.out.p, Dq, 1, x.p, D)
        // ---- SwiGLU
        layerNormRows(x.p, T, D, B.mnW.p, B.mnB.p, C.n.p, C.u3hat.p, C.u3r.p)
        gemm(false, true, T, 2 * Hm, D, 1, C.n.p, D, B.up.p, D, 0, C.ab.p, 2 * Hm)
        for t in 0..<T {
            let ab = C.ab.p + t * 2 * Hm, ob = act.p + t * Hm
            for i in 0..<Hm { let a = ab[i]; ob[i] = a / (1 + expf(-a)) * ab[Hm + i] }
        }
        gemm(false, true, T, D, Hm, 1, act.p, Hm, B.down.p, Hm, 1, x.p, D)
    }

    // MARK: - backward

    public func backward() {
        let T = self.T, V = cfg.vocab
        g.zero()
        let invT = 1 / Float(T)
        for t in 0..<T {
            let pb = probs.p + t * V, db = dl.p + t * V
            for v in 0..<V { db[v] = pb[v] * invT }
            db[tgt[t]] -= invT
        }
        let rootD = Float(D).squareRoot()
        var dsc: Float = 0
        for t in 0..<T {
            let db = dl.p + t * V, gp = G.p + t * V
            for v in 0..<V { gOutBias[v] += db[v]; dsc += db[v] * gp[v] }
        }
        gLogitScale[0] += dsc / rootD
        let k = logitScale[0] / rootD
        for i in 0..<(T * V) { dl[i] *= k }
        gemm(true, false, V, D, T, 1, dl.p, V, ln.p, D, 1, gEmb.p, D)
        gemm(false, false, T, D, V, 1, dl.p, V, emb.p, D, 0, tmp.p, D)
        layerNormRowsBack(tmp.p, xhat.p, rstd.p, normW.p, T, D, dX.p, gNormW.p, gNormB.p)
        for l in stride(from: L - 1, through: 0, by: -1) { blockBackward(l) }
        for t in 0..<T {
            let gp = gEmb.p + ids[t] * D, db = dX.p + t * D
            for i in 0..<D { gp[i] += db[i] }
        }
    }

    func blockBackward(_ l: Int) {
        let B = wb[l], GB = gb[l], C = cache[l], T = self.T, half = hd / 2, TD = T * D
        // ---- SwiGLU
        for t in 0..<T {
            let ab = C.ab.p + t * 2 * Hm, ob = act.p + t * Hm
            for i in 0..<Hm { let a = ab[i]; ob[i] = a / (1 + expf(-a)) * ab[Hm + i] }
        }
        gemm(true, false, D, Hm, T, 1, dX.p, D, act.p, Hm, 1, GB.down.p, Hm)
        gemm(false, false, T, Hm, D, 1, dX.p, D, B.down.p, Hm, 0, dact.p, Hm)
        for t in 0..<T {
            let ab = C.ab.p + t * 2 * Hm, da = dact.p + t * Hm, o = dab.p + t * 2 * Hm
            for i in 0..<Hm {
                let a = ab[i], b = ab[Hm + i], s = 1 / (1 + expf(-a))
                o[i] = da[i] * b * (s + a * s * (1 - s))
                o[Hm + i] = da[i] * a * s
            }
        }
        gemm(true, false, 2 * Hm, D, T, 1, dab.p, 2 * Hm, C.n.p, D, 1, GB.up.p, D)
        gemm(false, false, T, D, 2 * Hm, 1, dab.p, 2 * Hm, B.up.p, D, 0, du.p, D)
        layerNormRowsBack(du.p, C.u3hat.p, C.u3r.p, B.mnW.p, T, D, tmp.p, GB.mnW.p, GB.mnB.p)
        for i in 0..<TD { dX[i] += tmp[i] }
        // ---- attention
        gemm(true, false, D, Dq, T, 1, dX.p, D, C.yg.p, Dq, 1, GB.out.p, Dq)
        gemm(false, false, T, Dq, D, 1, dX.p, D, B.out.p, Dq, 0, dyg.p, Dq)
        du.zero()
        for t in 0..<T {
            let ub = C.u2.p + t * D, dub = du.p + t * D
            for h in 0..<H {
                let o = t * Dq + h * hd, tg = C.tg[t * H + h]
                var s: Float = 0
                for i in 0..<hd { s += dyg[o + i] * C.y[o + i]; dyg[o + i] *= 1 + tg }      // dyg is now dy
                let d = s * (1 - tg * tg)
                for (j, i) in info.dan.enumerated() { GB.Wd[j * H + h] += ub[i] * d; dub[i] += d * B.Wd[j * H + h] }
            }
        }
        let sc = 1 / Float(hd).squareRoot()
        for h in 0..<H {
            let a = C.att.p + h * T * T, o = h * hd
            gemm(false, true, T, T, hd, 1, dyg.p + o, Dq, C.qkv.p + 2 * Dq + o, 3 * Dq, 0, dTT.p, T)
            gemm(true, false, T, hd, T, 1, a, T, dyg.p + o, Dq, 0, dqkv.p + 2 * Dq + o, 3 * Dq)
            for i in 0..<T {
                let ar = a + i * T, dr = dTT.p + i * T
                var sum: Float = 0
                for j in 0...i { sum += ar[j] * dr[j] }
                for j in 0..<T { dr[j] = j <= i ? ar[j] * (dr[j] - sum) : 0 }
            }
            gemm(false, false, T, hd, T, sc, dTT.p, T, C.kr.p + o, Dq, 0, dQr.p + o, Dq)
            gemm(true, false, T, hd, T, sc, dTT.p, T, C.qr.p + o, Dq, 0, dKr.p + o, Dq)
        }
        for t in 0..<T {                                     // RoPE backward: to q, k and to the position
            let dq = dqkv.p + t * 3 * Dq, a = dQr.p + t * Dq, b = dKr.p + t * Dq
            let qo = C.qr.p + t * Dq, ko = C.kr.p + t * Dq
            let cs = C.cs.p + t * half, sn = C.sn.p + t * half
            var dp: Float = 0
            for h in 0..<H {
                let o = h * hd
                for i in 0..<half {
                    let d1 = a[o + i], d2 = a[o + half + i]
                    dq[o + i] = d1 * cs[i] + d2 * sn[i]; dq[o + half + i] = -d1 * sn[i] + d2 * cs[i]
                    let e1 = b[o + i], e2 = b[o + half + i]
                    dq[Dq + o + i] = e1 * cs[i] + e2 * sn[i]; dq[Dq + o + half + i] = -e1 * sn[i] + e2 * cs[i]
                    dp += freq[i] * (-d1 * qo[o + half + i] + d2 * qo[o + i] - e1 * ko[o + half + i] + e2 * ko[o + i])
                }
            }
            dpos[t] = dp
        }
        gemm(true, false, 3 * Dq, D, T, 1, dqkv.p, 3 * Dq, C.u2.p, D, 1, GB.qkv.p, D)
        gemm(false, false, T, D, 3 * Dq, 1, dqkv.p, 3 * Dq, B.qkv.p, D, 1, du.p, D)
        var run: Float = 0
        for t in stride(from: T - 1, through: 1, by: -1) {    // p_t = sum_{s=1..t} v_s
            run += dpos[t]
            let th = C.th[t], d = run * 0.5 * (1 - th * th)
            let ub = C.u2.p + t * D, dub = du.p + t * D
            for (j, i) in info.cx.enumerated() { GB.wc[j] += ub[i] * d; dub[i] += d * B.wc[j] }
        }
        layerNormRowsBack(du.p, C.u2hat.p, C.u2r.p, B.lnW.p, T, D, tmp.p, GB.lnW.p, GB.lnB.p)
        for i in 0..<TD { dX[i] += tmp[i] }
        // ---- synaptic state
        let DD = D * D
        gemm(true, false, D, D, T, 1, dX.p, D, C.hs.p, D, 0, sDD.p, D)
        for i in 0..<DD { GB.Wo[i] += own[i] * sDD[i]; OW[i] = own[i] * B.Wo[i] }
        gemm(false, false, T, D, D, 1, dX.p, D, OW.p, D, 0, dh.p, D)
        carry.zero()
        for t in stride(from: T - 1, through: 0, by: -1) {
            let hb = dh.p + t * D, zb = C.sz.p + t * D, cb = C.cand.p + t * D
            let dc = dcand.p + t * D, dzb = dz.p + t * D
            for i in 0..<D {
                let gt = hb[i] + carry[i], s = zb[i]
                let da: Float = t > 0 ? gt * C.hs[(t - 1) * D + i] : 0
                dc[i] = gt * (1 - s)
                dzb[i] = (da - gt * cb[i]) * s * (1 - s)
                carry[i] = (t > 0 ? s : 0) * gt
            }
        }
        gemm(true, false, D, D, T, 1, dcand.p, D, C.u1.p, D, 0, sDD.p, D)
        for i in 0..<DD {
            let s = C.sg[i], ms = M[i] * sign[i] * sDD[i]
            GB.Ws[i] += ms * (0.1 + 4.9 * s)
            GB.rho[i] += ms * B.Ws[i] * 4.9 * s * (1 - s)
        }
        gemm(true, false, D, D, T, 1, dz.p, D, C.u1.p, D, 0, sDD.p, D)
        for i in 0..<DD { GB.Wa[i] += M[i] * sDD[i] }
        for t in 0..<T { for i in 0..<D { GB.ba[i] += dz[t * D + i] } }
        gemm(false, false, T, D, D, 1, dcand.p, D, C.A.p, D, 0, du.p, D)
        gemm(false, false, T, D, D, 1, dz.p, D, C.Bm.p, D, 1, du.p, D)
        layerNormRowsBack(du.p, C.u1hat.p, C.u1r.p, B.n1W.p, T, D, tmp.p, GB.n1W.p, GB.n1B.p)
        for i in 0..<TD { dX[i] += tmp[i] }
    }

    public func makeStepper() -> FlyStepper { FlySliceStepper(model: self) }
}

/// Byte-by-byte inference for FlyFormer-S: the recurrent state, the path-integrated position and the keys and values
/// of earlier bytes are kept, so a new byte costs one position. Same numbers as the full forward.
public final class FlySliceStepper: FlyStepper {
    let m: FlySliceModel
    public private(set) var t = 0
    let A: [Buf], Bm: [Buf], OW: [Buf], hPrev: [Buf], krHist: [Buf], vHist: [Buf]
    var pos: [Float]
    let x: Buf, u: Buf, uh: Buf, cand: Buf, z: Buf, qkv: Buf, q: Buf, y: Buf, ab: Buf, act: Buf, probs: Buf, sc: Buf

    public init(model: FlySliceModel) {
        m = model
        let D = m.D, T = m.maxT, Dq = m.Dq
        A = (0..<m.L).map { _ in Buf(D * D) }; Bm = (0..<m.L).map { _ in Buf(D * D) }; OW = (0..<m.L).map { _ in Buf(D * D) }
        hPrev = (0..<m.L).map { _ in Buf(D) }; krHist = (0..<m.L).map { _ in Buf(T * Dq) }; vHist = (0..<m.L).map { _ in Buf(T * Dq) }
        pos = [Float](repeating: 0, count: m.L)
        x = Buf(D); u = Buf(D); uh = Buf(D); cand = Buf(D); z = Buf(D); qkv = Buf(3 * Dq); q = Buf(Dq); y = Buf(Dq)
        ab = Buf(2 * m.Hm); act = Buf(m.Hm); probs = Buf(m.cfg.vocab); sc = Buf(T)
        reset()
    }

    /// Forget every byte fed so far (and pick up the model's current weights).
    public func reset() {
        t = 0
        for l in 0..<m.L { m.masked(m.wb[l], A[l], Bm[l], OW[l], nil) }
    }

    public var probabilities: UnsafeBufferPointer<Float> { UnsafeBufferPointer(start: probs.p, count: m.cfg.vocab) }

    @discardableResult
    public func prime(_ ids: [Int]) -> UnsafeBufferPointer<Float> {
        reset()
        for b in ids.suffix(m.maxT) { step(b) }
        return probabilities
    }

    @discardableResult
    public func feed(_ id: Int, history: [Int]?) -> UnsafeBufferPointer<Float> {
        if t >= m.maxT {
            guard let hist = history else { preconditionFailure("window full: pass the history or reset") }
            reset()
            for b in hist.suffix(m.maxT / 2) { step(b) }
            return probabilities
        }
        step(id)
        return probabilities
    }

    func step(_ id: Int) {
        let D = m.D, Dq = m.Dq, H = m.H, hd = m.hd, half = hd / 2, Hm = m.Hm, V = m.cfg.vocab
        x.p.update(from: m.emb.p + id * D, count: D)
        var r: Float = 0
        for l in 0..<m.L {
            let B = m.wb[l]
            layerNormRows(x.p, 1, D, B.n1W.p, B.n1B.p, u.p, uh.p, &r)
            gemm(false, true, 1, D, D, 1, u.p, D, A[l].p, D, 0, cand.p, D)
            gemm(false, true, 1, D, D, 1, u.p, D, Bm[l].p, D, 0, z.p, D)
            let hp = hPrev[l]
            for i in 0..<D {
                let s = 1 / (1 + expf(-(z[i] + B.ba[i])))
                hp[i] = (t > 0 ? s * hp[i] : 0) + (1 - s) * cand[i]
            }
            gemm(false, true, 1, D, D, 1, hp.p, D, OW[l].p, D, 1, x.p, D)
            layerNormRows(x.p, 1, D, B.lnW.p, B.lnB.p, u.p, uh.p, &r)
            var mm: Float = 0
            for (j, i) in m.info.cx.enumerated() { mm += u[i] * B.wc[j] }
            if t == 0 { pos[l] = 0 } else { pos[l] += 1 + 0.5 * tanhf(mm) }
            gemm(false, true, 1, 3 * Dq, D, 1, u.p, D, B.qkv.p, D, 0, qkv.p, 3 * Dq)
            let ko = krHist[l].p + t * Dq
            for h in 0..<H {
                let o = h * hd
                for i in 0..<half {
                    let ang = pos[l] * m.freq[i], cs = cosf(ang), sn = sinf(ang)
                    let a1 = qkv[o + i], a2 = qkv[o + half + i]
                    q[o + i] = a1 * cs - a2 * sn; q[o + half + i] = a1 * sn + a2 * cs
                    let k1 = qkv[Dq + o + i], k2 = qkv[Dq + o + half + i]
                    ko[o + i] = k1 * cs - k2 * sn; ko[o + half + i] = k1 * sn + k2 * cs
                }
            }
            (vHist[l].p + t * Dq).update(from: qkv.p + 2 * Dq, count: Dq)
            let scale = 1 / Float(hd).squareRoot()
            for h in 0..<H {
                let o = h * hd
                var mx = -Float.infinity
                for s in 0...t {
                    let kb = krHist[l].p + s * Dq + o
                    var dot: Float = 0
                    for i in 0..<hd { dot += q[o + i] * kb[i] }
                    sc[s] = dot * scale; mx = max(mx, sc[s])
                }
                var sum: Float = 0
                for s in 0...t { sc[s] = expf(sc[s] - mx); sum += sc[s] }
                var a: Float = 0
                for (j, i) in m.info.dan.enumerated() { a += u[i] * B.Wd[j * H + h] }
                let gain = (1 + tanhf(a)) / sum
                for i in 0..<hd { y[o + i] = 0 }
                for s in 0...t {
                    let vb = vHist[l].p + s * Dq + o, wgt = sc[s] * gain
                    for i in 0..<hd { y[o + i] += wgt * vb[i] }
                }
            }
            gemm(false, true, 1, D, Dq, 1, y.p, Dq, B.out.p, Dq, 1, x.p, D)
            layerNormRows(x.p, 1, D, B.mnW.p, B.mnB.p, u.p, uh.p, &r)
            gemm(false, true, 1, 2 * Hm, D, 1, u.p, D, B.up.p, D, 0, ab.p, 2 * Hm)
            for i in 0..<Hm { let a = ab[i]; act[i] = a / (1 + expf(-a)) * ab[Hm + i] }
            gemm(false, true, 1, D, Hm, 1, act.p, Hm, B.down.p, Hm, 1, x.p, D)
        }
        layerNormRows(x.p, 1, D, m.normW.p, m.normB.p, u.p, uh.p, &r)
        gemm(false, true, 1, V, D, m.logitScale[0] / Float(D).squareRoot(), u.p, D, m.emb.p, D, 0, probs.p, V)
        for v in 0..<V { probs[v] += m.outBias[v] }
        FlyBrainModel.softmaxRow(probs.p, V) { _ in true }
        t += 1
    }
}

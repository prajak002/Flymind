import Foundation

// The parts that make the device brain "FlyBrain-M" (docs/MULTI_SPEC.md), on top of FlyBrainModel's blocks:
//   * CXMixer   central complex: one full-width causal attention over the bytes, read from and written back to
//               the central-complex populations only (src/flymind.py CXMixer, cx_write = cx, no MLP)
//   * MBMemory  mushroom body: sparse Kenyon-cell keys, dopamine-gated writes, decayed Hebbian recall into the
//               MBON populations (src/flymind.py MBMemory)
// Both run after a FlyBlock, in place on the state [P][T][d]. Forward and backward follow apple/tools/reference.py
// (cx_forward / cx_backward / mb_forward / mb_backward), which is checked against PyTorch autograd.

/// `cx` in the manifest.
public struct CXInfo: Codable {
    public let at: [Int]       // hops after which the central complex runs
    public let idx: [Int]      // central-complex populations
    public let dim: Int        // attention width
    public let heads: Int
}

/// `mb` in the manifest.
public struct MBInfo: Codable {
    public let at: [Int]       // hops after which the mushroom body runs
    public let kc: [Int]       // Kenyon-cell populations (keys)
    public let mbon: [Int]     // MBON populations (read the memory)
    public let dan: [Int]      // dopamine populations (write strength)
    public let heads: Int
    public let keys: Int       // Kenyon-cell units per head
    public let keep: Int       // units left active per head (APL inhibition)
    public let vdim: Int       // value size per head
}

// MARK: - shared helpers

/// z[t][j * d ..< (j + 1) * d] = x[idx[j]][t]   (state [P][T][d] -> rows [T][n * d])
@inline(__always)
func gatherPops(_ x: UnsafePointer<Float>, _ idx: [Int], _ T: Int, _ d: Int, _ z: UnsafeMutablePointer<Float>) {
    let nd = idx.count * d
    for (j, p) in idx.enumerated() {
        for t in 0..<T { (z + t * nd + j * d).update(from: x + (p * T + t) * d, count: d) }
    }
}

/// x[idx[j]][t] += z[t][j * d ..< (j + 1) * d]
@inline(__always)
func scatterAddPops(_ z: UnsafePointer<Float>, _ idx: [Int], _ T: Int, _ d: Int, _ x: UnsafeMutablePointer<Float>) {
    let nd = idx.count * d
    for (j, p) in idx.enumerated() {
        for t in 0..<T {
            let xb = x + (p * T + t) * d, zb = z + t * nd + j * d
            for k in 0..<d { xb[k] += zb[k] }
        }
    }
}

/// nn.LayerNorm over rows of length n (eps 1e-5): out = xhat * w + b; keeps xhat and 1 / std per row.
@inline(__always)
func layerNormRows(_ z: UnsafePointer<Float>, _ rows: Int, _ n: Int, _ w: UnsafePointer<Float>, _ b: UnsafePointer<Float>,
                   _ out: UnsafeMutablePointer<Float>, _ xhat: UnsafeMutablePointer<Float>, _ rstd: UnsafeMutablePointer<Float>) {
    for r in 0..<rows {
        let zb = z + r * n, xh = xhat + r * n, ob = out + r * n
        var mu: Float = 0
        for k in 0..<n { mu += zb[k] }
        mu /= Float(n)
        var v: Float = 0
        for k in 0..<n { let q = zb[k] - mu; v += q * q }
        let rs = 1 / (v / Float(n) + 1e-5).squareRoot()
        rstd[r] = rs
        for k in 0..<n { xh[k] = (zb[k] - mu) * rs; ob[k] = xh[k] * w[k] + b[k] }
    }
}

/// Backward of layerNormRows: dz is overwritten, gw and gb are accumulated.
@inline(__always)
func layerNormRowsBack(_ dout: UnsafePointer<Float>, _ xhat: UnsafePointer<Float>, _ rstd: UnsafePointer<Float>,
                       _ w: UnsafePointer<Float>, _ rows: Int, _ n: Int, _ dz: UnsafeMutablePointer<Float>,
                       _ gw: UnsafeMutablePointer<Float>, _ gb: UnsafeMutablePointer<Float>) {
    for r in 0..<rows {
        let db = dout + r * n, xh = xhat + r * n, ob = dz + r * n
        var m1: Float = 0, m2: Float = 0
        for k in 0..<n {
            gw[k] += db[k] * xh[k]; gb[k] += db[k]
            let dxh = db[k] * w[k]
            m1 += dxh; m2 += dxh * xh[k]
        }
        m1 /= Float(n); m2 /= Float(n)
        let rs = rstd[r]
        for k in 0..<n { ob[k] = rs * (db[k] * w[k] - m1 - xh[k] * m2) }
    }
}

// MARK: - central complex

final class CXMixer {
    let idx: [Int]
    let d: Int, nd: Int, Dc: Int, H: Int, dh: Int, maxT: Int
    // parameters and their gradients (PyTorch nn.Linear weights are [out, in])
    let normW: Buf, normB: Buf, up: Buf, qkvW: Buf, o: Buf, down: Buf
    let gNormW: Buf, gNormB: Buf, gUp: Buf, gQkv: Buf, gO: Buf, gDown: Buf
    // activations kept for backward
    let zn: Buf, zhat: Buf, zr: Buf, h: Buf, qkv: Buf, qr: Buf, kr: Buf, att: Buf, y: Buf, h2: Buf
    // scratch
    let tmp: Buf, dh2: Buf, dy: Buf, dqkv: Buf, dQr: Buf, dKr: Buf, dTT: Buf, dzn: Buf
    let cosT: Buf, sinT: Buf

    static let tensorsPerMixer = 6

    init(layer l: Int, info: CXInfo, d: Int, maxT T: Int, w: Weights, g: Weights) throws {
        idx = info.idx
        self.d = d; nd = info.idx.count * d; Dc = info.dim; H = info.heads; dh = info.dim / info.heads; maxT = T
        guard Dc % H == 0, dh % 2 == 0, !idx.isEmpty else { throw FlyError.format("bad central-complex sizes") }
        let p = "cx.\(l)."
        normW = try w.get(p + "norm.weight", nd); normB = try w.get(p + "norm.bias", nd)
        up = try w.get(p + "up.weight", Dc * nd); qkvW = try w.get(p + "qkv.weight", 3 * Dc * Dc)
        o = try w.get(p + "o.weight", Dc * Dc); down = try w.get(p + "down.weight", nd * Dc)
        gNormW = try g.get(p + "norm.weight", nd); gNormB = try g.get(p + "norm.bias", nd)
        gUp = try g.get(p + "up.weight", Dc * nd); gQkv = try g.get(p + "qkv.weight", 3 * Dc * Dc)
        gO = try g.get(p + "o.weight", Dc * Dc); gDown = try g.get(p + "down.weight", nd * Dc)
        zn = Buf(T * nd); zhat = Buf(T * nd); zr = Buf(T); h = Buf(T * Dc); qkv = Buf(T * 3 * Dc)
        qr = Buf(T * Dc); kr = Buf(T * Dc); att = Buf(H * T * T); y = Buf(T * Dc); h2 = Buf(T * Dc)
        tmp = Buf(T * nd); dh2 = Buf(T * Dc); dy = Buf(T * Dc); dqkv = Buf(T * 3 * Dc); dQr = Buf(T * Dc)
        dKr = Buf(T * Dc); dTT = Buf(T * T); dzn = Buf(T * nd)
        let half = dh / 2
        cosT = Buf(T * half); sinT = Buf(T * half)
        for t in 0..<T {
            for i in 0..<half {
                let ang = Float(t) * powf(10000, -Float(i) / Float(half))
                cosT[t * half + i] = cosf(ang); sinT[t * half + i] = sinf(ang)
            }
        }
    }

    /// x [P][T][d], changed in place: the central-complex populations get the attention's output added.
    func forward(_ x: UnsafeMutablePointer<Float>, _ T: Int) {
        let half = dh / 2
        gatherPops(x, idx, T, d, tmp.p)
        layerNormRows(tmp.p, T, nd, normW.p, normB.p, zn.p, zhat.p, zr.p)
        gemm(false, true, T, Dc, nd, 1, zn.p, nd, up.p, nd, 0, h.p, Dc)
        gemm(false, true, T, 3 * Dc, Dc, 1, h.p, Dc, qkvW.p, Dc, 0, qkv.p, 3 * Dc)
        for t in 0..<T {                                                    // RoPE on q and k, per head
            let src = qkv.p + t * 3 * Dc, qo = qr.p + t * Dc, ko = kr.p + t * Dc
            let cs = cosT.p + t * half, sn = sinT.p + t * half
            for hh in 0..<H {
                let b = hh * dh
                for i in 0..<half {
                    let a1 = src[b + i], a2 = src[b + half + i]
                    qo[b + i] = a1 * cs[i] - a2 * sn[i]; qo[b + half + i] = a1 * sn[i] + a2 * cs[i]
                    let k1 = src[Dc + b + i], k2 = src[Dc + b + half + i]
                    ko[b + i] = k1 * cs[i] - k2 * sn[i]; ko[b + half + i] = k1 * sn[i] + k2 * cs[i]
                }
            }
        }
        let sc = 1 / Float(dh).squareRoot()
        for hh in 0..<H {
            let a = att.p + hh * T * T
            gemm(false, true, T, T, dh, sc, qr.p + hh * dh, Dc, kr.p + hh * dh, Dc, 0, a, T)
            for i in 0..<T { FlyBrainModel.softmaxRow(a + i * T, T) { $0 <= i } }
            gemm(false, false, T, dh, T, 1, a, T, qkv.p + 2 * Dc + hh * dh, 3 * Dc, 0, y.p + hh * dh, Dc)
        }
        h2.p.update(from: h.p, count: T * Dc)
        gemm(false, true, T, Dc, Dc, 1, y.p, Dc, o.p, Dc, 1, h2.p, Dc)
        gemm(false, true, T, nd, Dc, 1, h2.p, Dc, down.p, Dc, 0, tmp.p, nd)
        scatterAddPops(tmp.p, idx, T, d, x)
    }

    /// dX [P][T][d]: gradient of the state after the mixer; on return, of the state before it.
    func backward(_ dX: UnsafeMutablePointer<Float>, _ T: Int) {
        let half = dh / 2
        gatherPops(dX, idx, T, d, tmp.p)                                     // gradient of the mixer's output
        gemm(true, false, nd, Dc, T, 1, tmp.p, nd, h2.p, Dc, 1, gDown.p, Dc)
        gemm(false, false, T, Dc, nd, 1, tmp.p, nd, down.p, Dc, 0, dh2.p, Dc)
        gemm(true, false, Dc, Dc, T, 1, dh2.p, Dc, y.p, Dc, 1, gO.p, Dc)
        gemm(false, false, T, Dc, Dc, 1, dh2.p, Dc, o.p, Dc, 0, dy.p, Dc)
        let sc = 1 / Float(dh).squareRoot()
        for hh in 0..<H {
            let a = att.p + hh * T * T
            gemm(false, true, T, T, dh, 1, dy.p + hh * dh, Dc, qkv.p + 2 * Dc + hh * dh, 3 * Dc, 0, dTT.p, T)   // dP
            gemm(true, false, T, dh, T, 1, a, T, dy.p + hh * dh, Dc, 0, dqkv.p + 2 * Dc + hh * dh, 3 * Dc)      // dv
            for i in 0..<T {
                let ar = a + i * T, dr = dTT.p + i * T
                var sum: Float = 0
                for j in 0...i { sum += ar[j] * dr[j] }
                for j in 0..<T { dr[j] = j <= i ? ar[j] * (dr[j] - sum) : 0 }
            }
            gemm(false, false, T, dh, T, sc, dTT.p, T, kr.p + hh * dh, Dc, 0, dQr.p + hh * dh, Dc)
            gemm(true, false, T, dh, T, sc, dTT.p, T, qr.p + hh * dh, Dc, 0, dKr.p + hh * dh, Dc)
        }
        for t in 0..<T {                                                    // RoPE backward into dq, dk
            let dq = dqkv.p + t * 3 * Dc, a = dQr.p + t * Dc, b = dKr.p + t * Dc
            let cs = cosT.p + t * half, sn = sinT.p + t * half
            for hh in 0..<H {
                let o = hh * dh
                for i in 0..<half {
                    let d1 = a[o + i], d2 = a[o + half + i]
                    dq[o + i] = d1 * cs[i] + d2 * sn[i]; dq[o + half + i] = -d1 * sn[i] + d2 * cs[i]
                    let e1 = b[o + i], e2 = b[o + half + i]
                    dq[Dc + o + i] = e1 * cs[i] + e2 * sn[i]; dq[Dc + o + half + i] = -e1 * sn[i] + e2 * cs[i]
                }
            }
        }
        gemm(true, false, 3 * Dc, Dc, T, 1, dqkv.p, 3 * Dc, h.p, Dc, 1, gQkv.p, Dc)
        gemm(false, false, T, Dc, 3 * Dc, 1, dqkv.p, 3 * Dc, qkvW.p, Dc, 1, dh2.p, Dc)        // dh2 is now dh
        gemm(true, false, Dc, nd, T, 1, dh2.p, Dc, zn.p, nd, 1, gUp.p, nd)
        gemm(false, false, T, nd, Dc, 1, dh2.p, Dc, up.p, nd, 0, dzn.p, nd)
        layerNormRowsBack(dzn.p, zhat.p, zr.p, normW.p, T, nd, tmp.p, gNormW.p, gNormB.p)
        scatterAddPops(tmp.p, idx, T, d, dX)
    }
}

// MARK: - mushroom body

final class MBMemory {
    let kc: [Int], mbon: [Int], dan: [Int], zIdx: [Int]
    let d: Int, H: Int, Kh: Int, keep: Int, vd: Int, nkd: Int, nmd: Int, ndd: Int, nz: Int
    let decay: Buf, normW: Buf, normB: Buf, key: Buf, val: Buf, betaW: Buf, betaB: Buf, out: Buf
    let gDecay: Buf, gNormW: Buf, gNormB: Buf, gKey: Buf, gVal: Buf, gBetaW: Buf, gBetaB: Buf, gOut: Buf
    // activations kept for backward
    let gd: Buf, zn: Buf, zhat: Buf, zr: Buf, sel: Buf, nrm: Buf, kn: Buf, v: Buf, beta: Buf, S: Buf, G: Buf, Wm: Buf, y: Buf
    // scratch
    let tmpZ: Buf, tmpM: Buf, tmpD: Buf, dy: Buf, dv: Buf, dkn: Buf, dbeta: Buf, dTT: Buf, sym: Buf, dzn: Buf
    var sortBuf: [Float]

    static let tensorsPerMemory = 8

    init(layer l: Int, info: MBInfo, d: Int, maxT T: Int, w: Weights, g: Weights) throws {
        kc = info.kc; mbon = info.mbon; dan = info.dan; zIdx = info.kc + info.mbon
        self.d = d; H = info.heads; Kh = info.keys; keep = info.keep; vd = info.vdim
        nkd = kc.count * d; nmd = mbon.count * d; ndd = dan.count * d; nz = nkd + nmd
        guard keep >= 1, keep <= Kh, !kc.isEmpty, !mbon.isEmpty, !dan.isEmpty else { throw FlyError.format("bad mushroom-body sizes") }
        let p = "mb.\(l)."
        decay = try w.get(p + "decay", H); normW = try w.get(p + "norm.weight", nz); normB = try w.get(p + "norm.bias", nz)
        key = try w.get(p + "key.weight", H * Kh * nkd); val = try w.get(p + "val.weight", H * vd * nz)
        betaW = try w.get(p + "beta.weight", H * ndd); betaB = try w.get(p + "beta.bias", H)
        out = try w.get(p + "out.weight", nmd * H * vd)
        gDecay = try g.get(p + "decay", H); gNormW = try g.get(p + "norm.weight", nz); gNormB = try g.get(p + "norm.bias", nz)
        gKey = try g.get(p + "key.weight", H * Kh * nkd); gVal = try g.get(p + "val.weight", H * vd * nz)
        gBetaW = try g.get(p + "beta.weight", H * ndd); gBetaB = try g.get(p + "beta.bias", H)
        gOut = try g.get(p + "out.weight", nmd * H * vd)
        gd = Buf(T * ndd); zn = Buf(T * nz); zhat = Buf(T * nz); zr = Buf(T); sel = Buf(T * H * Kh); nrm = Buf(T * H)
        kn = Buf(T * H * Kh); v = Buf(T * H * vd); beta = Buf(T * H); S = Buf(H * T * T); G = Buf(H * T * T)
        Wm = Buf(H * T * T); y = Buf(T * H * vd)
        tmpZ = Buf(T * nz); tmpM = Buf(T * nmd); tmpD = Buf(T * ndd); dy = Buf(T * H * vd); dv = Buf(T * H * vd)
        dkn = Buf(T * H * Kh); dbeta = Buf(T * H); dTT = Buf(T * T); sym = Buf(T * T); dzn = Buf(T * nz)
        sortBuf = [Float](repeating: 0, count: Kh)
    }

    /// x [P][T][d], changed in place: the MBON populations get the recalled values added.
    func forward(_ x: UnsafeMutablePointer<Float>, _ T: Int) {
        let HK = H * Kh, Hv = H * vd
        gatherPops(x, zIdx, T, d, tmpZ.p)                                    // Kenyon cells, then MBONs
        gatherPops(x, dan, T, d, gd.p)
        layerNormRows(tmpZ.p, T, nz, normW.p, normB.p, zn.p, zhat.p, zr.p)
        // sparse keys: relu, keep the `keep` largest units per head, unit length
        gemm(false, true, T, HK, nkd, 1, zn.p, nz, key.p, nkd, 0, kn.p, HK)
        for t in 0..<T {
            for hh in 0..<H {
                let kb = kn.p + t * HK + hh * Kh, sb = sel.p + t * HK + hh * Kh
                for i in 0..<Kh { let r = max(kb[i], 0); kb[i] = r; sortBuf[i] = r }
                sortBuf.sort(by: >)
                let thr = sortBuf[keep - 1]
                var s: Float = 0
                for i in 0..<Kh {
                    let on = kb[i] >= thr && kb[i] > 0
                    sb[i] = on ? 1 : 0
                    if !on { kb[i] = 0 }
                    s += kb[i] * kb[i]
                }
                let nr = s.squareRoot()
                nrm[t * H + hh] = nr
                let inv = 1 / (nr + 1e-6)
                for i in 0..<Kh { kb[i] *= inv }
            }
        }
        gemm(false, true, T, Hv, nz, 1, zn.p, nz, val.p, nz, 0, v.p, Hv)
        gemm(false, true, T, H, ndd, 1, gd.p, ndd, betaW.p, ndd, 0, beta.p, H)
        for t in 0..<T { for hh in 0..<H { beta[t * H + hh] = 1 / (1 + expf(-(beta[t * H + hh] + betaB[hh]))) } }
        for hh in 0..<H {
            let Sh = S.p + hh * T * T, Gh = G.p + hh * T * T, Wh = Wm.p + hh * T * T
            gemm(false, true, T, T, Kh, 1, kn.p + hh * Kh, HK, kn.p + hh * Kh, HK, 0, Sh, T)
            let ls = -log1pf(expf(-decay[hh]))                               // log of the per-byte decay
            for t in 0..<T {
                for s in 0..<T {
                    let gg: Float = s < t ? expf(ls * Float(t - s)) : 0
                    Gh[t * T + s] = gg
                    Wh[t * T + s] = gg * Sh[t * T + s] * beta[s * H + hh]
                }
            }
            gemm(false, false, T, vd, T, 1, Wh, T, v.p + hh * vd, Hv, 0, y.p + hh * vd, Hv)
        }
        gemm(false, true, T, nmd, Hv, 1, y.p, Hv, out.p, Hv, 0, tmpM.p, nmd)
        scatterAddPops(tmpM.p, mbon, T, d, x)
    }

    /// dX [P][T][d]: gradient of the state after the memory; on return, of the state before it.
    func backward(_ dX: UnsafeMutablePointer<Float>, _ T: Int) {
        let HK = H * Kh, Hv = H * vd
        gatherPops(dX, mbon, T, d, tmpM.p)                                   // gradient of the memory's output
        gemm(true, false, nmd, Hv, T, 1, tmpM.p, nmd, y.p, Hv, 1, gOut.p, Hv)
        gemm(false, false, T, Hv, nmd, 1, tmpM.p, nmd, out.p, Hv, 0, dy.p, Hv)
        dbeta.zero()
        for hh in 0..<H {
            let Sh = S.p + hh * T * T, Gh = G.p + hh * T * T, Wh = Wm.p + hh * T * T
            gemm(false, true, T, T, vd, 1, dy.p + hh * vd, Hv, v.p + hh * vd, Hv, 0, dTT.p, T)        // dWm
            gemm(true, false, T, vd, T, 1, Wh, T, dy.p + hh * vd, Hv, 0, dv.p + hh * vd, Hv)
            var gdec: Float = 0
            sym.zero()
            for t in 0..<T {
                for s in 0..<t {
                    let dw = dTT[t * T + s], gg = Gh[t * T + s]
                    gdec += dw * Wh[t * T + s] * Float(t - s)
                    dbeta[s * H + hh] += dw * gg * Sh[t * T + s]
                    let ds = dw * gg * beta[s * H + hh]                      // dS[t][s]; S = k k^T is symmetric in k
                    sym[t * T + s] += ds; sym[s * T + t] += ds
                }
            }
            gDecay[hh] += gdec / (1 + expf(decay[hh]))                       // d logsigmoid(x) = sigmoid(-x)
            gemm(false, false, T, Kh, T, 1, sym.p, T, kn.p + hh * Kh, HK, 0, dkn.p + hh * Kh, HK)
        }
        for t in 0..<T {                                                    // through k / (|k| + eps), top-k and relu
            for hh in 0..<H {
                let kb = kn.p + t * HK + hh * Kh, db = dkn.p + t * HK + hh * Kh, sb = sel.p + t * HK + hh * Kh
                var dot: Float = 0
                for i in 0..<Kh { dot += db[i] * kb[i] }
                let inv = 1 / (nrm[t * H + hh] + 1e-6)
                for i in 0..<Kh { db[i] = sb[i] > 0 ? (db[i] - kb[i] * dot) * inv : 0 }
            }
        }
        gemm(true, false, HK, nkd, T, 1, dkn.p, HK, zn.p, nz, 1, gKey.p, nkd)
        gemm(true, false, Hv, nz, T, 1, dv.p, Hv, zn.p, nz, 1, gVal.p, nz)
        gemm(false, false, T, nz, Hv, 1, dv.p, Hv, val.p, nz, 0, dzn.p, nz)
        gemm(false, false, T, nkd, HK, 1, dkn.p, HK, key.p, nkd, 1, dzn.p, nz)
        for t in 0..<T {
            for hh in 0..<H {
                let b = beta[t * H + hh]
                let dp = dbeta[t * H + hh] * b * (1 - b)
                dbeta[t * H + hh] = dp
                gBetaB[hh] += dp
            }
        }
        gemm(true, false, H, ndd, T, 1, dbeta.p, H, gd.p, ndd, 1, gBetaW.p, ndd)
        gemm(false, false, T, ndd, H, 1, dbeta.p, H, betaW.p, ndd, 0, tmpD.p, ndd)
        scatterAddPops(tmpD.p, dan, T, d, dX)
        layerNormRowsBack(dzn.p, zhat.p, zr.p, normW.p, T, nz, tmpZ.p, gNormW.p, gNormB.p)
        scatterAddPops(tmpZ.p, zIdx, T, d, dX)
    }
}

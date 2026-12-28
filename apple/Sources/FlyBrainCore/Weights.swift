import Foundation

/// One FlyBlock's tensors (PyTorch names blocks.<l>.<name>).
public struct BlockTensors {
    public let membrane: Buf   // [membrane, P, 1, 1, d]
    public let n1: Buf, n2: Buf, n3: Buf   // PopNorm weights [P, 1, 1, d]
    public let Wqkv: Buf       // [P, d, 3d]  temporal q, k, v per population
    public let WoT: Buf        // [P, d, d]
    public let WqkvS: Buf      // [P, d, 3d]  synaptic q, k, v
    public let WoS: Buf        // [P, d, d]
    public let W1: Buf         // [P, d, f]
    public let W2: Buf         // [P, f, d]
    public let edgeBias: Buf   // [sh, P, P]
    public let priorGain: Buf  // [sh]
    public let rho: Buf        // [P, P]
    public let modGain: Buf?   // [d, sh], only when the graph has modulatory populations
}

/// All parameters of the model (or their gradients), by PyTorch name, in the manifest's order.
public final class Weights: TensorSet {
    public let names: [String]
    public let tensors: [Buf]
    public let byName: [String: Buf]
    public let emb: Buf, normW: Buf, normB: Buf, outBias: Buf, logitScale: Buf
    public let inject: Buf, rest: Buf, nOutW: Buf, readout: Buf
    public let router: Buf?    // [K, D], only with several brains
    public let blocks: [BlockTensors]

    public init(manifest m: Manifest) throws {
        let c = m.config
        var names: [String] = [], tensors: [Buf] = [], byName: [String: Buf] = [:]
        for e in m.params {
            let b = Buf(e.count)
            names.append(e.name); tensors.append(b); byName[e.name] = b
        }
        self.names = names; self.tensors = tensors; self.byName = byName
        func get(_ name: String, _ count: Int) throws -> Buf {
            guard let b = byName[name] else { throw FlyError.format("manifest has no parameter \(name)") }
            guard b.n == count else { throw FlyError.format("\(name): \(b.n) values, expected \(count)") }
            return b
        }
        let P = c.P, d = c.d, D = c.D, V = c.vocab
        emb = try get("emb.weight", V * D)
        normW = try get("norm.weight", D)
        normB = try get("norm.bias", D)
        outBias = try get("out_bias", V)
        logitScale = try get("logit_scale", 1)
        inject = try get("inject", D * c.nIn * d)                      // [K, D, n_in per brain * d]
        router = c.brains > 1 ? try get("router.weight", c.brains * D) : nil
        rest = try get("rest", P * d)
        nOutW = try get("n_out.w", c.nOut * d)
        readout = try get("readout.weight", D * c.nOut * d)
        if c.membrane == 0 { throw FlyError.format("membrane 0 is not supported") }
        var bl: [BlockTensors] = []
        for l in 0..<c.layers {
            let p = "blocks.\(l)."
            var modGain: Buf? = nil
            if !m.mod.isEmpty { modGain = try get(p + "mod_gain", d * c.sh) }
            let membrane = try get(p + "membrane", c.membrane * P * d)
            let n1 = try get(p + "n1.w", P * d), n2 = try get(p + "n2.w", P * d), n3 = try get(p + "n3.w", P * d)
            let Wqkv = try get(p + "Wqkv", P * d * 3 * d), WoT = try get(p + "Wo_t", P * d * d)
            let WqkvS = try get(p + "Wqkv_s", P * d * 3 * d), WoS = try get(p + "Wo_s", P * d * d)
            let W1 = try get(p + "W1", P * d * c.f), W2 = try get(p + "W2", P * c.f * d)
            let edge = try get(p + "edge_bias", c.sh * P * P), pg = try get(p + "prior_gain", c.sh)
            let rho = try get(p + "rho", P * P)
            bl.append(BlockTensors(membrane: membrane, n1: n1, n2: n2, n3: n3, Wqkv: Wqkv, WoT: WoT, WqkvS: WqkvS,
                                   WoS: WoS, W1: W1, W2: W2, edgeBias: edge, priorGain: pg, rho: rho, modGain: modGain))
        }
        blocks = bl
        let used = 9 + (c.brains > 1 ? 1 : 0) + c.layers * (13 + (m.mod.isEmpty ? 0 : 1))
            + (m.cx?.at.count ?? 0) * CXMixer.tensorsPerMixer + (m.mb?.at.count ?? 0) * MBMemory.tensorsPerMemory
        guard used == names.count else { throw FlyError.format("manifest has \(names.count) tensors, the model uses \(used)") }
    }

    /// The tensor called `name`, checked to hold `count` values.
    func get(_ name: String, _ count: Int) throws -> Buf {
        guard let b = byName[name] else { throw FlyError.format("manifest has no parameter \(name)") }
        guard b.n == count else { throw FlyError.format("\(name): \(b.n) values, expected \(count)") }
        return b
    }
}

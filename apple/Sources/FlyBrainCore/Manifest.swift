import Foundation

/// Model sizes as scripts/apple_export.py writes them (`config` in the manifest).
public struct FlyConfig: Codable, Equatable {
    public var K: Int?         // brains (absent in format 1 manifests: 1)
    public var P: Int          // populations of all brains together (64 per brain)
    public var d: Int          // state per population
    public var D: Int          // embedding / stream width
    public var layers: Int     // synaptic hops (FlyBlocks)
    public var seq: Int        // training window in bytes
    public var vocab: Int      // 256 raw bytes
    public var th: Int         // temporal attention heads per population
    public var sh: Int         // synaptic attention heads
    public var f: Int          // population MLP width
    public var membrane: Int   // membrane kernel length over past tokens
    public var nIn: Int        // sensory populations (all brains)
    public var brains: Int { K ?? 1 }
    public var nOut: Int       // descending populations
}

public struct ParamEntry: Codable {
    public let name: String
    public let shape: [Int]
    public let count: Int
}

public struct AdamWSettings: Codable {
    public var lr: Double
    public var clip: Double
    public var wd: Double
    public var b1: Double
    public var b2: Double
    public var eps: Double
}

public struct SelfTestInfo: Codable {
    public let weights: String
    public let grads: String
    public let ids: [Int]
    public let targets: [Int]
    public let loss: Double
    public let lossesAfterSteps: [Double]
    public let adamw: AdamWSettings
}

/// `<name>.json` from scripts/apple_export.py. Binary files are named relative to the manifest's folder.
public struct Manifest: Codable {
    public let format: String
    public let arch: String?   // "flyslice" for FlyFormer-S; absent for the population model
    public let slice: SliceInfo?
    public let size: String
    public let paramsTotal: Int
    public let config: FlyConfig
    public let inp: [Int]
    public let outp: [Int]
    public let mod: [Int]
    public let params: [ParamEntry]
    public let initWeights: String
    public let graph: String
    public let selftest: SelfTestInfo?
    public let cx: CXInfo?     // central-complex attention, when the brain has it
    public let mb: MBInfo?     // mushroom-body memory, when the brain has it
    public let lb: Double?     // constant load-balance term PyTorch adds to the loss when there are several brains

    public static func load(_ url: URL) throws -> Manifest {
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        let m = try dec.decode(Manifest.self, from: Data(contentsOf: url))
        guard m.format == "flybrain-apple-1" || m.format == "flybrain-apple-2" else { throw FlyError.format("unknown manifest format \(m.format)") }
        return m
    }
}

public enum FlyError: Error, CustomStringConvertible {
    case format(String)
    public var description: String {
        switch self { case .format(let s): return s }
    }
}

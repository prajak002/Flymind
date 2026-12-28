import Foundation

/// A named list of float32 tensors in the manifest's order: a model's parameters, or their gradients.
public protocol TensorSet: AnyObject {
    var names: [String] { get }
    var tensors: [Buf] { get }
}

extension TensorSet {
    public var count: Int { tensors.reduce(0) { $0 + $1.n } }

    public func zero() { for t in tensors { t.zero() } }

    /// Fills the tensors from a float32 file laid out in the manifest's order.
    public func load(_ url: URL) throws {
        let v = try readFloats(url)
        guard v.count == count else { throw FlyError.format("\(url.lastPathComponent): \(v.count) values, expected \(count)") }
        var o = 0
        v.withUnsafeBufferPointer { src in
            for t in tensors { t.p.update(from: src.baseAddress! + o, count: t.n); o += t.n }
        }
    }

    public func copy(from other: TensorSet) {
        for (a, b) in zip(tensors, other.tensors) { a.copy(from: b) }
    }

    /// A new set with the same names, sizes and values.
    public func clone() -> TensorSet {
        let c = PlainWeights(names: names, counts: tensors.map { $0.n })
        c.copy(from: self)
        return c
    }
}

/// Tensors by PyTorch name, with no model-specific handles.
public final class PlainWeights: TensorSet {
    public let names: [String]
    public let tensors: [Buf]
    let byName: [String: Buf]

    public init(names: [String], counts: [Int]) {
        self.names = names
        tensors = counts.map { Buf($0) }
        byName = Dictionary(uniqueKeysWithValues: zip(names, tensors))
    }

    public convenience init(manifest m: Manifest) {
        self.init(names: m.params.map { $0.name }, counts: m.params.map { $0.count })
    }

    func get(_ name: String, _ count: Int) throws -> Buf {
        guard let b = byName[name] else { throw FlyError.format("manifest has no parameter \(name)") }
        guard b.n == count else { throw FlyError.format("\(name): \(b.n) values, expected \(count)") }
        return b
    }
}

/// What the app needs from a brain, whichever architecture the manifest names:
/// FlyBrainModel (populations: FlyFormer, with or without several brains, central complex, mushroom body) or
/// FlySliceModel (FlyFormer-S).
public protocol FlyModel: AnyObject {
    var seq: Int { get }
    var params: TensorSet { get }
    var grads: TensorSet { get }
    /// Constant PyTorch adds to the training loss (several brains); `forward` does not include it.
    var lossOffset: Double { get }
    /// Mean cross-entropy in nats per byte of `targets` given `ids`; keeps what `backward` needs.
    @discardableResult func forward(_ ids: [Int], _ targets: [Int]) -> Double
    /// Gradients of the last forward's loss into `grads` (overwritten).
    func backward()
    /// Next-byte probabilities at position t of the last forward.
    func probsRow(_ t: Int) -> UnsafeBufferPointer<Float>
    /// Byte-by-byte inference on the model's current weights.
    func makeStepper() -> FlyStepper
}

/// Byte-by-byte inference: one new byte costs one position, not the whole window.
public protocol FlyStepper: AnyObject {
    /// Feeds a whole context from scratch and returns the probabilities of the byte after it.
    @discardableResult func prime(_ ids: [Int]) -> UnsafeBufferPointer<Float>
    /// Adds one byte; when the window is full it restarts from the newest half of `history`.
    @discardableResult func feed(_ id: Int, history: [Int]?) -> UnsafeBufferPointer<Float>
}

extension FlyStepper {
    @discardableResult public func feed(_ id: Int) -> UnsafeBufferPointer<Float> { feed(id, history: nil) }
}

/// The model the manifest describes.
public func makeFlyModel(manifest m: Manifest, graphURL: URL, maxT: Int? = nil) throws -> FlyModel {
    if m.arch == "flyslice" { return try FlySliceModel(manifest: m, graphURL: graphURL, maxT: maxT) }
    return try FlyBrainModel(manifest: m, graphURL: graphURL, maxT: maxT)
}

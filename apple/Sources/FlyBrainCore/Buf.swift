#if canImport(Accelerate)
import Accelerate
#endif
import Foundation

/// A fixed-size float32 buffer with a stable pointer (tensors, activations, gradients, optimizer moments).
public final class Buf {
    public let p: UnsafeMutablePointer<Float>
    public let n: Int

    public init(_ n: Int) {
        self.n = n
        p = UnsafeMutablePointer<Float>.allocate(capacity: max(n, 1))
        p.initialize(repeating: 0, count: max(n, 1))
    }

    public convenience init(_ values: [Float]) {
        self.init(values.count)
        values.withUnsafeBufferPointer { src in
            if let b = src.baseAddress { p.update(from: b, count: values.count) }
        }
    }

    deinit { p.deallocate() }

    public func zero() {
        guard n > 0 else { return }
        #if canImport(Accelerate)
        vDSP_vclr(p, 1, vDSP_Length(n))
        #else
        p.update(repeating: 0, count: n)
        #endif
    }

    public func copy(from other: Buf) {
        precondition(other.n == n)
        p.update(from: other.p, count: n)
    }

    public subscript(i: Int) -> Float {
        get { p[i] }
        set { p[i] = newValue }
    }

    public var array: [Float] { Array(UnsafeBufferPointer(start: p, count: n)) }
}

/// Row-major C[M, N] = alpha * op(A)[M, K] * op(B)[K, N] + beta * C. lda / ldb / ldc are row strides as stored:
/// A is stored [M, lda] (or [K, lda] when transposed), B [K, ldb] (or [N, ldb] when transposed).
@inline(__always)
func gemm(_ ta: Bool, _ tb: Bool, _ M: Int, _ N: Int, _ K: Int, _ alpha: Float,
          _ A: UnsafePointer<Float>, _ lda: Int, _ B: UnsafePointer<Float>, _ ldb: Int,
          _ beta: Float, _ C: UnsafeMutablePointer<Float>, _ ldc: Int) {
    if M == 0 || N == 0 { return }
    #if canImport(Accelerate)
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                Int32(M), Int32(N), Int32(K), alpha, A, Int32(lda), B, Int32(ldb), beta, C, Int32(ldc))
    #else
    gemmPlain(ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)
    #endif
}

/// y[0..<n] += a * x[0..<n]
@inline(__always)
func axpyPlain(_ n: Int, _ a: Float, _ x: UnsafePointer<Float>, _ y: UnsafeMutablePointer<Float>) {
    var i = 0
    let av = SIMD8<Float>(repeating: a)
    while i + 8 <= n {
        let xv = UnsafeRawPointer(x + i).loadUnaligned(as: SIMD8<Float>.self)
        let yv = UnsafeRawPointer(y + i).loadUnaligned(as: SIMD8<Float>.self)
        UnsafeMutableRawPointer(y + i).storeBytes(of: yv + av * xv, as: SIMD8<Float>.self)
        i += 8
    }
    while i < n { y[i] += a * x[i]; i += 1 }
}

/// sum of x[i] * y[i] over 0..<n
@inline(__always)
func dotPlain(_ n: Int, _ x: UnsafePointer<Float>, _ y: UnsafePointer<Float>) -> Float {
    var i = 0
    var acc0 = SIMD8<Float>(repeating: 0), acc1 = SIMD8<Float>(repeating: 0)
    while i + 16 <= n {
        acc0 += UnsafeRawPointer(x + i).loadUnaligned(as: SIMD8<Float>.self)
            * UnsafeRawPointer(y + i).loadUnaligned(as: SIMD8<Float>.self)
        acc1 += UnsafeRawPointer(x + i + 8).loadUnaligned(as: SIMD8<Float>.self)
            * UnsafeRawPointer(y + i + 8).loadUnaligned(as: SIMD8<Float>.self)
        i += 16
    }
    var s = (acc0 + acc1).sum()
    while i < n { s += x[i] * y[i]; i += 1 }
    return s
}

/// cblas_sgemm (row-major) in plain Swift, for platforms without Accelerate (Linux) and as a readable reference.
/// Same arguments and meaning as `gemm`. C must not overlap A or B.
func gemmPlain(_ ta: Bool, _ tb: Bool, _ M: Int, _ N: Int, _ K: Int, _ alpha: Float,
               _ A: UnsafePointer<Float>, _ lda: Int, _ B: UnsafePointer<Float>, _ ldb: Int,
               _ beta: Float, _ C: UnsafeMutablePointer<Float>, _ ldc: Int) {
    if M == 0 || N == 0 { return }
    if beta != 1 {                                    // C = beta * C (beta 0 overwrites, also NaN, as BLAS does)
        for i in 0..<M {
            let c = C + i * ldc
            if beta == 0 { for j in 0..<N { c[j] = 0 } } else { for j in 0..<N { c[j] *= beta } }
        }
    }
    if K == 0 || alpha == 0 { return }
    switch (ta, tb) {
    case (false, false):                              // C[i, :] += alpha * A[i, k] * B[k, :]
        for i in 0..<M {
            let a = A + i * lda, c = C + i * ldc
            for k in 0..<K { axpyPlain(N, alpha * a[k], B + k * ldb, c) }
        }
    case (false, true):                               // C[i, j] += alpha * dot(A[i, :], B[j, :])
        for i in 0..<M {
            let a = A + i * lda, c = C + i * ldc
            for j in 0..<N { c[j] += alpha * dotPlain(K, a, B + j * ldb) }
        }
    case (true, false):                               // C[i, :] += alpha * A[k, i] * B[k, :]
        for k in 0..<K {
            let a = A + k * lda, b = B + k * ldb
            for i in 0..<M { axpyPlain(N, alpha * a[i], b, C + i * ldc) }
        }
    case (true, true):                                // C[i, j] += alpha * sum_k A[k, i] * B[j, k]
        for i in 0..<M {
            let c = C + i * ldc
            for j in 0..<N {
                let b = B + j * ldb
                var s: Float = 0
                for k in 0..<K { s += A[k * lda + i] * b[k] }
                c[j] += alpha * s
            }
        }
    }
}

/// Reads a whole file of little-endian float32 values.
func readFloats(_ url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    precondition(data.count % 4 == 0, "\(url.lastPathComponent): size is not a multiple of 4")
    var out = [Float](repeating: 0, count: data.count / 4)
    _ = out.withUnsafeMutableBytes { data.copyBytes(to: $0) }
    return out   // Apple platforms (and x86-64 / arm64 Linux) are little-endian, as the files are
}

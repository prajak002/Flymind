// swift-tools-version:5.9
// FlyBrainCore: the byte-level FlyFormer (one male fly brain, 64 populations) in plain Swift + Accelerate,
// with a hand-written backward pass, so it trains on iPhone and Apple Watch without ExecuTorch or MLX.
// Run `swift test -c release` on a Mac before building the apps (see README.md).
import PackageDescription

let package = Package(
    name: "FlyBrainCore",
    platforms: [.iOS(.v17), .watchOS(.v10), .macOS(.v14)],
    products: [.library(name: "FlyBrainCore", targets: ["FlyBrainCore"])],
    targets: [
        .target(name: "FlyBrainCore", path: "Sources/FlyBrainCore",
                linkerSettings: [.linkedFramework("Accelerate", .when(platforms: [.iOS, .watchOS, .macOS]))]),
        .testTarget(name: "FlyBrainCoreTests", dependencies: ["FlyBrainCore"], path: "Tests/FlyBrainCoreTests",
                    exclude: ["Fixtures"]),
    ]
)

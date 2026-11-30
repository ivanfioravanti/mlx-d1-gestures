// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "D1Kit",
    platforms: [.iOS("27.0"), .macOS("27.0")],
    products: [.library(name: "D1Kit", targets: ["D1Kit"])],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0"))],  // the trainable top layers
    targets: [
        .target(name: "D1Kit", dependencies: [.product(name: "MLX", package: "mlx-swift")],
                resources: [.copy("d1.json"), .copy("prompt"), .copy("prompt_teach"), .copy("tokenizer.bin")]
                    + (1...8).flatMap { [Resource.copy("d1_teach\($0).json"), .copy("prompt_teach\($0)")] },  // Teach: one set per name length
                swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "D1KitTests", dependencies: ["D1Kit"], exclude: ["Fixtures"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)

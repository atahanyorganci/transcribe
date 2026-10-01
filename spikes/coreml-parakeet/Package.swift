// swift-tools-version:5.10
// Spike for issue #8 / REC-0011: FluidVoice's Parakeet TDT v3 pipeline (FluidAudio, Core ML,
// Neural Engine) timed the way `transcribe-model-darwin`'s bench times MLX.
import PackageDescription

let package = Package(
    name: "ParakeetCoreMLBench",
    platforms: [.macOS(.v14)],
    dependencies: [
        // The revision FluidVoice pins.
        .package(url: "https://github.com/altic-dev/FluidAudio.git", revision: "09c23cce76126920b3ff6710cdb154bdf9c126b8")
    ],
    targets: [
        .executableTarget(
            name: "ParakeetCoreMLBench",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")]
        )
    ]
)

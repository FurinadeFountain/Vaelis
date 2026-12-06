// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "Vaelis",
    platforms: [.macOS(.v27)],
    products: [
        .library(name: "VaelisCore", targets: ["VaelisCore"]),
        .library(name: "VaelisCapture", targets: ["VaelisCapture"]),
        .library(name: "VaelisFlow", targets: ["VaelisFlow"]),
        .library(name: "VaelisDisplay", targets: ["VaelisDisplay"]),
        .library(name: "VaelisAudio", targets: ["VaelisAudio"]),
        .executable(name: "VaelisMVP", targets: ["VaelisMVP"]),
    ],
    targets: [
        .target(name: "VaelisCore"),
        .target(name: "VaelisCapture", dependencies: ["VaelisCore"]),
        .target(name: "VaelisFlow", dependencies: ["VaelisCore"]),
        .target(name: "VaelisDisplay", dependencies: ["VaelisCore"]),
        .target(name: "VaelisAudio", dependencies: ["VaelisCore"]),
        .executableTarget(
            name: "VaelisMVP",
            dependencies: ["VaelisCore", "VaelisCapture", "VaelisFlow", "VaelisDisplay", "VaelisAudio"]
        ),
        .testTarget(name: "VaelisCoreTests", dependencies: ["VaelisCore"]),
        .testTarget(name: "VaelisCaptureTests", dependencies: ["VaelisCapture", "VaelisCore"]),
        .testTarget(name: "VaelisFlowTests", dependencies: ["VaelisFlow", "VaelisCore", "VaelisCapture"]),
        .testTarget(name: "VaelisDisplayTests", dependencies: ["VaelisDisplay", "VaelisCore"]),
        .testTarget(name: "VaelisAudioTests", dependencies: ["VaelisAudio", "VaelisCore"]),
    ],
    swiftLanguageModes: [.v6]
)

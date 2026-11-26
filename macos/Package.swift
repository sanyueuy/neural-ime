// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "NeuralIME",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "NeuralIMECore", targets: ["NeuralIMECore"]),
        .executable(name: "NeuralIME", targets: ["NeuralIMEApp"]),
        .executable(name: "NeuralVoice", targets: ["NeuralVoiceApp"]),
    ],
    targets: [
        .target(
            name: "NeuralIMECore",
            path: "Sources/NeuralIMECore",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "NeuralIMEApp",
            dependencies: ["NeuralIMECore"],
            path: "Sources/NeuralIMEApp",
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [
                .linkedFramework("Cocoa"),
                .linkedFramework("InputMethodKit"),
                .linkedFramework("Carbon"),
            ]
        ),
        .executableTarget(
            name: "NeuralVoiceApp",
            path: "Sources/NeuralVoiceApp",
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [
                .linkedFramework("Cocoa"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Carbon"),
            ]
        ),
        .executableTarget(
            name: "NeuralIMETestRunner",
            dependencies: ["NeuralIMECore"],
            path: "Tests/NeuralIMECoreTests",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)

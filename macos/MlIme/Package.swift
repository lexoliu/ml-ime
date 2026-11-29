// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MlIme",
    platforms: [.macOS(.v14)],
    targets: [
        .systemLibrary(
            name: "Cmlime",
            path: "Sources/Cmlime"
        ),
        .executableTarget(
            name: "MlIme",
            dependencies: ["Cmlime"],
            swiftSettings: [.swiftLanguageMode(.v6)],
            linkerSettings: [
                .linkedFramework("CoreML"),
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Security"),
                .linkedFramework("SystemConfiguration"),
                .linkedLibrary("c++"),
            ]
        ),
    ]
)

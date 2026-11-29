import Carbon
import Cocoa
import InputMethodKit
import os

private let logger = Logger(subsystem: "cool.lexo.inputmethod.MlIme", category: "main")

private func resolveModelDir() -> URL {
    let fm = FileManager.default
    if let env = ProcessInfo.processInfo.environment["MLIME_MODEL_DIR"], !env.isEmpty {
        return URL(fileURLWithPath: env)
    }
    if let bundled = Bundle.main.resourceURL?.appendingPathComponent("model"),
       fm.fileExists(atPath: bundled.appendingPathComponent("key-model.json").path) {
        return bundled
    }
    return fm.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/ml-ime/model")
}

private func resolveArcsPath(beside modelDir: URL) -> URL? {
    let fm = FileManager.default
    if let env = ProcessInfo.processInfo.environment["MLIME_ARCS_PATH"], !env.isEmpty {
        let url = URL(fileURLWithPath: env)
        return fm.fileExists(atPath: url.path) ? url : nil
    }
    let candidates = [
        modelDir.deletingLastPathComponent().appendingPathComponent("arcs.tsv"),
        modelDir.appendingPathComponent("arcs.tsv"),
    ]
    return candidates.first { fm.fileExists(atPath: $0.path) }
}

let bundle = Bundle.main
guard let connectionName = bundle.infoDictionary?["InputMethodConnectionName"] as? String else {
    fatalError("Info.plist is missing InputMethodConnectionName")
}
guard let identifier = bundle.bundleIdentifier else {
    fatalError("bundle has no identifier; the executable must run inside its .app")
}

// Register idempotently on every launch so Text Input Sources indexes the bundle.
let registration = TISRegisterInputSource(bundle.bundleURL as CFURL)
guard registration == noErr else {
    fatalError("TISRegisterInputSource refused \(bundle.bundleURL.path): OSStatus \(registration)")
}
logger.info("registered input source from \(bundle.bundleURL.path, privacy: .public)")

let modelDir = resolveModelDir()
let arcsPath = resolveArcsPath(beside: modelDir)
MainActor.assumeIsolated {
    let bridge = RuntimeBridge()
    bridge.start(modelDir: modelDir, arcsPath: arcsPath)
    MlImeController.runtime = bridge
    MlImeController.panel = CandidatePanel()
}

guard let server = IMKServer(name: connectionName, bundleIdentifier: identifier) else {
    fatalError("IMKServer refused to start on connection \(connectionName)")
}
logger.info("ml-ime listening on \(connectionName, privacy: .public), model=\(modelDir.path, privacy: .public)")

withExtendedLifetime(server) {
    NSApplication.shared.run()
}

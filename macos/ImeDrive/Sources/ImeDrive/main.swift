import ApplicationServices
import Carbon
import Cocoa
import Foundation

/// ime-drive --engine <apple|sogou|baidu> --eval-set <jsonl> --out <jsonl>
///
///   --list              dump every installed input source as JSON and exit
///   --limit N           stop after N records this run (smoke tests)
///   --key-wait-cap-ms N per-key settle budget (default 300)
///   --key-delay-ms N    minimum inter-key pacing in ms (default 20)
///   --record-timeout-ms N per-record wall budget (default 20000)
///   --cloud-wait-ms N   minimum wait for cloud candidates (default: apple 0,
///                       sogou 600, baidu 500)
///   --warmup-ms N       initial post-select wait before readiness probe
///                       (default: sogou 15000, apple/baidu 2000)
///   --max-chunk-keys N  max ASCII keys per syllable-boundary chunk before
///                       committing with Space (default: sogou/baidu 54,
///                       apple 90; 0 disables pre-chunking for raw-burst stress)
///   --allow-unready-models
///                       allow running Sogou even if its asynchronously
///                       downloaded on-device neural models (< 50 MB) are missing
///   --slice S           dev|test|all (default all; dev share 0.0905)
///   --watch-bundle S    extra bundle-id substring for candidate-window owners
struct Args {
    var engine = ""
    var evalSet: URL?
    var out: URL?
    var limit: Int?
    var list = false
    var keyWaitCapMs = 300
    var keyDelayMs = 20
    var recordTimeoutMs = 20_000
    var cloudWaitMs: Int?
    var warmupMs: Int?
    var maxChunkKeys: Int?
    var allowUnreadyModels = false
    var slice = "all"
    var watchBundle: String?

    private static func parseNonNegativeInt(_ raw: String?, flag: String) -> Int {
        guard let raw, let value = Int(raw), value >= 0 else {
            FileHandle.standardError.write(
                "ime-drive: \(flag) requires a non-negative integer\n".data(using: .utf8)!)
            exit(2)
        }
        return value
    }

    static func parse() -> Args {
        var args = Args()
        var iterator = CommandLine.arguments.dropFirst().makeIterator()
        while let flag = iterator.next() {
            switch flag {
            case "--engine": args.engine = iterator.next() ?? ""
            case "--eval-set": args.evalSet = iterator.next().map(URL.init(fileURLWithPath:))
            case "--out": args.out = iterator.next().map(URL.init(fileURLWithPath:))
            case "--limit": args.limit = iterator.next().flatMap(Int.init)
            case "--list": args.list = true
            case "--key-wait-cap-ms":
                args.keyWaitCapMs = parseNonNegativeInt(iterator.next(), flag: flag)
            case "--key-delay-ms":
                args.keyDelayMs = parseNonNegativeInt(iterator.next(), flag: flag)
            case "--record-timeout-ms":
                args.recordTimeoutMs = parseNonNegativeInt(iterator.next(), flag: flag)
            case "--cloud-wait-ms":
                args.cloudWaitMs = parseNonNegativeInt(iterator.next(), flag: flag)
            case "--warmup-ms":
                args.warmupMs = parseNonNegativeInt(iterator.next(), flag: flag)
            case "--max-chunk-keys":
                args.maxChunkKeys = parseNonNegativeInt(iterator.next(), flag: flag)
            case "--allow-unready-models":
                args.allowUnreadyModels = true
            case "--slice": args.slice = iterator.next() ?? "all"
            case "--watch-bundle": args.watchBundle = iterator.next()
            case "--help", "-h":
                let usage =
                    "usage: ime-drive --engine <apple|sogou|baidu> --eval-set f.jsonl "
                    + "--out o.jsonl [--limit N] [--key-wait-cap-ms N] [--key-delay-ms N] "
                    + "[--record-timeout-ms N] [--cloud-wait-ms N] [--warmup-ms N] "
                    + "[--max-chunk-keys N] [--allow-unready-models] "
                    + "[--slice dev|test|all] [--list] [--watch-bundle S]\n"
                FileHandle.standardError.write(usage.data(using: .utf8)!)
                exit(0)
            default:
                FileHandle.standardError.write(
                    "ime-drive: unknown argument \(flag)\n".data(using: .utf8)!)
                exit(2)
            }
        }
        return args
    }
}

struct EngineSpec {
    let sourceIdHints: [String]
    let bundleHints: [String]
    let panelHasAxText: Bool
    let defaultCloudWaitMs: Int
    let defaultWarmupMs: Int
    let defaultMaxChunkKeys: Int
}

let engines: [String: EngineSpec] = [
    "apple": EngineSpec(
        sourceIdHints: ["com.apple.inputmethod.scim.itabc"],
        bundleHints: ["com.apple.inputmethod"], panelHasAxText: true,
        defaultCloudWaitMs: 0, defaultWarmupMs: 2_000, defaultMaxChunkKeys: 90
    ),
    "sogou": EngineSpec(
        sourceIdHints: ["com.sogou.inputmethod.sogou.pinyin", "sogou"],
        bundleHints: ["sogou"], panelHasAxText: true,
        defaultCloudWaitMs: 600, defaultWarmupMs: 15_000, defaultMaxChunkKeys: 54
    ),
    "baidu": EngineSpec(
        sourceIdHints: ["com.baidu.inputmethod.baiduim.pinyin", "baidu"],
        bundleHints: ["baidu"], panelHasAxText: false,
        defaultCloudWaitMs: 500, defaultWarmupMs: 5_000, defaultMaxChunkKeys: 54
    ),
]

func err(_ message: String) -> Never {
    FileHandle.standardError.write("ime-drive: \(message)\n".data(using: .utf8)!)
    exit(1)
}

let args = Args.parse()

if args.list {
    let sources = allInputSources().map(\.asDict)
    let data = try! JSONSerialization.data(
        withJSONObject: sources, options: [.prettyPrinted])
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write("\n".data(using: .utf8)!)
    exit(0)
}

guard let spec = engines[args.engine] else {
    err("unknown engine \(args.engine); want one of \(engines.keys.sorted())")
}
guard let evalSet = args.evalSet, let out = args.out else {
    err("--eval-set and --out are required")
}
guard ["dev", "test", "all"].contains(args.slice) else {
    err("--slice must be dev, test or all, got \(args.slice)")
}

// Fail fast when benchmarking Sogou before its asynchronously downloaded
// on-device generative neural models (~460 MB) have arrived, unless explicitly
// overridden with --allow-unready-models.
if args.engine == "sogou" {
    let modelBytes = EngineState.sogouDownloadedModelBytes()
    let modelMB = Double(modelBytes) / (1024 * 1024)
    FileHandle.standardError.write(
        String(format: "ime-drive: sogou downloaded models = %.1f MB\n", modelMB)
            .data(using: .utf8)!)
    if modelBytes < EngineState.sogouMinModelBytes && !args.allowUnreadyModels {
        err(
            String(
                format:
                    "sogou downloaded neural models only %.1f MB (< 50 MB); wait for Sogou background model downloads (e.g. models/gen_*) to finish or pass --allow-unready-models",
                modelMB))
    }
}

let trusted = AXIsProcessTrustedWithOptions(
    ["AXTrustedCheckOptionPrompt" as CFString: true] as CFDictionary)
FileHandle.standardError.write(
    "ime-drive: accessibility trusted=\(trusted)\n".data(using: .utf8)!)

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let window = NSWindow(
    contentRect: NSRect(x: 200, y: 200, width: 640, height: 200),
    styleMask: [.titled, .closable, .miniaturizable],
    backing: .buffered, defer: false)
window.title = "ime-drive — \(args.engine)"
let textView = NSTextView(frame: NSRect(x: 0, y: 0, width: 640, height: 200))
textView.font = NSFont.systemFont(ofSize: 24)
textView.isAutomaticQuoteSubstitutionEnabled = false
textView.isAutomaticTextReplacementEnabled = false
textView.isAutomaticDashSubstitutionEnabled = false
textView.isAutomaticSpellingCorrectionEnabled = false
window.contentView = textView
window.orderFrontRegardless()
window.makeKeyAndOrderFront(nil)
app.activate(ignoringOtherApps: true)
window.makeFirstResponder(textView)

var sources = allInputSources()
var picked = spec.sourceIdHints
    .compactMap { hint in sources.first { $0.id.lowercased().contains(hint) } }
    .first
guard let wanted = picked else {
    err(
        "no input source for engine \(args.engine); installed ids:\n"
            + sources.map { "  \($0.id)" }.joined(separator: "\n"))
}
if !wanted.enabled {
    let status = TISEnableInputSource(wanted.source)
    if status != noErr {
        err("TISEnableInputSource(\(wanted.id)) -> OSStatus \(status)")
    }
    sources = allInputSources()
    picked = sources.first { $0.id == wanted.id }
}
guard var source = picked else {
    err("input source \(wanted.id) vanished after enabling")
}
if let failure = select(source) {
    let parentID = source.id.components(separatedBy: ".").dropLast().joined(separator: ".")
    guard var parent = sources.first(where: { $0.id == parentID }) else {
        err(failure)
    }
    if !parent.enabled {
        let status = TISEnableInputSource(parent.source)
        if status != noErr {
            err("TISEnableInputSource(\(parent.id)) -> OSStatus \(status)")
        }
        sources = allInputSources()
        guard let fresh = sources.first(where: { $0.id == parentID }) else {
            err("input source \(parentID) vanished after enabling")
        }
        parent = fresh
    }
    if let parentFailure = select(parent) {
        err("\(failure); parent \(parent.id): \(parentFailure)")
    }
    source = parent
}
FileHandle.standardError.write(
    "ime-drive: selected input source \(source.id) (\(source.name))\n".data(using: .utf8)!)

let clientBounds: CGRect = {
    let frame = window.frame
    let screenHeight = NSScreen.main?.frame.height ?? 0
    return CGRect(
        x: frame.minX, y: screenHeight - frame.maxY,
        width: frame.width, height: frame.height)
}()

let hints = spec.bundleHints + (args.watchBundle.map { [$0] } ?? [])
var watchPids = Set<pid_t>()
let watchDeadline = Date().addingTimeInterval(10)
while Date() < watchDeadline {
    watchPids = Set(
        NSWorkspace.shared.runningApplications.compactMap { app in
            guard let bundleID = app.bundleIdentifier?.lowercased() else { return nil }
            return hints.contains { bundleID.contains($0.lowercased()) }
                ? app.processIdentifier : nil
        })
    if !watchPids.isEmpty { break }
    usleep(200_000)
}
FileHandle.standardError.write(
    "ime-drive: watching pids \(watchPids.sorted()) for the candidate window\n"
        .data(using: .utf8)!)

let cloudWaitMs = args.cloudWaitMs ?? spec.defaultCloudWaitMs
let warmupMs = args.warmupMs ?? spec.defaultWarmupMs
let maxChunkKeys = args.maxChunkKeys ?? spec.defaultMaxChunkKeys
nonisolated(unsafe) var driver: Driver!
do {
    driver = try Driver(
        engine: args.engine, evalSet: evalSet, out: out, textView: textView,
        watchPids: watchPids, bundleHints: hints, sourceID: source.id,
        clientBounds: clientBounds, keyWaitCapMs: args.keyWaitCapMs,
        keyDelayMs: args.keyDelayMs, recordTimeoutMs: args.recordTimeoutMs,
        cloudWaitMs: cloudWaitMs, warmupMs: warmupMs,
        maxChunkKeys: maxChunkKeys, allowUnreadyModels: args.allowUnreadyModels,
        slice: args.slice, panelHasAxText: spec.panelHasAxText)
} catch {
    err("setup failed: \(error.localizedDescription)")
}

DispatchQueue.global(qos: .userInitiated).async {
    driver.run(limit: args.limit)
    exit(0)
}

app.run()

import Cocoa
import Foundation

/// The record loop: warm up the input method, split long pinyin inputs at
/// validated syllable boundaries before hitting an engine's composition cap,
/// type each chunk with paced keystrokes, wait for candidate settlement,
/// verify marked text before committing via Space, and append one JSON line
/// per record to the journal.
final class Driver {
    /// One line of the eval set: the keystrokes are all the driver needs.
    struct EvalRow {
        let index: Int
        let pinyin: String
    }

    /// ANSI virtual key codes for the characters an eval record can hold.
    private static let keycodes: [Character: CGKeyCode] = [
        "a": 0x00, "s": 0x01, "d": 0x02, "f": 0x03, "h": 0x04, "g": 0x05, "z": 0x06,
        "x": 0x07, "c": 0x08, "v": 0x09, "b": 0x0B, "q": 0x0C, "w": 0x0D, "e": 0x0E,
        "r": 0x0F, "y": 0x10, "t": 0x11, "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15,
        "6": 0x16, "5": 0x17, "9": 0x19, "7": 0x1A, "8": 0x1C, "0": 0x1D, "o": 0x1F,
        "u": 0x20, "i": 0x22, "p": 0x23, "l": 0x25, "j": 0x26, "'": 0x27, "k": 0x28,
        "n": 0x2D, "m": 0x2E, "-": 0x1B, "=": 0x18, "[": 0x21, "]": 0x1E, ";": 0x29,
        ",": 0x2B, "/": 0x2C, ".": 0x2F, "\\": 0x2A, " ": 0x31,
    ]

    private let engine: String
    private let textView: NSTextView
    private var watchPids: Set<pid_t>
    private let bundleHints: [String]
    private let sourceID: String
    private let clientBounds: CGRect
    private let eventSource = CGEventSource(stateID: .hidSystemState)
    private let keyWaitCapMs: Int
    private let keyDelayMs: Int
    private let recordTimeoutMs: Int
    private let cloudWaitMs: Int
    private let warmupMs: Int
    private let maxChunkKeys: Int
    private let allowUnreadyModels: Bool
    private let panelHasAxText: Bool
    private var readinessReport: [String: Any] = [:]

    private let out: FileHandle
    private let done: Set<Int>
    private let slice: String
    private static let devShare = 0.0905

    init(
        engine: String, evalSet: URL, out outURL: URL, textView: NSTextView,
        watchPids: Set<pid_t>, bundleHints: [String], sourceID: String,
        clientBounds: CGRect, keyWaitCapMs: Int, keyDelayMs: Int,
        recordTimeoutMs: Int, cloudWaitMs: Int, warmupMs: Int,
        maxChunkKeys: Int, allowUnreadyModels: Bool, slice: String,
        panelHasAxText: Bool
    ) throws {
        self.engine = engine
        self.textView = textView
        self.watchPids = watchPids
        self.bundleHints = bundleHints
        self.sourceID = sourceID
        self.clientBounds = clientBounds
        self.keyWaitCapMs = keyWaitCapMs
        self.keyDelayMs = keyDelayMs
        self.recordTimeoutMs = recordTimeoutMs
        self.cloudWaitMs = cloudWaitMs
        self.warmupMs = warmupMs
        self.maxChunkKeys = maxChunkKeys
        self.allowUnreadyModels = allowUnreadyModels
        self.slice = slice
        self.panelHasAxText = panelHasAxText

        var rows: [EvalRow] = []
        var index = 0
        for line in try String(contentsOf: evalSet, encoding: .utf8).split(
            whereSeparator: \.isNewline)
        {
            if line.trimmingCharacters(in: .whitespaces).isEmpty { continue }
            guard let data = line.data(using: .utf8),
                let row = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let pinyin = row["pinyin"] as? String,
                let text = row["text"] as? String
            else {
                throw NSError(
                    domain: "ImeDrive", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "bad eval-set line \(index + 1)"])
            }
            let isDev =
                Double(
                    Blake2b.digest(
                        pinyin: pinyin, text: text,
                        context: row["context"] as? String))
                / Double(UInt64.max) < Self.devShare
            if slice == "all" || (slice == "dev") == isDev {
                rows.append(EvalRow(index: index, pinyin: pinyin))
            }
            index += 1
        }
        self.rows = rows

        var done: Set<Int> = []
        if FileManager.default.fileExists(atPath: outURL.path),
            let bytes = try? Data(contentsOf: outURL), !bytes.isEmpty
        {
            var clean = bytes
            if bytes.last != 0x0A {
                let lastNewline = bytes.lastIndex(of: 0x0A).map { $0 + 1 } ?? 0
                let repair = try FileHandle(forWritingTo: outURL)
                try repair.truncate(atOffset: UInt64(lastNewline))
                try repair.close()
                clean = bytes.prefix(lastNewline)
            }
            if let existing = String(data: clean, encoding: .utf8) {
                for line in existing.split(whereSeparator: \.isNewline) {
                    guard let data = line.data(using: .utf8),
                        let row = try? JSONSerialization.jsonObject(with: data)
                            as? [String: Any],
                        let record = row["record"] as? Int
                    else { continue }
                    done.insert(record)
                }
            }
        }
        self.done = done
        if !FileManager.default.fileExists(atPath: outURL.path) {
            FileManager.default.createFile(atPath: outURL.path, contents: nil)
        }
        out = try FileHandle(forWritingTo: outURL)
        out.seekToEndOfFile()
    }

    private let rows: [EvalRow]

    /// Wait for the input method to finish cold initialization and prove it
    /// enters marked composition with a CJK candidate window on a non-corpus
    /// probe (`nihao`) before typing any eval record. Never commits, so no
    /// learned-word state is created.
    func warmup() -> Bool {
        if warmupMs > 0 {
            FileHandle.standardError.write(
                "ime-drive: warming up \(engine) for \(warmupMs) ms...\n".data(using: .utf8)!)
            usleep(useconds_t(warmupMs * 1000))
        }
        for attempt in 1...4 {
            clearView()
            let deadline = Date().addingTimeInterval(5.0)
            for char in "nihao" {
                guard let code = Self.keycodes[char] else { continue }
                let before = viewState()
                post(code)
                waitStateChange(since: before, timeoutMs: keyWaitCapMs, deadline: deadline)
                if keyDelayMs > 0 { usleep(useconds_t(keyDelayMs * 1000)) }
            }
            refreshWatchPids()
            let state = viewState()
            var panelReady = false
            if panelHasAxText {
                var mutations: [Int] = []
                if let page = waitForCandidates(
                    timeoutMs: 2000, minWaitMs: min(cloudWaitMs, 400), mutationsMs: &mutations),
                    !page.isEmpty
                {
                    panelReady = true
                }
            } else {
                panelReady = waitForPanel(timeoutMs: 2000, minWaitMs: 200)
            }
            // Cancel composition with Escape without committing.
            let beforeEsc = viewState()
            post(CGKeyCode(0x35))
            if panelHasAxText {
                waitStateChange(since: beforeEsc, timeoutMs: 300, deadline: Date().addingTimeInterval(1.0))
            } else {
                waitPanelGone(since: beforeEsc, timeoutMs: 300, deadline: Date().addingTimeInterval(1.0))
            }
            clearView()
            if state.markedLength > 0 && panelReady {
                FileHandle.standardError.write(
                    "ime-drive: warmup verified on attempt \(attempt) (marked=\(state.markedLength))\n"
                        .data(using: .utf8)!)
                if engine == "sogou" {
                    return verifySogouHealth()
                }
                return true
            }
            FileHandle.standardError.write(
                "ime-drive: warmup attempt \(attempt) not ready (marked=\(state.markedLength), panel=\(panelReady)), retrying in 5s...\n"
                    .data(using: .utf8)!)
            usleep(5_000_000)
        }
        return false
    }

    /// Type `pinyin` without committing (always cancelling with Escape) and
    /// return the settled candidate page plus mutation timestamps.
    private func probeCandidates(_ pinyin: String, waitMs: Int) -> ([String], [Int]) {
        clearView()
        let deadline = Date().addingTimeInterval(8.0)
        for char in pinyin {
            guard let code = Self.keycodes[char] else { continue }
            let before = viewState()
            post(code)
            waitStateChange(since: before, timeoutMs: keyWaitCapMs, deadline: deadline)
            if keyDelayMs > 0 { usleep(useconds_t(keyDelayMs * 1000)) }
        }
        refreshWatchPids()
        var mutations: [Int] = []
        let page =
            waitForCandidates(
                timeoutMs: max(1800, waitMs + 900), minWaitMs: waitMs,
                mutationsMs: &mutations) ?? []
        let beforeEsc = viewState()
        post(CGKeyCode(0x35))
        waitStateChange(since: beforeEsc, timeoutMs: 300, deadline: Date().addingTimeInterval(1.0))
        clearView()
        return (page, mutations)
    }

    /// Non-committing Sogou health gate verifying both:
    /// 1. Local bigram LM is intact (catches broken/unwritable `*.serdata.bin.*`).
    /// 2. Live cloud candidate service is responding (catches silent cloud
    ///    disconnects where `top-2` drops by ~14-20 pp on `<= 9`-char sentences).
    private func verifySogouHealth() -> Bool {
        let bigramInput = "haiyouyidingyaoyiqingdanweizhu"
        let bigramExpected = "还有一定要以清淡为主"
        let (bgPage, bgMut) = probeCandidates(bigramInput, waitMs: cloudWaitMs)
        let bgTop1 = bgPage.first ?? ""
        let bgOk = bgTop1 == bigramExpected
        readinessReport["bigram_probe"] = [
            "input": bigramInput,
            "expected": bigramExpected,
            "got": bgTop1,
            "first_page": Array(bgPage.prefix(5)),
            "mutations_ms": bgMut,
            "passed": bgOk,
        ]
        FileHandle.standardError.write(
            "ime-drive: sogou bigram probe passed=\(bgOk) got=\(bgTop1) (want \(bigramExpected))\n"
                .data(using: .utf8)!)
        if !bgOk && !allowUnreadyModels {
            FileHandle.standardError.write(
                "ime-drive: FATAL: sogou bigram LM appears broken (check *.serdata.bin.* and SogouInput.app permissions, or pass --allow-unready-models)\n"
                    .data(using: .utf8)!)
            return false
        }

        // Three short phrases where Sogou's offline engine (including the
        // downloaded 452 MB gen_f2_v50_g1 neural model) misses the entire
        // first page while live cloud places the exact target into top-2.
        // Verified across five independent macOS 26.6.2 runs (#371):
        //   yuanquanshijieheping:       local "圆圈世界和平", cloud "愿全世界和平"
        //   fangshoujianzhidishuibulou: local "放手兼职滴水不漏", cloud "防守简直滴水不漏"
        //   jintianshigutongsedewo:     local "今天是古铜色得我/喔", cloud "今天是古铜色的我"
        let cloudProbes: [(String, String)] = [
            ("yuanquanshijieheping", "愿全世界和平"),
            ("fangshoujianzhidishuibulou", "防守简直滴水不漏"),
            ("jintianshigutongsedewo", "今天是古铜色的我"),
        ]
        var bestPassed = 0
        var bestDetails: [[String: Any]] = []
        for round in 1...2 {
            var passed = 0
            var details: [[String: Any]] = []
            for (py, expected) in cloudProbes {
                let (page, mut) = probeCandidates(py, waitMs: max(cloudWaitMs, 600))
                let hit = page.prefix(2).contains(expected)
                if hit { passed += 1 }
                details.append([
                    "input": py,
                    "expected": expected,
                    "first_page": Array(page.prefix(5)),
                    "mutations_ms": mut,
                    "hit_top2": hit,
                ])
            }
            if passed >= bestPassed {
                bestPassed = passed
                bestDetails = details
            }
            if passed >= 2 { break }
            if round == 1 {
                FileHandle.standardError.write(
                    "ime-drive: sogou cloud probe round 1 only \(passed)/\(cloudProbes.count); retrying in 3s...\n"
                        .data(using: .utf8)!)
                usleep(3_000_000)
            }
        }
        let cloudOk = bestPassed >= 2
        readinessReport["cloud_probe"] = [
            "passed": bestPassed,
            "total": cloudProbes.count,
            "ok": cloudOk,
            "details": bestDetails,
        ]
        FileHandle.standardError.write(
            "ime-drive: sogou cloud probe \(bestPassed)/\(cloudProbes.count) ok=\(cloudOk)\n"
                .data(using: .utf8)!)
        if !cloudOk && !allowUnreadyModels {
            FileHandle.standardError.write(
                "ime-drive: FATAL: sogou cloud candidates appear offline (\(bestPassed)/\(cloudProbes.count) top-2 hits; pass --allow-unready-models to override)\n"
                    .data(using: .utf8)!)
            return false
        }
        return true
    }

    /// JSON-serializable meta line, written once at the top of a fresh file.
    func writeMeta() {
        var meta: [String: Any] = [
            "type": "meta",
            "engine": engine,
            "slice": slice,
            "cloud_wait_ms": cloudWaitMs,
            "key_delay_ms": keyDelayMs,
            "warmup_ms": warmupMs,
            "max_chunk_keys": maxChunkKeys,
            "input_source_id": sourceID,
            "macos": ProcessInfo.processInfo.operatingSystemVersionString,
            "started": ISO8601DateFormatter().string(from: Date()),
            "pid": Int(ProcessInfo.processInfo.processIdentifier),
            "engine_state": EngineState.snapshot(engine: engine),
        ]
        if !readinessReport.isEmpty {
            meta["readiness_probes"] = readinessReport
        }
        if out.offsetInFile == 0 {
            write(meta)
        }
    }

    /// Type every record that is not already in the results file.
    func run(limit: Int?) {
        if !warmup() {
            FileHandle.standardError.write(
                "ime-drive: FATAL: \(engine) never entered composition during warmup\n"
                    .data(using: .utf8)!)
            exit(1)
        }
        writeMeta()
        var typed = 0
        for row in rows {
            if done.contains(row.index) { continue }
            let result = typeOne(row)
            write(result)
            if result["failed"] as? Bool == true {
                FileHandle.standardError.write(
                    "ime-drive: record \(row.index) failed: \(result["error"] ?? "")\n"
                        .data(using: .utf8)!)
            }
            typed += 1
            if typed % 50 == 0 {
                FileHandle.standardError.write(
                    "ime-drive: \(typed) records (index \(row.index))\n".data(using: .utf8)!)
            }
            if let limit, typed >= limit { break }
        }
        FileHandle.standardError.write(
            "ime-drive: done, \(typed) records this run\n".data(using: .utf8)!)
    }

    private func typeOne(_ row: EvalRow) -> [String: Any] {
        let start = Date()
        let deadline = start.addingTimeInterval(Double(recordTimeoutMs) / 1000)
        clearView()
        var sawWindow = false
        var firstPage: [String] = []
        var presses = 0
        var chunkCommits = 0
        var settleMutationsMs: [Int] = []
        let maxPresses = row.pinyin.count + 16
        var error: String?

        let chunks = PinyinChunker.split(row.pinyin, maxChunkKeys: maxChunkKeys)
        let chunkLengths = chunks.map(\.count)

        typing: do {
            for (chunkIdx, chunk) in chunks.enumerated() {
                var pendingKeysInChunk = 0
                for char in chunk {
                    guard let code = Self.keycodes[char] else {
                        error = "no keycode for \(char.debugDescription)"
                        break typing
                    }
                    if Date() > deadline {
                        error = "timed out after \(recordTimeoutMs) ms while typing"
                        break typing
                    }
                    let before = viewState()
                    post(code)
                    waitStateChange(since: before, timeoutMs: keyWaitCapMs, deadline: deadline)
                    if keyDelayMs > 0 {
                        usleep(useconds_t(keyDelayMs * 1000))
                    }
                    let after = viewState()
                    if maxChunkKeys == 0 && after == before && before.markedLength > 0
                        && pendingKeysInChunk >= 50
                    {
                        // Raw-burst stress mode fallback when buffer refuses key.
                        if !settleCandidates(
                            deadline: deadline, sawWindow: &sawWindow, firstPage: &firstPage,
                            captureFirstPage: firstPage.isEmpty,
                            mutationsMs: &settleMutationsMs)
                        {
                            error = "timed out after \(recordTimeoutMs) ms before chunk commit"
                            break typing
                        }
                        if !acceptComposition(
                            maxPresses: maxPresses, deadline: deadline,
                            presses: &presses, error: &error)
                        {
                            break typing
                        }
                        chunkCommits += 1
                        pendingKeysInChunk = 0

                        if Date() > deadline {
                            error = "timed out after \(recordTimeoutMs) ms while re-posting key"
                            break typing
                        }
                        let freshBefore = viewState()
                        post(code)
                        waitStateChange(
                            since: freshBefore, timeoutMs: keyWaitCapMs, deadline: deadline)
                        if keyDelayMs > 0 { usleep(useconds_t(keyDelayMs * 1000)) }
                        pendingKeysInChunk = 1
                    } else {
                        pendingKeysInChunk += 1
                    }
                }

                // Wait for candidate panel and cloud candidates to settle.
                if !settleCandidates(
                    deadline: deadline, sawWindow: &sawWindow, firstPage: &firstPage,
                    captureFirstPage: firstPage.isEmpty,
                    mutationsMs: &settleMutationsMs)
                {
                    error = "timed out after \(recordTimeoutMs) ms before candidates"
                    break typing
                }

                // Fail fast if a cold/broken IME dropped keys straight into raw text
                // without ever entering marked composition.
                let preCommit = viewState()
                if preCommit.markedLength == 0 && !chunk.isEmpty {
                    error = "no marked text before commit on chunk \(chunkIdx)"
                    break typing
                }

                if !acceptComposition(
                    maxPresses: maxPresses, deadline: deadline,
                    presses: &presses, error: &error)
                {
                    break typing
                }
                if chunkIdx + 1 < chunks.count {
                    chunkCommits += 1
                }
            }
        }

        let beforeEscape = viewState()
        post(CGKeyCode(0x35))
        if panelHasAxText {
            waitStateChange(since: beforeEscape, timeoutMs: 200, deadline: deadline)
        } else {
            waitPanelGone(since: beforeEscape, timeoutMs: 200, deadline: deadline)
        }

        var committed = viewString()
        if let range = markedRange() {
            let text = committed as NSString
            committed =
                text.substring(to: range.location)
                + text.substring(from: range.location + range.length)
        }
        var result: [String: Any] = [
            "record": row.index,
            "engine": engine,
            "committed": committed,
            "first_page": firstPage,
            "wall_ms": Int(Date().timeIntervalSince(start) * 1000),
            "candidate_window": sawWindow,
            "space_presses": presses,
            "chunk_commits": chunkCommits,
            "chunks": chunks.count,
            "chunk_boundaries": chunkLengths,
            "settle_mutations_ms": settleMutationsMs,
        ]
        if let error {
            result["failed"] = true
            result["error"] = error
        }
        return result
    }

    private func settleCandidates(
        deadline: Date,
        sawWindow: inout Bool,
        firstPage: inout [String],
        captureFirstPage: Bool,
        mutationsMs: inout [Int]
    ) -> Bool {
        refreshWatchPids()
        let remaining = Int(deadline.timeIntervalSinceNow * 1000)
        if remaining <= 0 { return false }
        let budget = min(remaining, max(1800, cloudWaitMs + 900))
        if panelHasAxText {
            var localMutations: [Int] = []
            if let page = waitForCandidates(
                timeoutMs: budget, minWaitMs: cloudWaitMs, mutationsMs: &localMutations)
            {
                sawWindow = true
                if captureFirstPage && firstPage.isEmpty {
                    firstPage = page
                    mutationsMs = localMutations
                }
            } else if CandidateWindow.present(watchPids: watchPids, near: clientBounds) {
                sawWindow = true
            }
        } else {
            if waitForPanel(timeoutMs: budget, minWaitMs: cloudWaitMs) {
                sawWindow = true
            }
        }
        return true
    }

    private func acceptComposition(
        maxPresses: Int,
        deadline: Date,
        presses: inout Int,
        error: inout String?
    ) -> Bool {
        var lastState: ViewState?
        var localPresses = 0
        while presses < maxPresses {
            if localPresses > 0, let previous = lastState {
                waitStateChange(since: previous, timeoutMs: 500, deadline: deadline)
                if keyDelayMs > 0 { usleep(useconds_t(keyDelayMs * 1000)) }
            }
            let state = viewState()
            guard state.markedLength > 0 else { return true }
            if Date() > deadline {
                error = "timed out after \(recordTimeoutMs) ms while accepting"
                return false
            }
            lastState = state
            post(CGKeyCode(0x31))  // space
            presses += 1
            localPresses += 1
        }
        if let previous = lastState {
            waitStateChange(since: previous, timeoutMs: 500, deadline: deadline)
        }
        if viewState().markedLength > 0 {
            error = "exceeded \(maxPresses) space presses while accepting"
            return false
        }
        return true
    }

    private func waitForCandidates(
        timeoutMs: Int, minWaitMs: Int, mutationsMs: inout [Int]
    ) -> [String]? {
        let start = Date()
        let deadline = start.addingTimeInterval(Double(timeoutMs) / 1000)
        let minDeadline = start.addingTimeInterval(Double(minWaitMs) / 1000)
        var last: [String]?
        var stable = 0
        while Date() < deadline {
            if let raw = CandidateWindow.read(watchPids: watchPids) {
                let page = CandidateWindow.normalize(raw)
                if !page.isEmpty {
                    if page != last {
                        if last != nil {
                            mutationsMs.append(Int(Date().timeIntervalSince(start) * 1000))
                        }
                        last = page
                        stable = 0
                    } else {
                        stable += 1
                    }
                    if stable >= 3 && Date() >= minDeadline { return page }
                } else {
                    last = nil
                    stable = 0
                }
            } else {
                last = nil
                stable = 0
            }
            usleep(30_000)
        }
        return last
    }

    private func waitForPanel(timeoutMs: Int, minWaitMs: Int) -> Bool {
        let deadline = Date().addingTimeInterval(Double(timeoutMs) / 1000)
        var seen = 0
        var firstSeenAt: Date?
        while Date() < deadline {
            if CandidateWindow.present(watchPids: watchPids, near: clientBounds) {
                seen += 1
                if firstSeenAt == nil { firstSeenAt = Date() }
                if seen >= 2,
                    let appeared = firstSeenAt,
                    Date() >= appeared.addingTimeInterval(Double(minWaitMs) / 1000)
                {
                    return true
                }
            } else {
                seen = 0
                firstSeenAt = nil
            }
            usleep(30_000)
        }
        return CandidateWindow.present(watchPids: watchPids, near: clientBounds)
    }

    private func waitPanelGone(since before: ViewState, timeoutMs: Int, deadline: Date) {
        let cap = Date().addingTimeInterval(Double(timeoutMs) / 1000)
        let end = min(cap, deadline)
        while Date() < end {
            if viewState() != before { return }
            if !CandidateWindow.present(watchPids: watchPids, near: clientBounds) { return }
            usleep(5_000)
        }
    }

    private func refreshWatchPids() {
        for app in NSWorkspace.shared.runningApplications {
            guard let bundleID = app.bundleIdentifier?.lowercased() else { continue }
            if bundleHints.contains(where: { bundleID.contains($0.lowercased()) }) {
                watchPids.insert(app.processIdentifier)
            }
        }
    }

    private func post(_ code: CGKeyCode) {
        for keyDown in [true, false] {
            let event = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: keyDown)
            event?.post(tap: .cghidEventTap)
        }
    }

    private struct ViewState: Equatable {
        var text: String
        var markedLocation: Int
        var markedLength: Int
    }

    private func viewState() -> ViewState {
        let view = textView
        return DispatchQueue.main.sync {
            let marked = view.markedRange()
            return ViewState(
                text: view.string,
                markedLocation: marked.location == NSNotFound ? -1 : marked.location,
                markedLength: marked.location == NSNotFound ? 0 : marked.length)
        }
    }

    private func waitStateChange(since before: ViewState, timeoutMs: Int, deadline: Date) {
        let cap = Date().addingTimeInterval(Double(timeoutMs) / 1000)
        let end = min(cap, deadline)
        while Date() < end {
            if viewState() != before { return }
            usleep(5_000)
        }
    }

    private func clearView() {
        let view = textView
        DispatchQueue.main.sync {
            view.unmarkText()
            view.string = ""
        }
        let deadline = Date().addingTimeInterval(0.5)
        while Date() < deadline {
            let state = viewState()
            if state.text.isEmpty, state.markedLength == 0 { return }
            usleep(10_000)
        }
    }

    private func viewString() -> String {
        let view = textView
        return DispatchQueue.main.sync { view.string }
    }

    private func markedRange() -> NSRange? {
        let view = textView
        return DispatchQueue.main.sync {
            let range = view.markedRange()
            return range.location == NSNotFound ? nil : range
        }
    }

    private func write(_ fields: [String: Any]) {
        var data = try! JSONSerialization.data(withJSONObject: fields)
        data.append(0x0A)
        out.write(data)
    }
}

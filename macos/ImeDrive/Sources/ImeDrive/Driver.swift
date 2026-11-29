import Cocoa
import Foundation

/// The record loop: type each eval record's keystrokes into the text view the
/// process owns, accept the default candidate until the composition is
/// consumed, and append one JSON line per record to the results file.
///
/// The run is resumable: an existing results file is opened for append and
/// every record already in it is skipped, so an interrupted run is continued
/// by repeating the same command.
final class Driver {
    /// One line of the eval set: the keystrokes are all the driver needs.
    struct EvalRow {
        let index: Int
        let pinyin: String
    }

    /// ANSI virtual key codes for the characters an eval record can hold
    /// (letters, digits, the apostrophe some sets use as a syllable break).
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
    /// The client window's bounds in window-server coordinates, for
    /// presence detection of panels without accessibility text.
    private let clientBounds: CGRect
    private let eventSource = CGEventSource(stateID: .hidSystemState)
    /// Cap on how long a single keystroke's settle wait can run; the wait
    /// ends as soon as the view state changes.
    private let keyWaitCapMs: Int
    /// Per-record wall budget; exceeding it writes a failure line.
    private let recordTimeoutMs: Int
    /// Minimum wait (ms) for cloud candidates to settle before accepting.
    private let cloudWaitMs: Int
    /// Whether the engine's candidate panel exposes candidates through the
    /// accessibility tree. When false the panel is read through the window
    /// server instead: its presence near the client window is the signal.
    private let panelHasAxText: Bool

    private let out: FileHandle
    private let done: Set<Int>
    /// "dev", "test" or "all" — which keyed split this run types.
    private let slice: String
    /// The dev share, matching ``mlime eval rime``'s --dev-share 0.0905.
    private static let devShare = 0.0905

    init(
        engine: String, evalSet: URL, out outURL: URL, textView: NSTextView,
        watchPids: Set<pid_t>, bundleHints: [String], sourceID: String,
        clientBounds: CGRect, keyWaitCapMs: Int, recordTimeoutMs: Int,
        cloudWaitMs: Int, slice: String, panelHasAxText: Bool
    ) throws {
        self.engine = engine
        self.textView = textView
        self.watchPids = watchPids
        self.bundleHints = bundleHints
        self.sourceID = sourceID
        self.clientBounds = clientBounds
        self.keyWaitCapMs = keyWaitCapMs
        self.recordTimeoutMs = recordTimeoutMs
        self.cloudWaitMs = cloudWaitMs
        self.slice = slice
        self.panelHasAxText = panelHasAxText

        var rows: [EvalRow] = []
        var index = 0
        for line in try String(contentsOf: evalSet, encoding: .utf8).split(
            whereSeparator: \.isNewline)
        {
            // As the Rust and Python readers do: whitespace-only lines are
            // skipped, and a record's index is its position among the rest.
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
            // Same split as Rust's Slice::holds and Python's slice_indices:
            // development data iff digest / u64::MAX < dev_share, in f64.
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
            // A kill between the two halves of a line write — or mid-codepoint
            // — leaves a torn tail. Resume past it: keep only complete lines
            // and truncate the file back to them, so the tail's record is
            // retyped instead of appended onto a broken line.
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
        // The results file is the journal: never truncate it — a line
        // already written is a record already done.
        if !FileManager.default.fileExists(atPath: outURL.path) {
            FileManager.default.createFile(atPath: outURL.path, contents: nil)
        }
        out = try FileHandle(forWritingTo: outURL)
        out.seekToEndOfFile()
    }

    private let rows: [EvalRow]

    /// JSON-serializable meta line, written once at the top of a fresh file.
    func writeMeta() {
        let meta: [String: Any] = [
            "type": "meta",
            "engine": engine,
            "slice": slice,
            "cloud_wait_ms": cloudWaitMs,
            "input_source_id": sourceID,
            "macos": ProcessInfo.processInfo.operatingSystemVersionString,
            "started": ISO8601DateFormatter().string(from: Date()),
            "pid": Int(ProcessInfo.processInfo.processIdentifier),
            "engine_state": EngineState.snapshot(engine: engine),
        ]
        if out.offsetInFile == 0 {
            write(meta)
        }
    }

    /// Type every record that is not already in the results file.
    func run(limit: Int?) {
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

    /// Type one record and return its JSON line fields. Every wait is a
    /// bounded poll on the view state or the candidate window — a record
    /// costs what the engine needs and no more. Exceeding the per-record
    /// budget writes a failure line instead of hanging.
    private func typeOne(_ row: EvalRow) -> [String: Any] {
        let start = Date()
        let deadline = start.addingTimeInterval(Double(recordTimeoutMs) / 1000)
        clearView()
        var sawWindow = false
        var firstPage: [String] = []
        var presses = 0
        var chunkCommits = 0
        var pendingKeysInChunk = 0
        let maxPresses = row.pinyin.count + 16
        var error: String?

        typing: do {
            for char in row.pinyin {
                guard let code = Self.keycodes[char] else {
                    // A keystroke the driver cannot produce is a failed
                    // record, not a clean line the scorer reads as an
                    // engine error.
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
                let after = viewState()
                if after == before && before.markedLength > 0 && pendingKeysInChunk >= 50 {
                    // The engine's composition buffer refused the keystroke
                    // (Sogou and Baidu cap at 64 bytes; threshold 50 gives
                    // headroom for slightly shorter caps without tripping on
                    // ordinary keys). Capture the first page if not yet seen,
                    // commit the full chunk with Space, then re-post this key.
                    if !settleCandidates(
                        deadline: deadline, sawWindow: &sawWindow, firstPage: &firstPage,
                        captureFirstPage: firstPage.isEmpty)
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
                    pendingKeysInChunk = 1
                } else {
                    pendingKeysInChunk += 1
                }
            }

            // Wait cleanly for the candidate window (and cloud candidates) to
            // settle before entering the Space accept loop.
            if !settleCandidates(
                deadline: deadline, sawWindow: &sawWindow, firstPage: &firstPage,
                captureFirstPage: firstPage.isEmpty)
            {
                error = "timed out after \(recordTimeoutMs) ms before candidates"
                break typing
            }

            // Accept the first candidate until nothing is composing. A user
            // gets the same by pressing space.
            _ = acceptComposition(
                maxPresses: maxPresses, deadline: deadline,
                presses: &presses, error: &error)
        }

        // Escape drops any remainder and dismisses the panel; the view may
        // not change when nothing was pending, so for a panel without
        // accessibility text the wait ends on the panel leaving the window
        // server instead of running the cap.
        let beforeEscape = viewState()
        post(CGKeyCode(0x35))
        if panelHasAxText {
            waitStateChange(since: beforeEscape, timeoutMs: 200, deadline: deadline)
        } else {
            waitPanelGone(since: beforeEscape, timeoutMs: 200, deadline: deadline)
        }

        var committed = viewString()
        if let range = markedRange() {
            // Composition left over: keep only what was committed.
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
        ]
        if let error {
            result["failed"] = true
            result["error"] = error
        }
        return result
    }

    /// Wait for the candidate panel (and any cloud candidates) to settle,
    /// updating `sawWindow` and capturing `firstPage` when requested.
    /// Returns false if the record deadline has already expired.
    private func settleCandidates(
        deadline: Date,
        sawWindow: inout Bool,
        firstPage: inout [String],
        captureFirstPage: Bool
    ) -> Bool {
        // The engine's process may only have spawned once typing began
        // (SCIM starts lazily), so refresh the watch set before polling.
        refreshWatchPids()
        let remaining = Int(deadline.timeIntervalSinceNow * 1000)
        if remaining <= 0 { return false }
        // At least 1800 ms, or cloudWaitMs + 900 ms headroom for cloud
        // responses to arrive and stabilize, clamped to the record budget.
        let budget = min(remaining, max(1800, cloudWaitMs + 900))
        if panelHasAxText {
            if let page = waitForCandidates(timeoutMs: budget, minWaitMs: cloudWaitMs) {
                sawWindow = true
                if captureFirstPage && firstPage.isEmpty {
                    firstPage = page
                }
            } else if CandidateWindow.present(watchPids: watchPids, near: clientBounds) {
                sawWindow = true
            }
        } else {
            // The panel exposes no accessibility text (Baidu draws it custom):
            // waiting for AX strings always burns the whole cap, so readiness
            // is the panel's window-server presence near the client window,
            // held for at least `cloudWaitMs` so cloud candidates can settle.
            if waitForPanel(timeoutMs: budget, minWaitMs: cloudWaitMs) {
                sawWindow = true
            }
        }
        return true
    }

    /// Accept the default candidate via Space until the composition is empty.
    /// After each Space press, wait for the view state to change before
    /// re-checking `markedLength` so follow-up commits do not race ahead.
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

    /// Poll every 30 ms until the candidate window's normalized strings stop
    /// changing for 3 consecutive polls and `minWaitMs` has elapsed (giving
    /// cloud candidates time to arrive and mutate the panel), or until
    /// `timeoutMs` is reached.
    private func waitForCandidates(timeoutMs: Int, minWaitMs: Int) -> [String]? {
        let start = Date()
        let deadline = start.addingTimeInterval(Double(timeoutMs) / 1000)
        let minDeadline = start.addingTimeInterval(Double(minWaitMs) / 1000)
        var last: [String]?
        var stable = 0
        while Date() < deadline {
            if let raw = CandidateWindow.read(watchPids: watchPids) {
                let page = CandidateWindow.normalize(raw)
                if !page.isEmpty {
                    stable = page == last ? stable + 1 : 0
                    last = page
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

    /// Poll until the candidate panel is on screen near the client window —
    /// the readiness signal for an engine whose panel has no accessibility
    /// text. Once the panel appears, wait at least `minWaitMs` before
    /// returning so cloud candidates can settle prior to pressing Space.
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

    /// The escape settle for a panel without accessibility text: the view
    /// state changing or the panel leaving the window server both mean the
    /// engine is done with the record.
    private func waitPanelGone(since before: ViewState, timeoutMs: Int, deadline: Date) {
        let cap = Date().addingTimeInterval(Double(timeoutMs) / 1000)
        let end = min(cap, deadline)
        while Date() < end {
            if viewState() != before { return }
            if !CandidateWindow.present(watchPids: watchPids, near: clientBounds) { return }
            usleep(5_000)
        }
    }

    /// Re-scan for engine processes; input-method helpers start lazily.
    private func refreshWatchPids() {
        for app in NSWorkspace.shared.runningApplications {
            guard let bundleID = app.bundleIdentifier?.lowercased() else { continue }
            if bundleHints.contains(where: { bundleID.contains($0.lowercased()) }) {
                watchPids.insert(app.processIdentifier)
            }
        }
    }

    /// Post a key down+up pair. No pacing: the bounded state poll after
    /// each call is the readiness signal.
    private func post(_ code: CGKeyCode) {
        for keyDown in [true, false] {
            let event = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: keyDown)
            event?.post(tap: .cghidEventTap)
        }
    }

    /// What the polling waits compare against: the view's text and the marked
    /// (composing) range. Checking text content as well as the marked range
    /// catches in-place replacements whose character count does not change.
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

    /// Poll the view state until it differs from `before` or the timeout —
    /// the bounded wait that replaced the fixed keystroke delay.
    private func waitStateChange(since before: ViewState, timeoutMs: Int, deadline: Date) {
        let cap = Date().addingTimeInterval(Double(timeoutMs) / 1000)
        let end = min(cap, deadline)
        while Date() < end {
            if viewState() != before { return }
            usleep(5_000)
        }
    }

    /// Clear the text view for the next record, on the main thread, then
    /// wait briefly for the clear to take effect.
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

    /// One call per line: a kill can still tear the write, but never
    /// between the record and its newline.
    private func write(_ fields: [String: Any]) {
        var data = try! JSONSerialization.data(withJSONObject: fields)
        data.append(0x0A)
        out.write(data)
    }
}

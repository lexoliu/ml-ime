import Cmlime
import Foundation
import os

struct ImeAction {
    let handled: Bool
    let englishMode: Bool
    let runtimeStatus: UInt8
    let highlighted: Int
    let commitText: String?
    let markedText: String?
    let candidates: [String]
}

private final class SessionBox {
    let runtime: OpaquePointer
    let id: UInt64

    init(runtime: OpaquePointer, id: UInt64) {
        self.runtime = runtime
        self.id = id
    }

    deinit {
        mlime_session_destroy(runtime, id)
    }
}

/// Thin Swift wrapper around the Rust `ime-ffi` runtime handle.
///
/// Holds no decoding logic; maps weak client references to Rust session IDs and
/// bridges `MlImeResponse` values safely back into Swift strings.
@MainActor
final class RuntimeBridge {
    private static let logger = Logger(subsystem: "cool.lexo.inputmethod.MlIme", category: "bridge")

    private var runtime: OpaquePointer?
    private let sessions = NSMapTable<AnyObject, SessionBox>.weakToStrongObjects()
    private let fallbackKey = NSObject()

    func start(modelDir: URL, arcsPath: URL?) {
        let modelPath = modelDir.path
        let arcsString = arcsPath?.path
        let ptr: OpaquePointer? = modelPath.withCString { cModel in
            if let arcsString {
                return arcsString.withCString { cArcs in
                    mlime_runtime_start(cModel, cArcs)
                }
            }
            return mlime_runtime_start(cModel, nil)
        }
        if ptr == nil {
            Self.logger.error("mlime_runtime_start returned null for \(modelPath, privacy: .public)")
        } else {
            Self.logger.info("started background Core ML load from \(modelPath, privacy: .public)")
        }
        runtime = ptr
    }

    var status: UInt8 {
        guard let runtime else { return UInt8(MLIME_STATUS_FAILED.rawValue) }
        return mlime_runtime_status(runtime)
    }

    var lastError: String? {
        guard let runtime, let raw = mlime_runtime_error(runtime) else { return nil }
        defer { mlime_string_free(raw) }
        return String(cString: raw)
    }

    func sessionID(for client: AnyObject?) -> UInt64 {
        guard let runtime else { return 0 }
        let key: AnyObject = client ?? fallbackKey
        if let existing = sessions.object(forKey: key) {
            return existing.id
        }
        let id = mlime_session_create(runtime)
        sessions.setObject(SessionBox(runtime: runtime, id: id), forKey: key)
        return id
    }

    func setSurroundingContext(_ text: String?, for client: AnyObject?) {
        guard let runtime else { return }
        let id = sessionID(for: client)
        if let text, !text.isEmpty {
            text.withCString { cText in
                mlime_session_set_context(runtime, id, cText)
            }
        } else {
            mlime_session_set_context(runtime, id, nil)
        }
    }

    func handle(_ event: MlImeEvent, for client: AnyObject?) -> ImeAction {
        guard let runtime else {
            return ImeAction(
                handled: false,
                englishMode: false,
                runtimeStatus: UInt8(MLIME_STATUS_FAILED.rawValue),
                highlighted: 0,
                commitText: nil,
                markedText: nil,
                candidates: []
            )
        }
        let id = sessionID(for: client)
        guard let raw = mlime_session_handle(runtime, id, event) else {
            return ImeAction(
                handled: false,
                englishMode: false,
                runtimeStatus: status,
                highlighted: 0,
                commitText: nil,
                markedText: nil,
                candidates: []
            )
        }
        defer { mlime_response_free(raw) }

        let resp = raw.pointee
        let commitText = resp.commit_text.map { String(cString: $0) }
        let markedText = resp.marked_text.map { String(cString: $0) }
        var candidates: [String] = []
        if let ptr = resp.candidates, resp.candidate_count > 0 {
            candidates.reserveCapacity(resp.candidate_count)
            for i in 0..<resp.candidate_count {
                if let item = ptr[i] {
                    candidates.append(String(cString: item))
                }
            }
        }
        return ImeAction(
            handled: resp.handled,
            englishMode: resp.english_mode,
            runtimeStatus: resp.runtime_status,
            highlighted: Int(resp.highlighted),
            commitText: commitText,
            markedText: markedText,
            candidates: candidates
        )
    }

    deinit {
        // Sessions drop before or with the runtime; clean up the handle on exit.
    }
}

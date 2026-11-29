import Cmlime
import Cocoa
import InputMethodKit
import os

/// Thin InputMethodKit controller forwarding events to Rust (`ime-ffi`) and
/// rendering the returned marked text, commits, and candidate panel.
///
/// Holds no decoding state; per-client sessions live in `RuntimeBridge` keyed
/// by weak client references (`notes/inputmethodkit.md`).
@objc(MlImeController)
final class MlImeController: IMKInputController {
    private static let logger = Logger(subsystem: "cool.lexo.inputmethod.MlIme", category: "controller")
    /// Characters of preceding context to request (`DEFAULT_CONTEXT_TOKENS - 2`).
    private static let contextWindow = 62

    /// Shared runtime and reused candidate panel initialized by `main.swift`.
    @MainActor static var runtime: RuntimeBridge?
    @MainActor static var panel: CandidatePanel?

    /// Tracks whether a bare Shift press is in progress (no other key pressed).
    @MainActor private var bareShiftPending = false

    /// Last valid non-zero caret anchor rect for fallback when a host returns `.zero`.
    @MainActor private var lastValidAnchor: NSRect?

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue | NSEvent.EventTypeMask.flagsChanged.rawValue)
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        nonisolated(unsafe) let me = self
        nonisolated(unsafe) let client: Any? = sender
        MainActor.assumeIsolated {
            me.bareShiftPending = false
            me.refreshContext(from: client)
        }
    }

    override func deactivateServer(_ sender: Any!) {
        nonisolated(unsafe) let me = self
        nonisolated(unsafe) let client: Any? = sender
        MainActor.assumeIsolated {
            me.bareShiftPending = false
            if let bridge = Self.runtime {
                let action = bridge.handle(
                    MlImeEvent(kind: UInt8(MLIME_EVENT_DEACTIVATE.rawValue), value: 0, delta: 0),
                    for: client as AnyObject?
                )
                me.apply(action, to: client)
            }
            Self.panel?.hide()
        }
        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        nonisolated(unsafe) let me = self
        nonisolated(unsafe) let client: Any? = sender
        MainActor.assumeIsolated {
            guard let bridge = Self.runtime else { return }
            let action = bridge.handle(
                MlImeEvent(kind: UInt8(MLIME_EVENT_DEACTIVATE.rawValue), value: 0, delta: 0),
                for: client as AnyObject?
            )
            me.apply(action, to: client)
        }
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event else { return false }
        nonisolated(unsafe) let me = self
        nonisolated(unsafe) let keyEvent = event
        nonisolated(unsafe) let client: Any? = sender
        return MainActor.assumeIsolated {
            guard let bridge = Self.runtime else { return false }

            if keyEvent.type == .flagsChanged {
                return me.handleFlagsChanged(keyEvent, bridge: bridge, sender: client)
            }

            guard keyEvent.type == .keyDown else {
                return false
            }

            // Any keyDown cancels a pending bare Shift toggle.
            me.bareShiftPending = false

            // Pass through shortcuts involving Command, Control, or Option.
            let modifiers = keyEvent.modifierFlags.intersection(.deviceIndependentFlagsMask)
            if !modifiers.intersection([.command, .control, .option]).isEmpty {
                return false
            }

            guard let imeEvent = me.translateKeyDown(keyEvent, shiftHeld: modifiers.contains(.shift)) else {
                return false
            }

            // Refresh surrounding text from the host only when starting a fresh
            // composition so marked ASCII pinyin is never mistaken for context.
            if imeEvent.kind == UInt8(MLIME_EVENT_LETTER.rawValue),
               !me.hasMarkedText(client) {
                me.refreshContext(from: client)
            }

            let action = bridge.handle(imeEvent, for: client as AnyObject?)
            if action.handled {
                me.apply(action, to: client)
            }
            return action.handled
        }
    }

    @MainActor
    private func handleFlagsChanged(
        _ event: NSEvent,
        bridge: RuntimeBridge,
        sender: Any?
    ) -> Bool {
        let keyCode = event.keyCode
        let isShiftKey = keyCode == 56 || keyCode == 60
        let modifiers = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let otherModifiers = modifiers.subtracting([.shift, .capsLock, .numericPad, .function])

        if !isShiftKey || !otherModifiers.isEmpty {
            bareShiftPending = false
            return false
        }

        if modifiers.contains(.shift) {
            bareShiftPending = true
            return false
        }

        guard bareShiftPending else { return false }
        bareShiftPending = false

        let action = bridge.handle(
            MlImeEvent(kind: UInt8(MLIME_EVENT_TOGGLE_ENGLISH.rawValue), value: 0, delta: 0),
            for: sender as AnyObject?
        )
        if action.handled {
            apply(action, to: sender)
        }
        return false
    }

    private func translateKeyDown(_ event: NSEvent, shiftHeld: Bool) -> MlImeEvent? {
        switch event.keyCode {
        case 51:  // Backspace
            return MlImeEvent(kind: UInt8(MLIME_EVENT_BACKSPACE.rawValue), value: 0, delta: 0)
        case 53:  // Escape
            return MlImeEvent(kind: UInt8(MLIME_EVENT_ESCAPE.rawValue), value: 0, delta: 0)
        case 49:  // Space
            return MlImeEvent(kind: UInt8(MLIME_EVENT_SPACE.rawValue), value: 0, delta: 0)
        case 36, 76:  // Return / keypad Enter
            return MlImeEvent(kind: UInt8(MLIME_EVENT_ENTER.rawValue), value: 0, delta: 0)
        case 123, 126:  // Left / Up arrow
            return MlImeEvent(kind: UInt8(MLIME_EVENT_MOVE_SELECTION.rawValue), value: 0, delta: -1)
        case 124, 125:  // Right / Down arrow
            return MlImeEvent(kind: UInt8(MLIME_EVENT_MOVE_SELECTION.rawValue), value: 0, delta: 1)
        default:
            break
        }

        guard let chars = event.characters, chars.count == 1, let scalar = chars.unicodeScalars.first, scalar.isASCII else {
            return nil
        }
        let byte = UInt8(scalar.value)

        // Unshifted lowercase letters enter the pinyin composition.
        if !shiftHeld && byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "z") {
            return MlImeEvent(kind: UInt8(MLIME_EVENT_LETTER.rawValue), value: byte, delta: 0)
        }
        // Digits 1..=8 select candidates when composing (pass through when idle).
        if !shiftHeld && byte >= UInt8(ascii: "1") && byte <= UInt8(ascii: "8") {
            return MlImeEvent(
                kind: UInt8(MLIME_EVENT_DIGIT.rawValue),
                value: byte - UInt8(ascii: "0"),
                delta: 0
            )
        }
        // Apostrophe separates syllables while composing, or acts as Chinese quote when idle.
        if byte == UInt8(ascii: "'") {
            return MlImeEvent(kind: UInt8(MLIME_EVENT_APOSTROPHE.rawValue), value: byte, delta: 0)
        }
        // Standard Chinese punctuation set (handled in Chinese mode by Rust).
        switch byte {
        case UInt8(ascii: ","), UInt8(ascii: "."), UInt8(ascii: "?"), UInt8(ascii: "!"),
             UInt8(ascii: ";"), UInt8(ascii: ":"), UInt8(ascii: "("), UInt8(ascii: ")"),
             UInt8(ascii: "<"), UInt8(ascii: ">"), UInt8(ascii: "\\"), UInt8(ascii: "^"),
             UInt8(ascii: "\""):
            return MlImeEvent(kind: UInt8(MLIME_EVENT_PUNCTUATION.rawValue), value: byte, delta: 0)
        default:
            return nil
        }
    }

    @MainActor
    private func hasMarkedText(_ sender: Any?) -> Bool {
        guard let client = sender as? IMKTextInput else { return false }
        let marked = client.markedRange()
        return marked.location != NSNotFound && marked.length > 0
    }

    /// Read up to `contextWindow` characters preceding the caret without trusting `client.length()`.
    @MainActor
    private func refreshContext(from sender: Any?) {
        guard let bridge = Self.runtime else { return }
        guard let client = sender as? IMKTextInput else {
            bridge.setSurroundingContext(nil, for: sender as AnyObject?)
            return
        }
        let selected = client.selectedRange()
        guard selected.location != NSNotFound, selected.location > 0 else {
            bridge.setSurroundingContext(nil, for: sender as AnyObject?)
            return
        }
        let length = min(Self.contextWindow, selected.location)
        let range = NSRange(location: selected.location - length, length: length)
        let text = client.attributedSubstring(from: range)?.string
        bridge.setSurroundingContext(text, for: sender as AnyObject?)
    }

    /// Resolve a reliable screen-space caret rectangle from *client*.
    ///
    /// Queries `attributes(forCharacterIndex:lineHeightRectangle:)` first (the
    /// IMK method supported by Ghostty, Safari, and standard AppKit views),
    /// then falls back to `firstRect(forCharacterRange:actualRange:)` at the
    /// marked, selected, and zero ranges. Hosts that still report `.zero`
    /// reuse the last valid anchor or fall back near the cursor so the panel
    /// never jumps to screen origin `(0, 0)` behind the Dock (#367).
    @MainActor
    private func caretAnchorRect(for client: IMKTextInput) -> NSRect {
        func isUsable(_ rect: NSRect) -> Bool {
            guard rect.origin.x.isFinite, rect.origin.y.isFinite,
                  rect.size.width.isFinite, rect.size.height.isFinite
            else { return false }
            if rect.origin == .zero && rect.size == .zero {
                return false
            }
            // Reject degenerate (0, 0, w, h) with tiny or zero height that
            // some hosts emit when the field is unfocused or unmeasured.
            if rect.origin.x == 0 && rect.origin.y == 0 && rect.size.height <= 1 {
                return false
            }
            return NSScreen.screens.contains { $0.frame.insetBy(dx: -8, dy: -8).contains(rect.origin) }
        }

        let marked = client.markedRange()
        let selected = client.selectedRange()
        let primaryIndex = marked.location != NSNotFound
            ? marked.location
            : (selected.location != NSNotFound ? selected.location : 0)

        for idx in [primaryIndex, 0] {
            var lineRect = NSRect.zero
            _ = client.attributes(forCharacterIndex: idx, lineHeightRectangle: &lineRect)
            if isUsable(lineRect) {
                lastValidAnchor = lineRect
                return lineRect
            }
        }

        var ranges: [NSRange] = []
        if marked.location != NSNotFound {
            ranges.append(NSRange(location: marked.location, length: 0))
        }
        if selected.location != NSNotFound {
            ranges.append(NSRange(location: selected.location, length: 0))
        }
        ranges.append(NSRange(location: 0, length: 0))

        for range in ranges {
            let rect = client.firstRect(forCharacterRange: range, actualRange: nil)
            if isUsable(rect) {
                lastValidAnchor = rect
                return rect
            }
        }

        if let saved = lastValidAnchor {
            return saved
        }
        let mouse = NSEvent.mouseLocation
        return NSRect(x: mouse.x, y: mouse.y, width: 1, height: 18)
    }

    @MainActor
    private func apply(_ action: ImeAction, to sender: Any?) {
        guard let client = sender as? IMKTextInput else {
            Self.panel?.hide()
            return
        }

        let notFound = NSRange(location: NSNotFound, length: NSNotFound)

        if let commit = action.commitText, !commit.isEmpty {
            client.insertText(commit, replacementRange: notFound)
        }

        if let marked = action.markedText, !marked.isEmpty {
            let styled = NSAttributedString(
                string: marked,
                attributes: [
                    .underlineStyle: NSUnderlineStyle.single.rawValue,
                ]
            )
            let caret = NSRange(location: marked.utf16.count, length: 0)
            client.setMarkedText(styled, selectionRange: caret, replacementRange: notFound)

            let anchor = caretAnchorRect(for: client)

            let weakClient = sender as AnyObject?
            Self.panel?.update(
                markedText: marked,
                candidates: action.candidates,
                highlighted: action.highlighted,
                anchor: anchor
            ) { [weak self, weak weakClient] index in
                guard let self, let bridge = Self.runtime else { return }
                let clickAction = bridge.handle(
                    MlImeEvent(
                        kind: UInt8(MLIME_EVENT_COMMIT_CANDIDATE.rawValue),
                        value: UInt8(index),
                        delta: 0
                    ),
                    for: weakClient
                )
                if clickAction.handled {
                    self.apply(clickAction, to: weakClient)
                }
            }
        } else {
            if action.commitText == nil, hasMarkedText(sender) {
                client.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: notFound)
            }
            Self.panel?.hide()
        }
    }
}

import Cocoa

/// Single reused borderless non-activating `NSPanel` displaying top-8 candidates.
@MainActor
final class CandidatePanel {
    private let panel: NSPanel
    private let container: NSVisualEffectView
    private let stack: NSStackView
    private let markedLabel: NSTextField
    private let candidateRow: NSStackView
    private var buttons: [NSButton] = []
    private var onSelect: (@MainActor (Int) -> Void)?

    init() {
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 320, height: 60),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.popUpMenuWindow)) + 1)
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true

        container = NSVisualEffectView()
        container.material = .popover
        container.blendingMode = .behindWindow
        container.state = .active
        container.wantsLayer = true
        container.layer?.cornerRadius = 8
        container.layer?.masksToBounds = true
        container.layer?.borderWidth = 0.5
        container.layer?.borderColor = NSColor.separatorColor.cgColor

        markedLabel = NSTextField(labelWithString: "")
        markedLabel.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        markedLabel.textColor = .secondaryLabelColor
        markedLabel.lineBreakMode = .byTruncatingHead

        candidateRow = NSStackView()
        candidateRow.orientation = .horizontal
        candidateRow.alignment = .centerY
        candidateRow.spacing = 6

        stack = NSStackView(views: [markedLabel, candidateRow])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 4
        stack.edgeInsets = NSEdgeInsets(top: 6, left: 10, bottom: 7, right: 10)
        stack.translatesAutoresizingMaskIntoConstraints = false

        container.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            stack.topAnchor.constraint(equalTo: container.topAnchor),
            stack.bottomAnchor.constraint(equalTo: container.bottomAnchor),
        ])

        panel.contentView = container
    }

    func update(
        markedText: String?,
        candidates: [String],
        highlighted: Int,
        anchor: NSRect,
        onSelect: @escaping @MainActor (Int) -> Void
    ) {
        self.onSelect = onSelect
        guard let markedText, !markedText.isEmpty else {
            hide()
            return
        }

        markedLabel.stringValue = markedText
        let screen = NSScreen.screens.first { $0.frame.contains(anchor.origin) } ?? NSScreen.main
        let visibleWidth = screen?.visibleFrame.width ?? 1440
        let maxWidth = min(640, visibleWidth * 0.65)
        let innerMaxWidth = max(maxWidth - 20, 120)
        markedLabel.preferredMaxLayoutWidth = innerMaxWidth

        candidateRow.orientation = .horizontal
        candidateRow.alignment = .centerY
        candidateRow.spacing = 6
        rebuildCandidates(candidates, highlighted: highlighted)

        stack.layoutSubtreeIfNeeded()
        var fit = stack.fittingSize
        if fit.width > maxWidth {
            candidateRow.orientation = .vertical
            candidateRow.alignment = .leading
            candidateRow.spacing = 2
            stack.layoutSubtreeIfNeeded()
            fit = stack.fittingSize
        }
        let size = NSSize(
            width: min(max(fit.width, 96), maxWidth),
            height: max(fit.height, 44)
        )
        let origin = placedOrigin(size: size, anchor: anchor)
        panel.setFrame(NSRect(origin: origin, size: size), display: true)
        if !panel.isVisible {
            panel.orderFront(nil)
        }
    }

    func hide() {
        onSelect = nil
        if panel.isVisible {
            panel.orderOut(nil)
        }
    }

    private func rebuildCandidates(_ candidates: [String], highlighted: Int) {
        for view in candidateRow.arrangedSubviews {
            candidateRow.removeArrangedSubview(view)
            view.removeFromSuperview()
        }
        buttons.removeAll(keepingCapacity: true)

        if candidates.isEmpty {
            let empty = NSTextField(labelWithString: "…")
            empty.font = NSFont.systemFont(ofSize: 15)
            empty.textColor = .tertiaryLabelColor
            candidateRow.addArrangedSubview(empty)
            return
        }

        for (index, text) in candidates.prefix(8).enumerated() {
            let button = NSButton(title: "", target: self, action: #selector(candidateClicked(_:)))
            button.tag = index
            button.isBordered = false
            button.wantsLayer = true
            button.layer?.cornerRadius = 5

            let isSelected = index == highlighted
            let title = NSMutableAttributedString(
                string: "\(index + 1) ",
                attributes: [
                    .font: NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .medium),
                    .foregroundColor: isSelected ? NSColor.selectedMenuItemTextColor : NSColor.secondaryLabelColor,
                ]
            )
            title.append(
                NSAttributedString(
                    string: text,
                    attributes: [
                        .font: NSFont.systemFont(ofSize: 15, weight: isSelected ? .medium : .regular),
                        .foregroundColor: isSelected ? NSColor.selectedMenuItemTextColor : NSColor.labelColor,
                    ]
                )
            )
            button.attributedTitle = title
            button.contentTintColor = isSelected ? .selectedMenuItemTextColor : .labelColor
            if isSelected {
                button.layer?.backgroundColor = NSColor.controlAccentColor.cgColor
            } else {
                button.layer?.backgroundColor = NSColor.clear.cgColor
            }

            let wrapper = NSView()
            wrapper.translatesAutoresizingMaskIntoConstraints = false
            wrapper.wantsLayer = true
            wrapper.layer?.cornerRadius = 5
            wrapper.layer?.backgroundColor = isSelected
                ? NSColor.controlAccentColor.cgColor
                : NSColor.clear.cgColor
            button.translatesAutoresizingMaskIntoConstraints = false
            wrapper.addSubview(button)
            NSLayoutConstraint.activate([
                button.leadingAnchor.constraint(equalTo: wrapper.leadingAnchor, constant: 6),
                button.trailingAnchor.constraint(equalTo: wrapper.trailingAnchor, constant: -6),
                button.topAnchor.constraint(equalTo: wrapper.topAnchor, constant: 2),
                button.bottomAnchor.constraint(equalTo: wrapper.bottomAnchor, constant: -2),
            ])

            candidateRow.addArrangedSubview(wrapper)
            buttons.append(button)
        }
    }

    @objc private func candidateClicked(_ sender: NSButton) {
        onSelect?(sender.tag)
    }

    private func placedOrigin(size: NSSize, anchor: NSRect) -> NSPoint {
        let gap: CGFloat = 4
        let screen = NSScreen.screens.first { $0.frame.contains(anchor.origin) } ?? NSScreen.main
        let bounds = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)

        var x = anchor.origin.x
        if x + size.width > bounds.maxX {
            x = bounds.maxX - size.width
        }
        if x < bounds.minX {
            x = bounds.minX
        }

        // Prefer directly below the caret; flip above if there is not enough space.
        var y = anchor.origin.y - size.height - gap
        if y < bounds.minY {
            y = anchor.maxY + gap
        }
        if y + size.height > bounds.maxY {
            y = bounds.maxY - size.height
        }
        if y < bounds.minY {
            y = bounds.minY
        }
        return NSPoint(x: x, y: y)
    }
}

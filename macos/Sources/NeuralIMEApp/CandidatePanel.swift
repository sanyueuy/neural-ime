import Cocoa
import NeuralIMECore

private final class PorcelainCardView: NSVisualEffectView {
    private let tintLayer = CALayer()
    var useDarkStyle: Bool = false {
        didSet { applyColors() }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.addSublayer(tintLayer)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        tintLayer.frame = bounds
        CATransaction.commit()
    }

    override func updateLayer() {
        super.updateLayer()
        applyColors()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        applyColors()
    }

    private func applyColors() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if useDarkStyle {
            tintLayer.backgroundColor = NSColor(calibratedRed: 0.14, green: 0.16, blue: 0.21, alpha: 0.88).cgColor
            layer?.borderWidth = 0.65
            layer?.borderColor = NSColor.white.withAlphaComponent(0.14).cgColor
        } else {
            tintLayer.backgroundColor = NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 0.985).cgColor
            layer?.borderWidth = 0.75
            layer?.borderColor = NSColor(srgbRed: 0.835, green: 0.859, blue: 0.816, alpha: 0.95).cgColor
        }
        CATransaction.commit()
    }
}

private final class CandidatePillView: NSView {
    let pageIndex: Int
    private let highlighted: Bool
    private let useDark: Bool
    private var hovered = false {
        didSet { updateBackground() }
    }
    private var trackingArea: NSTrackingArea?
    var onClick: ((Int) -> Void)?

    init(index: Int, text: String, isFull: Bool, highlighted: Bool, vertical: Bool, useDark: Bool) {
        self.pageIndex = index - 1
        self.highlighted = highlighted
        self.useDark = useDark
        super.init(frame: .zero)

        wantsLayer = true
        layer?.cornerRadius = 5.5
        layer?.cornerCurve = .continuous
        setContentHuggingPriority(.required, for: .horizontal)
        setContentCompressionResistancePriority(.required, for: .horizontal)

        let badge = NSTextField(labelWithString: "\(index)")
        badge.font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        if useDark {
            badge.textColor = highlighted ? NSColor.white.withAlphaComponent(0.85) : NSColor.tertiaryLabelColor
        } else {
            badge.textColor = highlighted
                ? NSColor(srgbRed: 0.408, green: 0.455, blue: 0.337, alpha: 1.0)
                : NSColor(srgbRed: 0.541, green: 0.580, blue: 0.486, alpha: 1.0)
        }
        badge.setContentHuggingPriority(.required, for: .horizontal)
        badge.setContentCompressionResistancePriority(.required, for: .horizontal)

        let hanzi = NSTextField(labelWithString: text)
        let fontName = highlighted ? "PingFangSC-Regular" : "PingFangSC-Light"
        if let pf = NSFont(name: fontName, size: 13.5) {
            hanzi.font = pf
        } else {
            hanzi.font = NSFont.systemFont(ofSize: 13.5, weight: highlighted ? .regular : .light)
        }
        if useDark {
            hanzi.textColor = highlighted ? .white : (isFull ? .labelColor : .secondaryLabelColor)
        } else {
            hanzi.textColor = highlighted
                ? NSColor(srgbRed: 0.184, green: 0.212, blue: 0.161, alpha: 1.0)
                : (isFull
                    ? NSColor(srgbRed: 0.263, green: 0.290, blue: 0.243, alpha: 1.0)
                    : NSColor(srgbRed: 0.345, green: 0.376, blue: 0.322, alpha: 1.0))
        }
        hanzi.setContentHuggingPriority(.required, for: .horizontal)
        hanzi.setContentCompressionResistancePriority(.required, for: .horizontal)

        let row = NSStackView(views: [badge, hanzi])
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 3.5
        row.translatesAutoresizingMaskIntoConstraints = false
        row.setContentHuggingPriority(.required, for: .horizontal)
        row.setContentCompressionResistancePriority(.required, for: .horizontal)

        if !isFull && !highlighted {
            let dot = NSView()
            dot.wantsLayer = true
            dot.layer?.cornerRadius = 1.5
            dot.layer?.backgroundColor = useDark
                ? NSColor.tertiaryLabelColor.withAlphaComponent(0.55).cgColor
                : NSColor(srgbRed: 0.698, green: 0.737, blue: 0.639, alpha: 0.85).cgColor
            dot.translatesAutoresizingMaskIntoConstraints = false
            NSLayoutConstraint.activate([
                dot.widthAnchor.constraint(equalToConstant: 3),
                dot.heightAnchor.constraint(equalToConstant: 3),
            ])
            row.addArrangedSubview(dot)
        }

        addSubview(row)
        NSLayoutConstraint.activate([
            row.topAnchor.constraint(equalTo: topAnchor, constant: vertical ? 3 : 2.5),
            row.bottomAnchor.constraint(equalTo: bottomAnchor, constant: vertical ? -3 : -2.5),
            row.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6.5),
            row.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6.5),
        ])
        updateBackground()
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        let ta = NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(ta)
        trackingArea = ta
    }

    override func mouseEntered(with event: NSEvent) {
        hovered = true
    }

    override func mouseExited(with event: NSEvent) {
        hovered = false
    }

    override func mouseDown(with event: NSEvent) {
        onClick?(pageIndex)
    }

    private func updateBackground() {
        if highlighted {
            if useDark {
                layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.88).cgColor
                layer?.borderWidth = 0.5
                layer?.borderColor = NSColor.white.withAlphaComponent(0.20).cgColor
            } else {
                layer?.backgroundColor = NSColor(srgbRed: 0.863, green: 0.890, blue: 0.808, alpha: 1.0).cgColor
                layer?.borderWidth = 0.6
                layer?.borderColor = NSColor(srgbRed: 0.725, green: 0.769, blue: 0.643, alpha: 0.90).cgColor
            }
        } else if hovered {
            if useDark {
                layer?.backgroundColor = NSColor.labelColor.withAlphaComponent(0.07).cgColor
                layer?.borderWidth = 0
            } else {
                layer?.backgroundColor = NSColor(srgbRed: 0.949, green: 0.961, blue: 0.925, alpha: 1.0).cgColor
                layer?.borderWidth = 0.5
                layer?.borderColor = NSColor(srgbRed: 0.863, green: 0.890, blue: 0.808, alpha: 1.0).cgColor
            }
        } else {
            layer?.backgroundColor = NSColor.clear.cgColor
            layer?.borderWidth = 0
        }
    }
}

/// Single shared NSPanel for ultra-compact (~29pt) porcelain-white candidate ribbon.
@MainActor
public final class CandidatePanel {
    public static let shared = CandidatePanel()

    public var onCandidateClicked: ((Int) -> Void)?

    private let panel: NSPanel
    private let container: PorcelainCardView
    private let topRow: NSStackView
    private let preeditLabel: NSTextField
    private let fuzzyBadge: NSTextField
    private let divider: NSView
    private let mainRow: NSStackView
    private let candidatesStack: NSStackView
    private let pageBadge: NSTextField

    private var lastPanelSize: NSSize = .zero

    private init() {
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 160, height: 29),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        p.level = .popUpMenu
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = true
        p.collectionBehavior = [.canJoinAllSpaces, .ignoresCycle, .transient]
        p.ignoresMouseEvents = false
        p.appearance = NSAppearance(named: .aqua)

        let fx = PorcelainCardView()
        fx.material = .popover
        fx.blendingMode = .behindWindow
        fx.state = .active
        fx.wantsLayer = true
        fx.layer?.cornerRadius = 9.0
        fx.layer?.cornerCurve = .continuous
        fx.layer?.masksToBounds = true
        fx.layer?.borderWidth = 0.65

        let pre = NSTextField(labelWithString: "")
        pre.lineBreakMode = .byTruncatingHead
        pre.allowsEditingTextAttributes = true

        let fz = NSTextField(labelWithString: "模糊")
        fz.font = NSFont.systemFont(ofSize: 9.5, weight: .medium)
        fz.textColor = .tertiaryLabelColor
        fz.isHidden = true

        let top = NSStackView(views: [pre, NSView(), fz])
        top.orientation = .horizontal
        top.alignment = .centerY
        top.spacing = 5
        top.detachesHiddenViews = true

        let div = NSView()
        div.wantsLayer = true
        div.layer?.backgroundColor = NSColor.separatorColor.withAlphaComponent(0.32).cgColor
        div.translatesAutoresizingMaskIntoConstraints = false
        div.heightAnchor.constraint(equalToConstant: 0.5).isActive = true

        let stack = NSStackView()
        stack.orientation = .horizontal
        stack.alignment = .centerY
        stack.spacing = 2
        stack.setContentHuggingPriority(.required, for: .horizontal)

        let pg = NSTextField(labelWithString: "")
        pg.font = NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .medium)
        pg.textColor = .tertiaryLabelColor
        pg.setContentHuggingPriority(.required, for: .horizontal)

        let mRow = NSStackView(views: [stack, pg])
        mRow.orientation = .horizontal
        mRow.alignment = .centerY
        mRow.spacing = 4
        mRow.detachesHiddenViews = true
        mRow.setContentHuggingPriority(.required, for: .horizontal)

        let rootStack = NSStackView(views: [top, div, mRow])
        rootStack.orientation = .vertical
        rootStack.alignment = .leading
        rootStack.spacing = 3.5
        rootStack.detachesHiddenViews = true
        rootStack.translatesAutoresizingMaskIntoConstraints = false
        rootStack.setContentHuggingPriority(.required, for: .horizontal)

        fx.addSubview(rootStack)
        NSLayoutConstraint.activate([
            rootStack.topAnchor.constraint(equalTo: fx.topAnchor, constant: 3.5),
            rootStack.bottomAnchor.constraint(equalTo: fx.bottomAnchor, constant: -3.5),
            rootStack.leadingAnchor.constraint(equalTo: fx.leadingAnchor, constant: 5),
            rootStack.trailingAnchor.constraint(equalTo: fx.trailingAnchor, constant: -5),
            div.widthAnchor.constraint(equalTo: rootStack.widthAnchor),
        ])

        p.contentView = fx
        self.panel = p
        self.container = fx
        self.topRow = top
        self.preeditLabel = pre
        self.fuzzyBadge = fz
        self.divider = div
        self.mainRow = mRow
        self.candidatesStack = stack
        self.pageBadge = pg
    }

    public func update(snapshot: PanelSnapshot, cursorRect: NSRect) {
        guard snapshot.visible else {
            hide()
            return
        }

        let followDark = UserDefaults.standard.bool(forKey: "followSystemDark")
        let sysDark = NSApp.effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        let useDark = followDark && sysDark

        panel.appearance = NSAppearance(named: useDark ? .darkAqua : .aqua)
        container.useDarkStyle = useDark

        panel.alphaValue = 1.0
        mainRow.isHidden = false

        let showHeader = UserDefaults.standard.bool(forKey: "showPreeditHeader")
        topRow.isHidden = !showHeader
        divider.isHidden = !showHeader
        divider.layer?.backgroundColor = useDark
            ? NSColor.separatorColor.withAlphaComponent(0.32).cgColor
            : NSColor(srgbRed: 0.902, green: 0.922, blue: 0.878, alpha: 1.0).cgColor

        let isVertical = UserDefaults.standard.bool(forKey: "verticalCandidates")
        candidatesStack.orientation = isVertical ? .vertical : .horizontal
        candidatesStack.alignment = isVertical ? .leading : .centerY
        candidatesStack.spacing = isVertical ? 1.5 : 2

        if showHeader {
            preeditLabel.attributedStringValue = buildPreeditAttributedString(
                lockedPrefix: snapshot.lockedPrefix,
                rawDisplayPinyin: snapshot.rawDisplayPinyin.isEmpty ? snapshot.preeditText : snapshot.rawDisplayPinyin,
                useDark: useDark
            )
            fuzzyBadge.textColor = useDark ? .tertiaryLabelColor : NSColor(srgbRed: 0.541, green: 0.580, blue: 0.486, alpha: 1.0)
            fuzzyBadge.isHidden = !snapshot.fuzzyEnabled
        }

        if snapshot.totalPages > 1 {
            pageBadge.stringValue = "‹\(snapshot.pageIndex + 1)/\(snapshot.totalPages)›"
            pageBadge.font = NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .regular)
            pageBadge.textColor = useDark
                ? .tertiaryLabelColor
                : NSColor(srgbRed: 0.541, green: 0.580, blue: 0.486, alpha: 1.0)
            pageBadge.isHidden = false
        } else {
            pageBadge.isHidden = true
        }

        for v in candidatesStack.arrangedSubviews {
            candidatesStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        for (idx, cand) in snapshot.pageCandidates.enumerated() {
            let pill = CandidatePillView(
                index: idx + 1,
                text: cand.text,
                isFull: cand.isFull,
                highlighted: idx == snapshot.highlightedIndex,
                vertical: isVertical,
                useDark: useDark
            )
            pill.onClick = { [weak self] clickedIdx in
                self?.onCandidateClicked?(clickedIdx)
            }
            candidatesStack.addArrangedSubview(pill)
        }

        container.layoutSubtreeIfNeeded()
        let fitting = container.fittingSize
        let width = max(44, ceil(fitting.width))
        let height = max(26, ceil(fitting.height))
        positionAndShow(width: width, height: height, cursorRect: cursorRect)
    }

    public func hide() {
        if panel.isVisible {
            panel.orderOut(nil)
        }
        panel.alphaValue = 1.0
    }

    private func positionAndShow(width: CGFloat, height: CGFloat, cursorRect: NSRect) {
        var originX = cursorRect.origin.x
        var originY = cursorRect.origin.y - height - 4

        if let screen = NSScreen.screens.first(where: { $0.frame.contains(cursorRect.origin) }) ?? NSScreen.main {
            let vf = screen.visibleFrame
            if originX + width > vf.maxX - 8 {
                originX = max(vf.minX + 8, vf.maxX - width - 8)
            }
            if originX < vf.minX + 8 {
                originX = vf.minX + 8
            }
            if originY < vf.minY + 8 {
                originY = cursorRect.maxY + 4
            }
        }

        let newSize = NSSize(width: width, height: height)
        panel.setFrame(NSRect(x: originX, y: originY, width: width, height: height), display: true)
        if abs(newSize.width - lastPanelSize.width) > 1 || abs(newSize.height - lastPanelSize.height) > 1 {
            panel.invalidateShadow()
            lastPanelSize = newSize
        }
        panel.orderFrontRegardless()
    }

    private func buildPreeditAttributedString(lockedPrefix: String, rawDisplayPinyin: String, useDark: Bool) -> NSAttributedString {
        let result = NSMutableAttributedString()
        if !lockedPrefix.isEmpty {
            let pf = NSFont(name: "PingFangSC-Regular", size: 12.0) ?? NSFont.systemFont(ofSize: 12.0, weight: .regular)
            result.append(NSAttributedString(
                string: lockedPrefix + " ",
                attributes: [
                    .font: pf,
                    .foregroundColor: useDark
                        ? NSColor.labelColor
                        : NSColor(srgbRed: 0.212, green: 0.239, blue: 0.192, alpha: 1.0),
                ]
            ))
        }

        let parts = rawDisplayPinyin.split(separator: "'", omittingEmptySubsequences: false)
        let sylFont = NSFont.systemFont(ofSize: 11.5, weight: .regular)
        let dotFont = NSFont.systemFont(ofSize: 10.0, weight: .regular)
        for (i, part) in parts.enumerated() {
            if i > 0 {
                result.append(NSAttributedString(
                    string: "·",
                    attributes: [
                        .font: dotFont,
                        .foregroundColor: useDark
                            ? NSColor.tertiaryLabelColor
                            : NSColor(srgbRed: 0.639, green: 0.678, blue: 0.584, alpha: 1.0),
                    ]
                ))
            }
            result.append(NSAttributedString(
                string: String(part),
                attributes: [
                    .font: sylFont,
                    .foregroundColor: useDark
                        ? NSColor.secondaryLabelColor
                        : NSColor(srgbRed: 0.400, green: 0.439, blue: 0.357, alpha: 1.0),
                ]
            ))
        }

        result.append(NSAttributedString(
            string: " ▏",
            attributes: [
                .font: NSFont.systemFont(ofSize: 10.5, weight: .medium),
                .foregroundColor: useDark
                    ? NSColor.controlAccentColor
                    : NSColor(srgbRed: 0.557, green: 0.616, blue: 0.447, alpha: 1.0),
            ]
        ))
        return result
    }
}

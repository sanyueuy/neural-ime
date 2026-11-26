import Cocoa

func renderCandidatePreview(isDark: Bool, outPath: String) {
    let w: CGFloat = 440
    let h: CGFloat = 104
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: Int(w * 2),
        pixelsHigh: Int(h * 2),
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    rep.size = NSSize(width: w, height: h)

    let appearance = NSAppearance(named: isDark ? .darkAqua : .aqua)!
    appearance.performAsCurrentDrawingAppearance {
        let backdrop = NSView(frame: NSRect(x: 0, y: 0, width: w, height: h))
        backdrop.appearance = appearance
        backdrop.wantsLayer = true
        backdrop.layer?.backgroundColor = isDark
            ? NSColor(calibratedRed: 0.09, green: 0.11, blue: 0.15, alpha: 1.0).cgColor
            : NSColor(calibratedRed: 0.94, green: 0.95, blue: 0.97, alpha: 1.0).cgColor

        // Simulated editor text line above candidate ribbon
        let editorLine = NSTextField(labelWithString: "刚才输入的句子  liu'xing'jie'ou |")
        editorLine.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        editorLine.textColor = .labelColor
        editorLine.frame = NSRect(x: 24, y: 66, width: 360, height: 22)
        backdrop.addSubview(editorLine)

        let card = NSView()
        card.wantsLayer = true
        card.layer?.cornerRadius = 9.0
        card.layer?.cornerCurve = .continuous
        card.layer?.backgroundColor = NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 0.985).cgColor
        card.layer?.borderWidth = 0.75
        card.layer?.borderColor = NSColor(srgbRed: 0.835, green: 0.859, blue: 0.816, alpha: 0.95).cgColor
        card.translatesAutoresizingMaskIntoConstraints = false

        let items = [("解耦", true, true), ("皆偶", true, false), ("介", false, false), ("解", false, false), ("接", false, false)]
        let pills = items.enumerated().map { (i, item) -> NSView in
            let (txt, isFull, hl) = item
            let badge = NSTextField(labelWithString: "\(i + 1)")
            badge.font = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
            badge.textColor = hl
                ? NSColor(srgbRed: 0.408, green: 0.455, blue: 0.337, alpha: 1.0)
                : NSColor(srgbRed: 0.541, green: 0.580, blue: 0.486, alpha: 1.0)
            badge.setContentHuggingPriority(.required, for: .horizontal)

            let hz = NSTextField(labelWithString: txt)
            let fname = hl ? "PingFangSC-Regular" : "PingFangSC-Light"
            hz.font = NSFont(name: fname, size: 13.5) ?? NSFont.systemFont(ofSize: 13.5, weight: hl ? .regular : .light)
            hz.textColor = hl
                ? NSColor(srgbRed: 0.184, green: 0.212, blue: 0.161, alpha: 1.0)
                : (isFull
                    ? NSColor(srgbRed: 0.263, green: 0.290, blue: 0.243, alpha: 1.0)
                    : NSColor(srgbRed: 0.345, green: 0.376, blue: 0.322, alpha: 1.0))
            hz.setContentHuggingPriority(.required, for: .horizontal)

            let r = NSStackView(views: [badge, hz])
            r.orientation = .horizontal
            r.alignment = .centerY
            r.spacing = 3.5
            r.translatesAutoresizingMaskIntoConstraints = false
            r.setContentHuggingPriority(.required, for: .horizontal)

            let box = NSView()
            box.wantsLayer = true
            box.layer?.cornerRadius = 5.5
            box.layer?.cornerCurve = .continuous
            box.setContentHuggingPriority(.required, for: .horizontal)
            if hl {
                box.layer?.backgroundColor = NSColor(srgbRed: 0.863, green: 0.890, blue: 0.808, alpha: 1.0).cgColor
                box.layer?.borderWidth = 0.6
                box.layer?.borderColor = NSColor(srgbRed: 0.725, green: 0.769, blue: 0.643, alpha: 0.90).cgColor
            } else {
                box.layer?.backgroundColor = NSColor.clear.cgColor
            }
            box.addSubview(r)
            NSLayoutConstraint.activate([
                r.topAnchor.constraint(equalTo: box.topAnchor, constant: 2.5),
                r.bottomAnchor.constraint(equalTo: box.bottomAnchor, constant: -2.5),
                r.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: 6.5),
                r.trailingAnchor.constraint(equalTo: box.trailingAnchor, constant: -6.5),
            ])
            return box
        }

        let candRow = NSStackView(views: pills)
        candRow.orientation = .horizontal
        candRow.alignment = .centerY
        candRow.spacing = 2
        candRow.setContentHuggingPriority(.required, for: .horizontal)

        let pg = NSTextField(labelWithString: "‹1/3›")
        pg.font = NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .regular)
        pg.textColor = NSColor(srgbRed: 0.541, green: 0.580, blue: 0.486, alpha: 1.0)
        pg.setContentHuggingPriority(.required, for: .horizontal)

        let mRow = NSStackView(views: [candRow, pg])
        mRow.orientation = .horizontal
        mRow.alignment = .centerY
        mRow.spacing = 4
        mRow.translatesAutoresizingMaskIntoConstraints = false
        mRow.setContentHuggingPriority(.required, for: .horizontal)

        card.addSubview(mRow)
        NSLayoutConstraint.activate([
            mRow.topAnchor.constraint(equalTo: card.topAnchor, constant: 3.5),
            mRow.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -3.5),
            mRow.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 5),
            mRow.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -5),
        ])

        backdrop.addSubview(card)
        NSLayoutConstraint.activate([
            card.leadingAnchor.constraint(equalTo: backdrop.leadingAnchor, constant: 120),
            card.topAnchor.constraint(equalTo: backdrop.topAnchor, constant: 42),
        ])
        backdrop.layoutSubtreeIfNeeded()
        backdrop.cacheDisplay(in: backdrop.bounds, to: rep)
    }

    let png = rep.representation(using: .png, properties: [:])!
    try! png.write(to: URL(fileURLWithPath: outPath))
}

func renderMenuIconPreview(pdfPath: String, outPath: String) {
    guard let img = NSImage(contentsOfFile: pdfPath) else { fatalError("No MenuIcon.pdf") }
    img.isTemplate = true

    let w: CGFloat = 280
    let h: CGFloat = 96
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: Int(w * 2),
        pixelsHigh: Int(h * 2),
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    rep.size = NSSize(width: w, height: h)

    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

    // Top half: Dark menu bar strip; Bottom half: Light menu bar strip
    NSColor(calibratedWhite: 0.12, alpha: 1.0).setFill()
    NSRect(x: 0, y: h / 2, width: w, height: h / 2).fill()
    NSColor(calibratedWhite: 0.94, alpha: 1.0).setFill()
    NSRect(x: 0, y: 0, width: w, height: h / 2).fill()

    // Draw 1x (18x18) and 2x (36x36) in both Dark & Light
    let darkTint = NSImage(size: NSSize(width: 36, height: 36))
    darkTint.lockFocus()
    img.draw(in: NSRect(x: 0, y: 0, width: 36, height: 36))
    NSColor.white.set()
    NSRect(x: 0, y: 0, width: 36, height: 36).fill(using: .sourceAtop)
    darkTint.unlockFocus()

    darkTint.draw(in: NSRect(x: 24, y: 54, width: 36, height: 36))
    darkTint.draw(in: NSRect(x: 76, y: 63, width: 18, height: 18))
    ("神经拼音  14:28" as NSString).draw(at: NSPoint(x: 112, y: 63), withAttributes: [
        .font: NSFont.menuBarFont(ofSize: 13),
        .foregroundColor: NSColor.white,
    ])

    img.draw(in: NSRect(x: 24, y: 6, width: 36, height: 36))
    img.draw(in: NSRect(x: 76, y: 15, width: 18, height: 18))
    ("神经拼音  14:28" as NSString).draw(at: NSPoint(x: 112, y: 15), withAttributes: [
        .font: NSFont.menuBarFont(ofSize: 13),
        .foregroundColor: NSColor.black,
    ])

    NSGraphicsContext.restoreGraphicsState()
    let png = rep.representation(using: .png, properties: [:])!
    try! png.write(to: URL(fileURLWithPath: outPath))
}

let artDir = CommandLine.arguments[1]
let menuPdf = CommandLine.arguments[2]
renderCandidatePreview(isDark: true, outPath: "\(artDir)/ui_preview_dark.png")
renderCandidatePreview(isDark: false, outPath: "\(artDir)/ui_preview_light.png")
renderMenuIconPreview(pdfPath: menuPdf, outPath: "\(artDir)/menu_icon_preview.png")
print("UI_PREVIEWS_RENDERED")

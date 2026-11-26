import Cocoa
import Foundation

func sparkPath(center: CGPoint, outerR: CGFloat, innerR: CGFloat) -> NSBezierPath {
    let p = NSBezierPath()
    let top = CGPoint(x: center.x, y: center.y + outerR)
    let right = CGPoint(x: center.x + outerR, y: center.y)
    let bottom = CGPoint(x: center.x, y: center.y - outerR)
    let left = CGPoint(x: center.x - outerR, y: center.y)

    let tr = CGPoint(x: center.x + innerR, y: center.y + innerR)
    let br = CGPoint(x: center.x + innerR, y: center.y - innerR)
    let bl = CGPoint(x: center.x - innerR, y: center.y - innerR)
    let tl = CGPoint(x: center.x - innerR, y: center.y + innerR)

    p.move(to: top)
    p.curve(to: right, controlPoint1: tr, controlPoint2: tr)
    p.curve(to: bottom, controlPoint1: br, controlPoint2: br)
    p.curve(to: left, controlPoint1: bl, controlPoint2: bl)
    p.curve(to: top, controlPoint1: tl, controlPoint2: tl)
    p.close()
    return p
}

func renderIcon(size: Int, outURL: URL) {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: size,
        pixelsHigh: size,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    rep.size = NSSize(width: size, height: size)

    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let ctx = NSGraphicsContext.current!.cgContext

    let s = CGFloat(size)
    let inset = s * (100.0 / 1024.0)
    let box = CGRect(x: inset, y: inset, width: s - 2 * inset, height: s - 2 * inset)
    let corner = box.width * 0.2237
    let squircle = NSBezierPath(roundedRect: box, xRadius: corner, yRadius: corner)

    // Soft outer drop shadow
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -s * 0.012), blur: s * 0.030, color: NSColor(srgbRed: 0.12, green: 0.14, blue: 0.10, alpha: 0.14).cgColor)
    NSColor(srgbRed: 0.96, green: 0.97, blue: 0.94, alpha: 1.0).setFill()
    squircle.fill()
    ctx.restoreGState()

    // Outer Keycap Housing (Pure White -> Soft iPhone 17 Sage Pearl bezel)
    ctx.saveGState()
    squircle.addClip()
    let cs = CGColorSpaceCreateDeviceRGB()
    let housingGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            NSColor(srgbRed: 1.00, green: 1.00, blue: 1.00, alpha: 1.0).cgColor,
            NSColor(srgbRed: 0.933, green: 0.949, blue: 0.906, alpha: 1.0).cgColor,
        ] as CFArray,
        locations: [0.0, 1.0]
    )!
    ctx.drawLinearGradient(
        housingGrad,
        start: CGPoint(x: box.midX, y: box.maxY),
        end: CGPoint(x: box.midX, y: box.minY),
        options: []
    )
    squircle.lineWidth = max(1.0, s * 0.010)
    NSColor(srgbRed: 0.784, green: 0.820, blue: 0.722, alpha: 1.0).setStroke()
    squircle.stroke()
    ctx.restoreGState()

    // Sculpted Inner Keycap Dish (Pure White)
    let dishInset = box.width * 0.085
    let dishRect = box.insetBy(dx: dishInset, dy: dishInset)
    let dishCorner = dishRect.width * 0.19
    let dishPath = NSBezierPath(roundedRect: dishRect, xRadius: dishCorner, yRadius: dishCorner)

    ctx.saveGState()
    dishPath.addClip()
    let dishGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            NSColor(srgbRed: 0.980, green: 0.988, blue: 0.973, alpha: 1.0).cgColor,
            NSColor(srgbRed: 1.00, green: 1.00, blue: 1.00, alpha: 1.0).cgColor,
        ] as CFArray,
        locations: [0.0, 1.0]
    )!
    ctx.drawLinearGradient(
        dishGrad,
        start: CGPoint(x: dishRect.minX, y: dishRect.maxY),
        end: CGPoint(x: dishRect.maxX, y: dishRect.minY),
        options: []
    )

    // Subtle iPhone 17 Sage (#A9B689) ambient radial glow behind spark + cursor
    let glowGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            NSColor(srgbRed: 0.663, green: 0.714, blue: 0.537, alpha: 0.16).cgColor,
            NSColor(srgbRed: 0.663, green: 0.714, blue: 0.537, alpha: 0.0).cgColor,
        ] as CFArray,
        locations: [0.0, 1.0]
    )!
    let glowCenter = CGPoint(x: dishRect.midX, y: dishRect.midY)
    ctx.drawRadialGradient(glowGrad, startCenter: glowCenter, startRadius: 0, endCenter: glowCenter, endRadius: dishRect.width * 0.56, options: [])

    // Inner specular dish rim
    dishPath.lineWidth = max(1.0, s * 0.009)
    NSColor(srgbRed: 0.894, green: 0.918, blue: 0.851, alpha: 1.0).setStroke()
    dishPath.stroke()
    ctx.restoreGState()

    // Slender iPhone 17 Anodized Sage 4-point neural spark (✦)
    let sparkCenter = CGPoint(x: s * 0.435, y: s * 0.50)
    let spark = sparkPath(center: sparkCenter, outerR: s * 0.175, innerR: s * 0.038)
    ctx.saveGState()
    ctx.setShadow(offset: .zero, blur: s * 0.022, color: NSColor(srgbRed: 0.663, green: 0.714, blue: 0.537, alpha: 0.22).cgColor)
    spark.addClip()
    let sparkGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            NSColor(srgbRed: 0.529, green: 0.588, blue: 0.420, alpha: 1.0).cgColor,
            NSColor(srgbRed: 0.620, green: 0.678, blue: 0.502, alpha: 1.0).cgColor,
            NSColor(srgbRed: 0.698, green: 0.753, blue: 0.588, alpha: 1.0).cgColor,
        ] as CFArray,
        locations: [0.0, 0.55, 1.0]
    )!
    ctx.drawLinearGradient(
        sparkGrad,
        start: CGPoint(x: sparkCenter.x, y: sparkCenter.y + s * 0.18),
        end: CGPoint(x: sparkCenter.x, y: sparkCenter.y - s * 0.18),
        options: []
    )
    ctx.restoreGState()

    // Slender iPhone 17 Sage Typing Cursor Capsule (|)
    let cursorW = s * 0.038
    let cursorH = s * 0.30
    let cursorX = s * 0.648
    let cursorY = s * 0.50 - cursorH / 2.0
    let cursorRect = CGRect(x: cursorX, y: cursorY, width: cursorW, height: cursorH)
    let cursorPath = NSBezierPath(roundedRect: cursorRect, xRadius: cursorW / 2.0, yRadius: cursorW / 2.0)

    ctx.saveGState()
    ctx.setShadow(offset: .zero, blur: s * 0.020, color: NSColor(srgbRed: 0.663, green: 0.714, blue: 0.537, alpha: 0.20).cgColor)
    cursorPath.addClip()
    let cursorGrad = CGGradient(
        colorsSpace: cs,
        colors: [
            NSColor(srgbRed: 0.588, green: 0.647, blue: 0.471, alpha: 1.0).cgColor,
            NSColor(srgbRed: 0.718, green: 0.769, blue: 0.616, alpha: 1.0).cgColor,
        ] as CFArray,
        locations: [0.0, 1.0]
    )!
    ctx.drawLinearGradient(
        cursorGrad,
        start: CGPoint(x: cursorRect.midX, y: cursorRect.maxY),
        end: CGPoint(x: cursorRect.midX, y: cursorRect.minY),
        options: []
    )
    ctx.restoreGState()

    NSGraphicsContext.restoreGraphicsState()
    let png = rep.representation(using: .png, properties: [:])!
    try! png.write(to: outURL)
}

let args = CommandLine.arguments
let outIcns = URL(fileURLWithPath: args[1])
let previewPng = args.count > 2 ? URL(fileURLWithPath: args[2]) : nil

let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("NeuralIME_AppIcon_\(UUID().uuidString).iconset")
try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]
for (name, px) in specs {
    renderIcon(size: px, outURL: tmpDir.appendingPathComponent(name))
}
if let prev = previewPng {
    renderIcon(size: 512, outURL: prev)
}

let proc = Process()
proc.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
proc.arguments = ["-c", "icns", tmpDir.path, "-o", outIcns.path]
try proc.run()
proc.waitUntilExit()
try? FileManager.default.removeItem(at: tmpDir)
if proc.terminationStatus != 0 {
    exit(proc.terminationStatus)
}

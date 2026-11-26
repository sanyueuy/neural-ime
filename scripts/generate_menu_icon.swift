import Cocoa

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

let outPath = CommandLine.arguments[1]
var mediaBox = CGRect(x: 0, y: 0, width: 18, height: 18)
guard let consumer = CGDataConsumer(url: URL(fileURLWithPath: outPath) as CFURL),
      let ctx = CGContext(consumer: consumer, mediaBox: &mediaBox, nil) else {
    fatalError("Cannot create PDF context")
}

ctx.beginPDFPage(nil)
let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = nsCtx

// Pure geometric Apple-HIG 18x18 template mark: [ ✦ | ]
let frameRect = NSRect(x: 1.75, y: 1.75, width: 14.5, height: 14.5)
let framePath = NSBezierPath(roundedRect: frameRect, xRadius: 3.6, yRadius: 3.6)
framePath.lineWidth = 1.3
NSColor.black.setStroke()
framePath.stroke()

// 4-point neural spark on left-center
let spark = sparkPath(center: CGPoint(x: 7.35, y: 9.0), outerR: 3.45, innerR: 0.92)
NSColor.black.setFill()
spark.fill()

// Rounded typing cursor bar on right
let cursorRect = NSRect(x: 12.15, y: 5.55, width: 1.35, height: 6.9)
let cursorPath = NSBezierPath(roundedRect: cursorRect, xRadius: 0.675, yRadius: 0.675)
cursorPath.fill()

NSGraphicsContext.restoreGraphicsState()
ctx.endPDFPage()
ctx.closePDF()

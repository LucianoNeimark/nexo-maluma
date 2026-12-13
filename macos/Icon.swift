import AppKit

func image(_ pixels: Int) -> Data {
    let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
    let canvas = NSGraphicsContext.current!.cgContext
    canvas.scaleBy(x: CGFloat(pixels)/1024, y: CGFloat(pixels)/1024)
    let tile = NSBezierPath(roundedRect: NSRect(x: 88, y: 88, width: 848, height: 848),
                            xRadius: 193, yRadius: 193)
    NSGraphicsContext.saveGraphicsState()
    let shadow = NSShadow()
    shadow.shadowOffset = NSSize(width: 0, height: -19)
    shadow.shadowBlurRadius = 37
    shadow.shadowColor = NSColor.black.withAlphaComponent(0.24)
    shadow.set()
    NSColor.systemTeal.setFill()
    tile.fill()
    NSGraphicsContext.restoreGraphicsState()
    let gradient = NSGradient(colors: [
        NSColor(srgbRed: 0.04, green: 0.63, blue: 0.47, alpha: 1),
        NSColor(srgbRed: 0.02, green: 0.39, blue: 0.32, alpha: 1),
        NSColor(srgbRed: 0.05, green: 0.18, blue: 0.20, alpha: 1)
    ])!
    gradient.draw(in: tile, angle: -63)
    NSColor.white.withAlphaComponent(0.29).setStroke()
    tile.lineWidth = 8
    tile.stroke()
    canvas.translateBy(x: 202, y: 822)
    canvas.scaleBy(x: 15.5, y: -15.5)
    for side in [0,1] {
        if side == 1 {
            canvas.translateBy(x: 40, y: 40)
            canvas.rotate(by: .pi)
        }
        let ink = side == 0 ? NSColor.white : NSColor(srgbRed: 0.56, green: 0.95, blue: 0.78, alpha: 1)
        ink.set()
        let path = NSBezierPath()
        path.move(to: .init(x: 5, y: 27))
        path.line(to: .init(x: 5, y: 12))
        path.curve(to: .init(x: 15.8, y: 8.4), controlPoint1: .init(x: 5, y: 6),
                   controlPoint2: .init(x: 12.5, y: 4))
        path.line(to: .init(x: 26, y: 22))
        path.lineWidth = 6.3
        path.lineCapStyle = .round
        path.stroke()
        NSBezierPath(ovalIn: .init(x: 1.8, y: 32.8, width: 6.4, height: 6.4)).fill()
    }
    NSGraphicsContext.restoreGraphicsState()
    return bitmap.representation(using: .png, properties: [:])!
}

let dest = URL(fileURLWithPath: CommandLine.arguments[1])
for side in [16, 32, 128, 256, 512] {
    for factor in [1,2] {
        let suffix = factor == 1 ? "" : "@2x"
        try image(side * factor).write(to: dest.appendingPathComponent("icon_\(side)x\(side)\(suffix).png"))
    }
}

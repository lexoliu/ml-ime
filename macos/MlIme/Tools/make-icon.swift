// Generates the menu-bar vector PDF icon at build time so no binary asset is committed.
import CoreGraphics
import Foundation

guard CommandLine.arguments.count >= 2 else {
    fputs("usage: swift Tools/make-icon.swift <output.pdf>\n", stderr)
    exit(2)
}

let outputPath = CommandLine.arguments[1]
let side: CGFloat = 32
let url = URL(fileURLWithPath: outputPath) as CFURL
var box = CGRect(x: 0, y: 0, width: side, height: side)

guard let context = CGContext(url, mediaBox: &box, nil) else {
    fatalError("could not open \(outputPath) for writing")
}
context.beginPDFPage(nil)
context.setShouldAntialias(true)
context.setFillColor(gray: 0, alpha: 1)

// Rounded square frame with an inner vertical stroke (clean geometric "中"-inspired mark).
let outer = CGPath(roundedRect: box.insetBy(dx: 3, dy: 3), cornerWidth: 5, cornerHeight: 5, transform: nil)
let inner = CGPath(roundedRect: box.insetBy(dx: 7, dy: 7), cornerWidth: 2, cornerHeight: 2, transform: nil)
context.addPath(outer)
context.addPath(inner)
context.fillPath(using: .evenOdd)

context.fill(CGRect(x: 14.2, y: 1.5, width: 3.6, height: 29.0))
context.endPDFPage()
context.closePDF()

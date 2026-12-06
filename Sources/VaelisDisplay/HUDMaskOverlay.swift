import AppKit
import VaelisCore

/// The overlay and the Metal viewport share the same unflipped, letterbox-free bounds.
@MainActor
final class HUDMaskOverlay: NSView {
    var masks: [HUDMaskRect] = [] {
        didSet {
            cancelGesture()
            if let selected, !masks.indices.contains(selected) { self.selected = nil }
        }
    }
    var instruction = "" { didSet { needsDisplay = true } }
    var commit: (([HUDMaskRect]) -> Void)?
    private var selected: Int?
    private var anchor: CGPoint?
    private var initial: CGRect?
    private var preview: CGRect?

    override var mouseDownCanMoveWindow: Bool { false }

    func cancelGesture() {
        anchor = nil
        initial = nil
        preview = nil
        needsDisplay = true
    }

    private func rectangle(_ index: Int) -> CGRect {
        MetalViewport.viewRect(from: masks[index], in: bounds)
    }

    private func deleteButton(_ rect: CGRect) -> CGRect {
        let size = min(18, rect.width, rect.height)
        return CGRect(x: rect.maxX - size, y: rect.maxY - size, width: size, height: size)
    }

    override func draw(_ dirtyRect: NSRect) {
        for index in masks.indices {
            let rect = index == selected ? preview ?? rectangle(index) : rectangle(index)
            drawMask(rect, index: index, active: index == selected)
        }
        if selected == nil, let preview { drawMask(preview, index: masks.count, active: true) }
        let text = label(instruction)
        let size = text.size()
        let box = CGRect(x: bounds.midX - size.width / 2 - 8, y: bounds.maxY - size.height - 28,
                         width: size.width + 16, height: size.height + 8)
        NSColor.black.withAlphaComponent(0.75).setFill()
        NSBezierPath(roundedRect: box, xRadius: 5, yRadius: 5).fill()
        text.draw(at: CGPoint(x: box.minX + 8, y: box.minY + 4))
    }

    private func label(_ text: String) -> NSAttributedString {
        NSAttributedString(string: text, attributes: [.font: NSFont.systemFont(ofSize: 12, weight: .semibold),
                                                       .foregroundColor: NSColor.white])
    }

    private func drawMask(_ rect: CGRect, index: Int, active: Bool) {
        let path = NSBezierPath(rect: rect)
        NSColor.cyan.withAlphaComponent(active ? 0.25 : 0.15).setFill()
        path.fill()
        NSColor.cyan.setStroke()
        path.lineWidth = active ? 2 : 1
        path.setLineDash([5, 3], count: 2, phase: 0)
        path.stroke()
        let badge = CGRect(x: rect.minX, y: rect.maxY - 18, width: 18, height: 18)
        for (box, text) in [(badge, String(index + 1)), (deleteButton(rect), "×")] {
            NSColor.black.withAlphaComponent(0.75).setFill()
            NSBezierPath(roundedRect: box, xRadius: 3, yRadius: 3).fill()
            let value = label(text)
            value.draw(at: CGPoint(x: box.midX - value.size().width / 2, y: box.midY - value.size().height / 2))
        }
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(superview)
        let point = convert(event.locationInWindow, from: nil)
        cancelGesture()
        selected = masks.indices.reversed().first { rectangle($0).contains(point) }
        if let selected {
            let rect = rectangle(selected)
            if deleteButton(rect).contains(point) { removeSelection(); return }
            initial = rect
        } else if masks.count >= 8 { return }
        anchor = point
    }

    override func mouseDragged(with event: NSEvent) {
        guard let anchor else { return }
        let point = convert(event.locationInWindow, from: nil)
        if var rect = initial {
            rect.origin.x = max(bounds.minX, min(bounds.maxX - rect.width, rect.minX + point.x - anchor.x))
            rect.origin.y = max(bounds.minY, min(bounds.maxY - rect.height, rect.minY + point.y - anchor.y))
            preview = rect
        } else {
            preview = CGRect(x: min(anchor.x, point.x), y: min(anchor.y, point.y),
                             width: abs(point.x - anchor.x), height: abs(point.y - anchor.y)).intersection(bounds)
        }
        needsDisplay = true
    }

    override func mouseUp(with event: NSEvent) {
        defer { cancelGesture() }
        guard preview != nil else { return } // selection without a drag
        mouseDragged(with: event)
        guard let preview else { return }
        let mask = MetalViewport.normalizedRect(from: preview, in: bounds)
        var updated = masks
        if let selected { updated[selected] = mask }
        else {
            guard mask.width >= 0.015, mask.height >= 0.015, masks.count < 8 else { return }
            selected = masks.count
            updated.append(mask)
        }
        commit?(updated)
    }

    func removeSelection() {
        guard let selected, masks.indices.contains(selected) else { return }
        var updated = masks
        updated.remove(at: selected)
        self.selected = nil
        commit?(updated)
    }
}

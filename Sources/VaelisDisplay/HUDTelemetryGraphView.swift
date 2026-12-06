import AppKit
import VaelisCore

/// Rolling telemetry sample stored for HUD sparkline curves.
struct HUDGraphSample: Sendable {
    let captureFPS: Double
    let sourceFPS: Double
    let presentFPS: Double
    let targetFPS: Double
    let flowMs: Double
    let computeMs: Double
    let budgetMs: Double
    let hadDropDelta: Bool
}

/// Lightweight CoreGraphics dual-sparkline view (FPS history + pipeline compute pressure).
/// Redrawn only when the HUD refreshes (4 Hz), keeping CPU overhead negligible.
@MainActor
final class HUDTelemetryGraphView: NSView {
    private let capacity = 60
    private(set) var samples: [HUDGraphSample] = []
    private var lastDroppedFrames: UInt64 = 0
    var language: AppLanguage = .system {
        didSet { if language != oldValue { needsDisplay = true } }
    }

    override var isFlipped: Bool { false }
    override var intrinsicContentSize: NSSize { NSSize(width: 364, height: 64) }

    func append(_ snapshot: PipelineTelemetrySnapshot) {
        let dropDelta = snapshot.droppedFrames > lastDroppedFrames
        lastDroppedFrames = snapshot.droppedFrames
        let sample = HUDGraphSample(
            captureFPS: snapshot.captureFPS,
            sourceFPS: snapshot.sourceContentFPS,
            presentFPS: snapshot.presentationFPS,
            targetFPS: Double(max(snapshot.targetFPS, 60)),
            flowMs: snapshot.timings.flowMs,
            computeMs: snapshot.timings.computeMs,
            budgetMs: snapshot.budgetMs,
            hadDropDelta: dropDelta
        )
        samples.append(sample)
        if samples.count > capacity {
            samples.removeFirst(samples.count - capacity)
        }
        // Preserve history while hidden, without scheduling a graph redraw.
        if !isHiddenOrHasHiddenAncestor { needsDisplay = true }
    }

    func reset() {
        samples.removeAll(keepingCapacity: true)
        lastDroppedFrames = 0
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.saveGState()
        let gap: CGFloat = 8
        let halfW = floor((bounds.width - gap) / 2)
        let leftRect = CGRect(x: 0, y: 0, width: halfW, height: bounds.height)
        let rightRect = CGRect(x: halfW + gap, y: 0, width: bounds.width - halfW - gap, height: bounds.height)

        drawFPSPanel(in: leftRect, ctx: ctx)
        drawPressurePanel(in: rightRect, ctx: ctx)
        ctx.restoreGState()
    }

    private func drawPanelBackground(in rect: CGRect, ctx: CGContext) {
        let path = CGPath(roundedRect: rect, cornerWidth: 7, cornerHeight: 7, transform: nil)
        ctx.setFillColor(NSColor.black.withAlphaComponent(0.32).cgColor)
        ctx.addPath(path)
        ctx.fillPath()
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.10).cgColor)
        ctx.setLineWidth(0.5)
        ctx.addPath(path)
        ctx.strokePath()
    }

    private func drawText(_ text: String, at point: CGPoint, font: NSFont, color: NSColor, alignRight: Bool = false) {
        let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color]
        let str = NSAttributedString(string: text, attributes: attrs)
        let size = str.size()
        let origin = CGPoint(x: alignRight ? point.x - size.width : point.x, y: point.y)
        str.draw(at: origin)
    }

    private func drawFPSPanel(in rect: CGRect, ctx: CGContext) {
        drawPanelBackground(in: rect, ctx: ctx)
        let latest = samples.last
        let titleFont = NSFont.systemFont(ofSize: 9.5, weight: .medium)
        let valueFont = NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .semibold)
        let topY = rect.maxY - 14

        drawText(language.text("帧率曲线", "FPS"), at: CGPoint(x: rect.minX + 6, y: topY), font: titleFont, color: .white.withAlphaComponent(0.72))
        if let latest {
            let readout = language.isChinese
                ? String(format: "出 %.0f · 源 %.0f", latest.presentFPS, latest.sourceFPS)
                : String(format: "Out %.0f · Src %.0f", latest.presentFPS, latest.sourceFPS)
            drawText(readout, at: CGPoint(x: rect.maxX - 6, y: topY), font: valueFont,
                     color: NSColor(calibratedRed: 0.38, green: 0.90, blue: 0.80, alpha: 0.95), alignRight: true)
        }

        let plot = CGRect(x: rect.minX + 6, y: rect.minY + 6, width: rect.width - 12, height: rect.height - 23)
        let targetFPS = latest?.targetFPS ?? 60
        let peakObserved = samples.reduce(0.0) { max($0, max($1.presentFPS, $1.captureFPS)) }
        let maxY = max(targetFPS * 1.15, peakObserved * 1.1, 65.0)

        // Dashed target FPS guide line
        let targetY = plot.minY + CGFloat(min(1, targetFPS / maxY)) * plot.height
        ctx.saveGState()
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.22).cgColor)
        ctx.setLineWidth(0.75)
        ctx.setLineDash(phase: 0, lengths: [3, 3])
        ctx.move(to: CGPoint(x: plot.minX, y: targetY))
        ctx.addLine(to: CGPoint(x: plot.maxX, y: targetY))
        ctx.strokePath()
        ctx.restoreGState()

        guard samples.count >= 2 else { return }

        // Source content FPS (amber thin line)
        strokeSeries(in: plot, ctx: ctx, values: samples.map(\.sourceFPS), maxY: maxY,
                     stroke: NSColor(calibratedRed: 1.0, green: 0.76, blue: 0.30, alpha: 0.82),
                     fill: nil, lineWidth: 1.1)

        // Presented FPS (mint/cyan area + line)
        strokeSeries(in: plot, ctx: ctx, values: samples.map(\.presentFPS), maxY: maxY,
                     stroke: NSColor(calibratedRed: 0.30, green: 0.92, blue: 0.78, alpha: 0.96),
                     fill: NSColor(calibratedRed: 0.30, green: 0.92, blue: 0.78, alpha: 0.16),
                     lineWidth: 1.5)

        // Drop tick markers at bottom edge
        ctx.setFillColor(NSColor.systemRed.withAlphaComponent(0.9).cgColor)
        let step = plot.width / CGFloat(max(capacity - 1, 1))
        let startIdx = capacity - samples.count
        for (i, sample) in samples.enumerated() where sample.hadDropDelta {
            let x = plot.minX + CGFloat(startIdx + i) * step
            ctx.fill(CGRect(x: x - 1, y: plot.minY, width: 2, height: 4))
        }
    }

    private func drawPressurePanel(in rect: CGRect, ctx: CGContext) {
        drawPanelBackground(in: rect, ctx: ctx)
        let latest = samples.last
        let titleFont = NSFont.systemFont(ofSize: 9.5, weight: .medium)
        let valueFont = NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .semibold)
        let topY = rect.maxY - 14

        let loadRatio = latest.map { $0.budgetMs > 0 ? $0.computeMs / $0.budgetMs : 0 } ?? 0
        let pressureColor: NSColor
        if loadRatio >= 0.95 {
            pressureColor = NSColor(calibratedRed: 1.0, green: 0.38, blue: 0.34, alpha: 0.98)
        } else if loadRatio >= 0.72 {
            pressureColor = NSColor(calibratedRed: 1.0, green: 0.74, blue: 0.25, alpha: 0.98)
        } else {
            pressureColor = NSColor(calibratedRed: 0.42, green: 0.84, blue: 1.0, alpha: 0.96)
        }

        drawText(language.text("管线压力", "Pressure"), at: CGPoint(x: rect.minX + 6, y: topY), font: titleFont, color: .white.withAlphaComponent(0.72))
        if let latest {
            let pct = Int((loadRatio * 100).rounded())
            let readout = String(format: "%.1f/%.0fms (%d%%)", latest.computeMs, latest.budgetMs, pct)
            drawText(readout, at: CGPoint(x: rect.maxX - 6, y: topY), font: valueFont, color: pressureColor, alignRight: true)
        }

        let plot = CGRect(x: rect.minX + 6, y: rect.minY + 6, width: rect.width - 12, height: rect.height - 23)
        let budget = latest?.budgetMs ?? 16.667
        let peakObserved = samples.reduce(0.0) { max($0, $1.computeMs) }
        let maxY = max(budget * 1.25, peakObserved * 1.15, 10.0)

        // Dashed budget ceiling line (orange-red warning threshold)
        let budgetY = plot.minY + CGFloat(min(1, budget / maxY)) * plot.height
        ctx.saveGState()
        ctx.setStrokeColor(NSColor.systemOrange.withAlphaComponent(0.55).cgColor)
        ctx.setLineWidth(0.85)
        ctx.setLineDash(phase: 0, lengths: [3, 2.5])
        ctx.move(to: CGPoint(x: plot.minX, y: budgetY))
        ctx.addLine(to: CGPoint(x: plot.maxX, y: budgetY))
        ctx.strokePath()
        ctx.restoreGState()

        guard samples.count >= 2 else { return }

        // Total active compute time (flow + warp + MetalFX)
        strokeSeries(in: plot, ctx: ctx, values: samples.map(\.computeMs), maxY: maxY,
                     stroke: pressureColor,
                     fill: pressureColor.withAlphaComponent(0.20),
                     lineWidth: 1.5)

        // Optical flow share (inner accent line)
        strokeSeries(in: plot, ctx: ctx, values: samples.map(\.flowMs), maxY: maxY,
                     stroke: NSColor(calibratedRed: 0.64, green: 0.56, blue: 1.0, alpha: 0.85),
                     fill: NSColor(calibratedRed: 0.64, green: 0.56, blue: 1.0, alpha: 0.16),
                     lineWidth: 1.0)
    }

    private func strokeSeries(in plot: CGRect, ctx: CGContext, values: [Double], maxY: Double,
                              stroke: NSColor, fill: NSColor?, lineWidth: CGFloat) {
        guard values.count >= 2, maxY > 0 else { return }
        let step = plot.width / CGFloat(max(capacity - 1, 1))
        let startIdx = capacity - values.count
        let linePath = CGMutablePath()
        let fillPath = CGMutablePath()

        for (i, raw) in values.enumerated() {
            let clamped = max(0, min(raw, maxY))
            let x = plot.minX + CGFloat(startIdx + i) * step
            let y = plot.minY + CGFloat(clamped / maxY) * plot.height
            let pt = CGPoint(x: x, y: y)
            if i == 0 {
                linePath.move(to: pt)
                fillPath.move(to: CGPoint(x: x, y: plot.minY))
                fillPath.addLine(to: pt)
            } else {
                linePath.addLine(to: pt)
                fillPath.addLine(to: pt)
            }
        }
        if let fill {
            let lastX = plot.minX + CGFloat(startIdx + values.count - 1) * step
            fillPath.addLine(to: CGPoint(x: lastX, y: plot.minY))
            fillPath.closeSubpath()
            ctx.setFillColor(fill.cgColor)
            ctx.addPath(fillPath)
            ctx.fillPath()
        }
        ctx.setStrokeColor(stroke.cgColor)
        ctx.setLineWidth(lineWidth)
        ctx.setLineJoin(.round)
        ctx.setLineCap(.round)
        ctx.addPath(linePath)
        ctx.strokePath()
    }
}

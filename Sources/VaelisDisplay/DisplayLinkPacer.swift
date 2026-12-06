import AppKit
import QuartzCore
import VaelisCore

public enum DisplayRate: Int, Sendable {
    case hz60 = 60
    case hz120 = 120
}

/// Each entry knows how much of its group remains, including itself.
struct PresentationSlots<Element> {
    private var pending: [(frame: Element, remaining: Int)] = []
    private(set) var inFlight = false
    private(set) var droppedFrames: UInt64 = 0
    var depth: Int { pending.count + (inFlight ? 1 : 0) }

    mutating func enqueueGroup(generated: [Element], original: Element) {
        let count = generated.count + 1
        guard count <= 4 else {
            droppedFrames += UInt64(count)
            return
        }
        let maxPending = max(4, count * 2)
        while pending.count + count > maxPending {
            let remaining = pending[0].remaining
            pending.removeFirst(remaining)
            droppedFrames += UInt64(remaining)
        }
        for (index, frame) in generated.enumerated() {
            pending.append((frame, count - index))
        }
        pending.append((original, 1))
    }

    mutating func enqueue(_ item: Element) {
        enqueueGroup(generated: [], original: item)
    }

    mutating func enqueuePair(midpoint: Element, original: Element) {
        enqueueGroup(generated: [midpoint], original: original)
    }

    mutating func begin() -> Element? {
        guard !inFlight, !pending.isEmpty else { return nil }
        inFlight = true
        return pending.removeFirst().frame
    }

    mutating func finish() { inFlight = false }

    mutating func discardPending() {
        pending.removeAll()
    }
}

/// Cumulative display-side counts (the snapshot's aggregate also includes upstream loss).
public struct DisplayPacingCounters: Sendable {
    /// Frames evicted under queue pressure; intentional visibility/rate flushes are excluded.
    public let pendingDiscarded: UInt64
    public let notPresented: UInt64
    /// Legacy telemetry field. All submissions now commit in a fresh display-link callback.
    public let deferredSubmissions: UInt64
}

@MainActor
final class DisplayLinkPacer: NSObject, @preconcurrency CAMetalDisplayLinkDelegate {
    struct Sample {
        let frame: CapturedFrame
        let original: CapturedFrame
        let telemetry: PipelineTelemetrySnapshot
        let enqueuedAt: CFTimeInterval
    }
    private let link: CAMetalDisplayLink
    private let layer: CAMetalLayer
    private let renderer: DisplayRenderSlot
    private var slots = PresentationSlots<Sample>()
    private var currentRate: DisplayRate
    private var mode: DisplayPacingMode = .fixed
    private var lastPresentedAt: CFTimeInterval?
    private(set) var snapshotFrames: (frame: CapturedFrame, reference: CapturedFrame)?
    private var visible = true
    private var epoch: UInt64 = 0
    private var stopped = false
    private var failure: (any Error)?
    private var intervalStart: CFTimeInterval?
    private var intervalCount = 0
    private var presentationFPS = 0.0
    private var skippedDrawables: UInt64 = 0
    private(set) var latestMeasurement: DisplayMeasurement?
    var compositeOptions: () -> CompositeOptions = { .init() }
    var didRender: ((PipelineTelemetrySnapshot) -> Void)?
    var didFail: ((any Error) -> Void)?
    var droppedFrames: UInt64 { slots.droppedFrames + skippedDrawables }

    var counters: DisplayPacingCounters {
        .init(pendingDiscarded: slots.droppedFrames, notPresented: skippedDrawables,
              deferredSubmissions: 0)
    }

    init(layer: CAMetalLayer, renderer: DisplayRenderSlot, rate: DisplayRate) {
        self.layer = layer
        self.renderer = renderer
        self.currentRate = rate
        link = CAMetalDisplayLink(metalLayer: layer)
        super.init()
        applyRange()
        link.preferredFrameLatency = 1
        link.delegate = self
        link.add(to: .main, forMode: .common)
    }

    nonisolated static func frameRateRange(target: DisplayRate, mode: DisplayPacingMode) -> CAFrameRateRange {
        let hz = Float(target.rawValue)
        return CAFrameRateRange(minimum: mode == .fixed ? hz : 48, maximum: hz, preferred: hz)
    }

    private func applyRange() {
        link.preferredFrameRateRange = Self.frameRateRange(target: currentRate, mode: mode)
    }

    func setRate(_ rate: DisplayRate) {
        guard currentRate != rate else { return }
        currentRate = rate
        slots.discardPending()
        resetInterval()
        applyRange()
    }

    func setMode(_ mode: DisplayPacingMode) {
        guard self.mode != mode else { return }
        self.mode = mode
        applyRange()
    }

    func enqueue(_ frame: CapturedFrame, midpoint: CapturedFrame? = nil, originalReference: CapturedFrame? = nil,
                 telemetry: PipelineTelemetrySnapshot) throws {
        try enqueue(frame, generated: midpoint.map { [$0] } ?? [], originalReference: originalReference, telemetry: telemetry)
    }

    func enqueue(_ frame: CapturedFrame, generated: [CapturedFrame], originalReference: CapturedFrame? = nil,
                 telemetry: PipelineTelemetrySnapshot) throws {
        if let failure { throw failure }
        guard !stopped else { throw VaelisError.gpuExecutionFailed("Display window is closed") }
        guard generated.count < 4 else { throw VaelisError.invalidFrame("Display group exceeds queue capacity") }
        let reference = originalReference ?? frame
        let original = generated.isEmpty ? reference : frame
        // A hidden window (or one awaiting its first VSync) has no presented
        // drawable yet. Once onscreen, capture the actual slot, including a generated midpoint.
        if lastPresentedAt == nil { snapshotFrames = (frame, original) }
        guard visible else { return }
        let now = CACurrentMediaTime()
        let samples = generated.map { Sample(frame: $0, original: reference, telemetry: telemetry, enqueuedAt: now) }
        slots.enqueueGroup(generated: samples, original: Sample(frame: frame, original: original,
                                                               telemetry: telemetry, enqueuedAt: now))
    }

    func stop() {
        guard !stopped else { return }
        stopped = true
        snapshotFrames = nil
        link.invalidate()
        slots.discardPending()
    }

    func setVisible(_ visible: Bool) {
        guard self.visible != visible else { return }
        self.visible = visible
        // Never replay a pre-transition pair when the window reappears, or
        // average WindowServer's hidden interval into the new foreground FPS.
        slots.discardPending()
        resetInterval()
    }

    private func resetInterval() {
        lastPresentedAt = nil
        epoch &+= 1
        intervalStart = nil
        intervalCount = 0
        presentationFPS = 0
    }

    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        guard !stopped, visible, !slots.inFlight, slots.depth > 0 else { return }
        let drawable = update.drawable
        let options = compositeOptions()
        let size = layer.drawableSize
        guard drawable.texture.pixelFormat == options.color.pixelFormat,
              drawable.texture.width == Int(size.width), drawable.texture.height == Int(size.height),
              let sample = slots.begin() else { return }
        let submissionEpoch = epoch
        drawable.addPresentedHandler { [weak self] presented in
            let time = presented.presentedTime
            Task { @MainActor in
                guard let self, !self.stopped, submissionEpoch == self.epoch else { return }
                if time <= 0 {
                    self.skippedDrawables += 1
                } else if time > (self.lastPresentedAt ?? 0) {
                    self.lastPresentedAt = time
                    self.snapshotFrames = (sample.frame, sample.original)
                    self.recordPresentation(time)
                }
            }
        }
        let slot = DrawableSlot(drawable: drawable, residency: layer.residencySet)
        do {
            try renderer.submit(sample.frame, originalReference: sample.original, options: options,
                                output: drawable.texture, slot: slot) { result in
                Task { @MainActor in
                    defer { self.slots.finish() }
                    do {
                        let measured = try result.get()
                        guard !self.stopped, submissionEpoch == self.epoch else { return }
                        self.rendered(measured, sample: sample)
                    } catch {
                        self.fail(error)
                    }
                }
            }
        } catch {
            slots.finish()
            fail(error)
        }
    }

    private func fail(_ error: any Error) {
        failure = error
        stop()
        didFail?(error)
    }

    private func rendered(_ measured: DisplayMeasurement, sample: Sample) {
        latestMeasurement = measured
        let t = sample.telemetry
        let timings = FrameTimings(flowMs: t.timings.flowMs, warpMs: t.timings.warpMs,
                                   metalFXMs: measured.metalFXMs,
                                   totalMs: t.timings.totalMs + (CACurrentMediaTime() - sample.enqueuedAt) * 1000)
        didRender?(PipelineTelemetrySnapshot(
            captureFPS: t.captureFPS, detectedCadence: t.detectedCadence, presentationFPS: presentationFPS,
            timings: timings, droppedFrames: t.droppedFrames + droppedFrames,
            width: t.width, height: t.height, drawableWidth: measured.width, drawableHeight: measured.height,
            pixelFormat: t.pixelFormat, colorRange: t.colorRange, flowBackend: t.flowBackend,
            modelVersion: t.modelVersion, flowScale: t.flowScale, scalerPath: measured.scalerPath,
            sourceContentFPS: t.sourceContentFPS, interpolatedFPS: t.interpolatedFPS,
            targetFPS: currentRate.rawValue, queueDepth: slots.depth
        ))
    }

    private func recordPresentation(_ time: CFTimeInterval) {
        guard let start = intervalStart else { intervalStart = time; return }
        intervalCount += 1
        if time - start >= 0.5 {
            presentationFPS = Double(intervalCount) / (time - start)
            intervalStart = time
            intervalCount = 0
        }
    }
}

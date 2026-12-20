import AppKit
import QuartzCore
import VaelisCore

public enum DisplayRate: Int, Sendable {
    case hz60 = 60
    case hz120 = 120

    var framePeriod: CFTimeInterval { 1.0 / Double(rawValue) }

    /// Excess wait budget beyond a slot's scheduled in-group playout offset.
    /// Sized above a healthy two-group jitter cushion (including 4x @ 120 Hz)
    /// so steady-state buffering never self-evicts, while real VSync stalls recover.
    var maxStaleAge: CFTimeInterval { self == .hz120 ? 0.050 : 0.085 }
}

/// Each entry knows how much of its group remains, including itself.
struct PresentationSlots<Element> {
    private struct Entry {
        let frame: Element
        let remaining: Int
        let enqueuedAt: CFTimeInterval
        let slotIndex: Int
    }

    private var pending: [Entry] = []
    private(set) var inFlight = false
    private(set) var droppedFrames: UInt64 = 0
    private(set) var expiredFrames: UInt64 = 0
    var depth: Int { pending.count + (inFlight ? 1 : 0) }

    mutating func enqueueGroup(generated: [Element], original: Element,
                               enqueuedAt: CFTimeInterval = CACurrentMediaTime()) {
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
            pending.append(Entry(frame: frame, remaining: count - index, enqueuedAt: enqueuedAt, slotIndex: index))
        }
        pending.append(Entry(frame: original, remaining: 1, enqueuedAt: enqueuedAt, slotIndex: generated.count))
    }

    @discardableResult
    mutating func expireStale(now: CFTimeInterval, maxAge: CFTimeInterval,
                              framePeriod: CFTimeInterval = 0) -> UInt64 {
        func isStale(_ entry: Entry) -> Bool {
            (now - entry.enqueuedAt) - Double(entry.slotIndex) * framePeriod > maxAge
        }
        guard pending.count > 1, isStale(pending[0]) else { return 0 }
        let before = pending.count
        // A group shares one enqueue time and ends with its original (remaining == 1).
        // Because slotIndex increases across a group, excess age is monotonically
        // non-increasing within each group; trimming stale generated slots only ever
        // removes a group prefix, preserving exact `remaining` counts for survivors.
        pending.removeAll { $0.remaining > 1 && isStale($0) }
        while pending.count > 1 && isStale(pending[0]) {
            pending.removeFirst()
        }
        let expired = UInt64(before - pending.count)
        expiredFrames += expired
        return expired
    }

    mutating func enqueue(_ item: Element, enqueuedAt: CFTimeInterval = CACurrentMediaTime()) {
        enqueueGroup(generated: [], original: item, enqueuedAt: enqueuedAt)
    }

    mutating func enqueuePair(midpoint: Element, original: Element, enqueuedAt: CFTimeInterval = CACurrentMediaTime()) {
        enqueueGroup(generated: [midpoint], original: original, enqueuedAt: enqueuedAt)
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
    /// Slots shed for age before submission, separate from capacity evictions.
    public let expiredFrames: UInt64

    public init(pendingDiscarded: UInt64, notPresented: UInt64, deferredSubmissions: UInt64, expiredFrames: UInt64 = 0) {
        self.pendingDiscarded = pendingDiscarded
        self.notPresented = notPresented
        self.deferredSubmissions = deferredSubmissions
        self.expiredFrames = expiredFrames
    }
}

@MainActor
final class DisplayLinkPacer: NSObject, @preconcurrency CAMetalDisplayLinkDelegate {
    struct Sample {
        let frame: CapturedFrame
        let original: CapturedFrame
        let telemetry: PipelineTelemetrySnapshot
        let enqueuedAt: CFTimeInterval
        let isGenerated: Bool
    }
    private let link: CAMetalDisplayLink
    private let layer: CAMetalLayer
    private let renderer: DisplayRenderSlot
    private let queueClock: () -> CFTimeInterval
    private var slots = PresentationSlots<Sample>()
    private var currentRate: DisplayRate
    private var mode: DisplayPacingMode = .fixed
    private var lastPresentedAt: CFTimeInterval?
    private var confirmedSnapshot: SnapshotState?
    private var unpresentedFrames: (frame: CapturedFrame, reference: CapturedFrame)?
    var snapshotState: SnapshotState? {
        if let confirmedSnapshot { return confirmedSnapshot }
        guard let frames = unpresentedFrames else { return nil }
        let size = layer.drawableSize
        return SnapshotState(frame: frames.frame, reference: frames.reference, options: compositeOptions(),
                             width: Int(size.width), height: Int(size.height))
    }
    private(set) var latestConfirmedPresentationLatencyMs: Double?
    private(set) var latestQueueAgeMs = 0.0
    var onConfirmedPresentationLatency: ((Double) -> Void)?
    private var visible = true
    private var epoch: UInt64 = 0
    private var stopped = false
    private var failure: (any Error)?
    private var transitionGraceUntil: CFTimeInterval = -Double.infinity
    private var consecutiveTransientErrors = 0
    private var consecutiveZeroPresentTimestamps = 0
    private var virtualPresentationClockActive = false
    private var intervalStart: CFTimeInterval?
    private var intervalCount = 0
    private var presentationFPS = 0.0
    private var skippedDrawables: UInt64 = 0
    private(set) var latestMeasurement: DisplayMeasurement?
    var compositeOptions: () -> CompositeOptions = { .init() }
    var didRender: ((PipelineTelemetrySnapshot) -> Void)?
    var didFail: ((any Error) -> Void)?
    var droppedFrames: UInt64 { slots.droppedFrames + slots.expiredFrames + skippedDrawables }

    var counters: DisplayPacingCounters {
        .init(pendingDiscarded: slots.droppedFrames, notPresented: skippedDrawables,
              deferredSubmissions: 0, expiredFrames: slots.expiredFrames)
    }

    init(layer: CAMetalLayer, renderer: DisplayRenderSlot, rate: DisplayRate,
         queueClock: @escaping () -> CFTimeInterval = CACurrentMediaTime) {
        self.queueClock = queueClock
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
        if lastPresentedAt == nil { unpresentedFrames = (frame, original) }
        guard visible else { return }
        let now = queueClock()
        let samples = generated.map {
            Sample(frame: $0, original: reference, telemetry: telemetry, enqueuedAt: now, isGenerated: true)
        }
        let source = Sample(frame: frame, original: original, telemetry: telemetry, enqueuedAt: now, isGenerated: false)
        slots.enqueueGroup(generated: samples, original: source, enqueuedAt: now)
    }

    func stop() {
        guard !stopped else { return }
        stopped = true
        confirmedSnapshot = nil
        unpresentedFrames = nil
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

    /// Invoked on cross-display moves, backing-scale updates, or layer pixel-format flips.
    /// Drops stale queued frames and opens a brief recovery window for transient drawable blips
    /// without discarding the last confirmed onscreen snapshot.
    func notifyScreenTransition() {
        guard !stopped else { return }
        slots.discardPending()
        epoch &+= 1
        lastPresentedAt = nil
        intervalStart = nil
        intervalCount = 0
        transitionGraceUntil = queueClock() + 0.75
        consecutiveTransientErrors = 0
        consecutiveZeroPresentTimestamps = 0
        virtualPresentationClockActive = false
    }

    private func resetInterval() {
        if let confirmedSnapshot {
            unpresentedFrames = (confirmedSnapshot.frame, confirmedSnapshot.reference)
            self.confirmedSnapshot = nil
        }
        latestConfirmedPresentationLatencyMs = nil
        latestQueueAgeMs = 0
        lastPresentedAt = nil
        epoch &+= 1
        intervalStart = nil
        intervalCount = 0
        presentationFPS = 0
        consecutiveZeroPresentTimestamps = 0
        virtualPresentationClockActive = false
    }

    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        guard !stopped, visible, !slots.inFlight, slots.depth > 0 else { return }
        let drawable = update.drawable
        let options = compositeOptions()
        let size = layer.drawableSize
        let width = drawable.texture.width, height = drawable.texture.height
        guard drawable.texture.pixelFormat == options.color.pixelFormat,
              width == Int(size.width), height == Int(size.height) else { return }
        let now = queueClock()
        slots.expireStale(now: now, maxAge: currentRate.maxStaleAge, framePeriod: currentRate.framePeriod)
        guard let sample = slots.begin() else { return }
        latestQueueAgeMs = (now - sample.enqueuedAt) * 1000
        let snapshot = SnapshotState(frame: sample.frame, reference: sample.original, options: options,
                                     width: width, height: height)
        let submissionEpoch = epoch
        drawable.addPresentedHandler { [weak self, isGenerated = sample.isGenerated] presented in
            let time = presented.presentedTime
            Task { @MainActor in
                guard let self, !self.stopped, submissionEpoch == self.epoch else { return }
                self.didPresent(snapshot, isGenerated: isGenerated, at: time)
            }
        }
        let slot = DrawableSlot(drawable: drawable, residency: layer.residencySet)
        do {
            try renderer.submit(sample.frame, originalReference: sample.original, options: options,
                                output: drawable.texture, slot: slot) { result in
                Task { @MainActor in
                    // Retire even stale submissions before telemetry or failure callbacks.
                    self.slots.finish()
                    do {
                        let measured = try result.get()
                        guard !self.stopped, submissionEpoch == self.epoch else { return }
                        self.consecutiveTransientErrors = 0
                        self.rendered(measured, sample: sample)
                    } catch {
                        self.handleSubmissionError(error, submissionEpoch: submissionEpoch)
                    }
                }
            }
        } catch {
            slots.finish()
            handleSubmissionError(error, submissionEpoch: submissionEpoch)
        }
    }

    private func handleSubmissionError(_ error: any Error, submissionEpoch: UInt64) {
        guard !stopped else { return }
        // Ignore stale errors from a pre-transition submission.
        if submissionEpoch != epoch { return }
        if queueClock() <= transitionGraceUntil && consecutiveTransientErrors < 3 {
            consecutiveTransientErrors += 1
            skippedDrawables += 1
            slots.discardPending()
            resetInterval()
            return
        }
        fail(error)
    }

    func didPresent(_ snapshot: SnapshotState, isGenerated: Bool, at time: CFTimeInterval) {
        let effectiveTime: CFTimeInterval
        let hasHardwareTimestamp: Bool
        if time > 0 {
            consecutiveZeroPresentTimestamps = 0
            virtualPresentationClockActive = false
            effectiveTime = time
            hasHardwareTimestamp = true
        } else if virtualPresentationClockActive {
            effectiveTime = queueClock()
            hasHardwareTimestamp = false
        } else {
            consecutiveZeroPresentTimestamps += 1
            if consecutiveZeroPresentTimestamps < 4 {
                skippedDrawables += 1
                return
            }
            // Virtual displays (e.g. OpenDisplay CGVirtualDisplay) never supply hardware
            // scanout timestamps (presentedTime == 0 on every callback). Roll back the
            // probe window's false drops and track presentation FPS via callback time.
            virtualPresentationClockActive = true
            let rollback = UInt64(consecutiveZeroPresentTimestamps - 1)
            skippedDrawables = skippedDrawables >= rollback ? skippedDrawables - rollback : 0
            lastPresentedAt = nil
            effectiveTime = queueClock()
            hasHardwareTimestamp = false
        }
        guard effectiveTime > (lastPresentedAt ?? 0) else { return }
        lastPresentedAt = effectiveTime
        confirmedSnapshot = snapshot
        unpresentedFrames = nil
        recordPresentation(effectiveTime)

        guard hasHardwareTimestamp else { return }
        let capture = snapshot.frame.captureHostTimeNs
        guard !isGenerated, capture > 1_000_000_000 else { return }
        let ageMs = (effectiveTime - Double(capture) / 1e9) * 1000
        guard (0.0..<5_000.0).contains(ageMs) else { return }
        latestConfirmedPresentationLatencyMs = ageMs
        onConfirmedPresentationLatency?(ageMs)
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
                                   totalMs: t.timings.totalMs + (queueClock() - sample.enqueuedAt) * 1000)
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

import Foundation
import VaelisCapture
import VaelisCore
import VaelisFlow

func nowNS() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func elapsedMS(_ start: UInt64) -> Double { Double(nowNS() - start) / 1e6 }

struct PresentationBatch: Sendable {
    let original: CapturedFrame
    let generated: [CapturedFrame]
    let cadence: CadenceMode
    let captureFPS: Double
    let sourceContentFPS: Double
    let interpolatedFPS: Double
    let captureDrops: UInt64
    let admissionDrops: UInt64
    let lumaMeanAbsDiff: Double?
    var drops: UInt64 { captureDrops + admissionDrops }
    let timings: FrameTimings
    let admissionNS: UInt64
}

// Capture never waits for inference or display. Two admitted pairs can execute
// concurrently; only delivery waits for the preceding pair (PTS order).
actor VaelisPipelineRunner {
    typealias Sink = @Sendable (PresentationBatch) async throws -> Void
    let source: any FrameSource
    let pipeline: AsyncFlowPipeline?
    let detector: GPUCadenceDetector?
    let options: Options
    private var tail: Task<Void, Never>?
    private var fallbackController = FastMotionFallbackController()
    private var fastMotionFallback: Bool
    private var maxDisplayHz: Int = 120
    private var generatedSinceSample = 0
    private var active = 0
    // Includes in-flight pairs, ordered completions and the current sink call.
    private var outstanding = 0
    private var rejectedSlots: UInt64 = 0
    // Count only generated slots lost to exhausted GPU leases, separately
    // from batches rejected at ingress. This counter advances in sink order.
    private var unavailableSlots: UInt64 = 0
    private var failure: (any Error)?
    private(set) var maximumDepth = 0

    init(context: Metal4Context, options: Options) async throws {
        self.options = options
        fastMotionFallback = options.controls.fastMotionFallback
        if options.mode == "synthetic" {
            source = try Synthetic4KFrameSource(context: context, cadence: options.cadence,
                                                width: options.width, height: options.height, ringSize: 10)
        } else {
            source = UVCFrameSource(context: context, deviceNameOrUID: options.device, width: options.width,
                                    height: options.height, fps: options.fps, pixelFormat: options.format, colorRange: options.range,
                                    transport: options.transport,
                                    restoration: options.controls.restoration,
                                    precision: options.controls.precision, ditherRemoval: options.controls.ditherRemoval)
        }
        if options.backend == .passthrough {
            detector = nil
            pipeline = nil
            return
        }
        detector = try GPUCadenceDetector(context: context)
        pipeline = try await AsyncFlowPipeline(estimator: options.estimator(context),
                                               warper: Metal4FrameWarper(context: context, slotCount: max(6, options.multiplier.rawValue * 3)))
        await pipeline?.setHUDProtection(options.protection)
    }

    func setFastMotionFallback(_ enabled: Bool) {
        fastMotionFallback = enabled
        fallbackController.reset()
    }

    func setMaxDisplayHz(_ hz: Int) {
        maxDisplayHz = max(30, hz)
    }

    func run(pairLimit: Int? = nil, sink: @escaping Sink) async throws {
        fallbackController.reset()
        generatedSinceSample = 0
        try await source.start()
        do {
            try await consume(pairLimit: pairLimit, sink: sink)
            await source.stop()
            await tail?.value
            tail = nil
            if let failure { throw failure }
        } catch {
            await source.stop()
            await tail?.value
            tail = nil
            throw error
        }
    }

    /// Release compute capacity before waiting on ordered delivery. Pair wall starts
    /// at admission, so executor wake latency cannot disappear from the measured gate.
    private func compute(_ first: CapturedFrame?, _ current: CapturedFrame, multiplier: InterpolationMultiplier, admittedAt start: UInt64) async throws
        -> (frames: [CapturedFrame], timings: FrameTimings)? {
        defer { active -= 1 }
        guard let first, let pipeline else { return nil }
        let result: (frames: [CapturedFrame], timings: FrameTimings)
        if FlowTrace.enabled {
            result = try await FlowTrace.$index.withValue(current.frameIndex) {
                FlowTrace.mark("admit", Double(start) / 1e9)
                return try await pipeline.frames(previous: first, current: current, multiplier: multiplier)
            }
        } else {
            result = try await pipeline.frames(previous: first, current: current, multiplier: multiplier)
        }
        return (result.frames, FrameTimings(flowMs: result.timings.flowMs, warpMs: result.timings.warpMs,
                                           metalFXMs: 0, totalMs: elapsedMS(start), flowHealth: result.timings.flowHealth))
    }

    private func consume(pairLimit: Int?, sink: @escaping Sink) async throws {
        var previous: CapturedFrame?, distinct: CapturedFrame?
        var consecutiveDuplicates = 0
        var accepted = 0, captured = 0, uniqueCaptured = 0
        var clock = nowNS(), fps = 0.0, contentFPS = 0.0, interpFPS = 0.0, lastPair = nowNS()
        var captureLoss: UInt64 = 0
        while let current = try await source.nextFrame() {
            try Task.checkCancellation()
            if let failure { throw failure }
            captured += 1
            let elapsed = elapsedMS(clock)
            if elapsed >= 500 {
                let scale = 1000.0 / elapsed
                fps = Double(captured) * scale
                contentFPS = Double(uniqueCaptured) * scale
                interpFPS = Double(generatedSinceSample) * scale
                clock = nowNS()
                captured = 0
                uniqueCaptured = 0
                generatedSinceSample = 0
            }
            if FlowTrace.enabled { print("capture,\(current.frameIndex),\(Double(current.captureHostTimeNs)/1e9),\(FlowTrace.now)") }
            if let previous, current.frameIndex > previous.frameIndex {
                captureLoss += current.frameIndex - previous.frameIndex - 1
            }
            guard let detector else {
                uniqueCaptured += 1
                previous = current
                try await sink(PresentationBatch(original: current, generated: [], cadence: .unknown, captureFPS: fps,
                    sourceContentFPS: contentFPS, interpolatedFPS: 0,
                    captureDrops: captureLoss, admissionDrops: 0, lumaMeanAbsDiff: nil,
                    timings: FrameTimings(flowMs: 0, warpMs: 0, metalFXMs: 0, totalMs: 0),
                    admissionNS: nowNS()))
                continue
            }
            let decision = try await detector.evaluate(previous: previous, current: current)
            if !decision.isDuplicateOfPrevious { uniqueCaptured += 1 }
            if FlowTrace.enabled { print("decision,\(current.frameIndex),\(decision.mode),\(FlowTrace.now)") }
            previous = current
            if let pairLimit, accepted < pairLimit, elapsedMS(lastPair) > 60_000 {
                throw VaelisError.gpuExecutionFailed("No qualifying \(options.cadence.rawValue) pair admitted in 60 seconds")
            }
            consecutiveDuplicates = decision.isDuplicateOfPrevious ? min(3, consecutiveDuplicates + 1) : 0
            // Only the first repeat of a 30-in-60 pair has a replacement
            // midpoint. Present subsequent live menu/cursor frames without flow.
            if decision.mode == .fps30In60 && consecutiveDuplicates == 1 { continue }
            if decision.mode == .fps40In120 && (1...2).contains(consecutiveDuplicates) { continue }
            // At 120 Hz, duplicate pairs signify 60 Hz content; unique input
            // slots already fill a 120 Hz display without generated frames.
            let cadence: CadenceMode
            if decision.mode == .fps40In120 { cadence = .fps40In120 }
            else if options.fastTransport { cadence = decision.mode == .fps30In60 ? .fps60Native : .unknown }
            else if options.mode == "uvc", options.fps <= 30.1, decision.mode == .fps60Native { cadence = .fps30In60 }
            else { cadence = decision.mode }
            let cappedTo60 = pairLimit == nil && maxDisplayHz < 119
            let activeMultiplier: InterpolationMultiplier = (cappedTo60 && cadence == .fps30In60) ? .x2 : options.multiplier(for: cadence)
            let nativeHighRate = options.fastTransport && cadence == .unknown
            let targetLimited = pairLimit == nil && (options.suppressesLiveInterpolation(for: cadence)
                || (cappedTo60 && (cadence == .fps60Native || cadence == .fps40In120 || options.fastTransport)))
            let first = !nativeHighRate && !targetLimited && !decision.isSceneCut && decision.shouldInterpolate ? distinct : nil
            distinct = current
            if pairLimit != nil && (first == nil || decision.mode != options.cadence) { continue }
            let count = first == nil ? 1 : activeMultiplier.rawValue
            if decision.isSceneCut && (active >= 2 || outstanding >= 4) {
                await tail?.value // deliver the new shot in order rather than reject it
            }
            guard active < 2, outstanding < 4 else {
                if FlowTrace.enabled { print("reject,\(current.frameIndex),\(active),\(outstanding)") }
                rejectedSlots += UInt64(count)
                continue
            }
            active += 1
            outstanding += 1
            maximumDepth = max(maximumDepth, active)
            let prior = tail, start = nowNS(), rate = fps, srcRate = contentFPS, genRate = interpFPS
            let captureDrops = captureLoss, admissionDrops = rejectedSlots
            tail = Task(priority: .high) {
                defer { outstanding -= 1 }
                do {
                    let result: (frames: [CapturedFrame], timings: FrameTimings)?
                    do {
                        result = try await compute(first, current, multiplier: activeMultiplier, admittedAt: start)
                    } catch FlowCapacityError.busy where pairLimit == nil {
                        // A late display/recording consumer can still own warp surfaces.
                        // Keep the live original; headless measurements must never substitute.
                        result = nil
                    }
                    await prior?.value
                    guard failure == nil else { return }
                    if result == nil, first != nil { unavailableSlots += UInt64(count - 1) }
                    // Decide only after FIFO retirement: compute can finish out of order.
                    // Benchmarks measure every generated phase regardless of display policy.
                    if decision.isSceneCut { fallbackController.reset() }
                    var generated = result?.frames ?? []
                    if fastMotionFallback, pairLimit == nil, let metrics = result?.timings.flowHealth,
                       fallbackController.shouldFallback(metrics: metrics) {
                        generated = []
                    }
                    generatedSinceSample += generated.count
                    try await sink(PresentationBatch(
                        original: current, generated: generated, cadence: cadence, captureFPS: rate,
                        sourceContentFPS: srcRate, interpolatedFPS: genRate,
                        captureDrops: captureDrops, admissionDrops: admissionDrops + unavailableSlots, lumaMeanAbsDiff: decision.lumaMeanAbsDiff,
                        timings: result?.timings ?? FrameTimings(flowMs: 0, warpMs: 0, metalFXMs: 0, totalMs: 0),
                        admissionNS: start))
                } catch {
                    // Keep the FIFO completion chain intact even on GPU failure.
                    await prior?.value
                    if failure == nil { failure = error }
                }
            }
            if first != nil {
                lastPair = start
                accepted += 1
                if pairLimit == accepted { break }
            }
        }
    }
}

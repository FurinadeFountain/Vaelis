import Foundation
import Metal
import VaelisCore

/// Submit independent pairs concurrently. Suspension during inference and warp
/// releases the actor; admission never waits or queues stale video.
public actor AsyncFlowPipeline {
    public let estimator: any FlowEstimator
    public let warper: any FrameWarper
    public let slotCount: Int
    private var inFlight = 0
    private let listener = MTLSharedEventListener()

    public init(estimator: any FlowEstimator, warper: any FrameWarper, slotCount: Int = 2) throws {
        guard slotCount > 0 else { throw VaelisError.metal4SetupFailed("Pipeline requires at least one slot") }
        self.estimator = estimator
        self.warper = warper
        self.slotCount = slotCount
    }

    /// Returns false for injected, non-Metal warpers without HUD support.
    @discardableResult
    public func setHUDProtection(_ config: HUDProtectionConfig) async -> Bool {
        guard let metal = warper as? Metal4FrameWarper else { return false }
        await metal.setHUDProtection(config)
        return true
    }

    public func midpoint(previous: CapturedFrame, current: CapturedFrame) async throws
        -> (frame: CapturedFrame, timings: FrameTimings) {
        guard inFlight < slotCount else { throw FlowCapacityError.busy }
        inFlight += 1
        defer { inFlight -= 1 }
        let start = DispatchTime.now().uptimeNanoseconds
        if let fused = estimator as? any WarpEncodingEstimator, let warp = warper as? Metal4FrameWarper {
            let result = try await fused.execute(previous: previous, current: current, warper: warp)
            guard case let .midpoint(frame, flowMs, warpMs, health) = result else { throw VaelisError.gpuExecutionFailed("Missing fused midpoint") }
            return (frame, FrameTimings(flowMs: flowMs, warpMs: warpMs, metalFXMs: 0, totalMs: Self.elapsed(start), flowHealth: health))
        }
        let (estimate, flowMs) = try await estimatePair(previous, current)
        let warpStart = DispatchTime.now().uptimeNanoseconds
        let frame: CapturedFrame, warpMs: Double
        var health: FlowHealthMetrics?
        if let timed = warper as? Metal4FrameWarper {
            (frame, warpMs, health) = try await timed.measuredFrame(previous: previous, current: current, estimate: estimate, timestep: 0.5)
        } else {
            frame = try await warper.midpoint(previous: previous, current: current, estimate: estimate)
            await waitForReadiness(frame.readyPoint)
            warpMs = Self.elapsed(warpStart)
        }
        return (frame, FrameTimings(flowMs: flowMs, warpMs: warpMs, metalFXMs: 0, totalMs: Self.elapsed(start), flowHealth: health))
    }

    public func frames(previous: CapturedFrame, current: CapturedFrame, multiplier: InterpolationMultiplier) async throws
        -> (frames: [CapturedFrame], timings: FrameTimings) {
        if multiplier == .x2 {
            let (frame, timings) = try await midpoint(previous: previous, current: current)
            return ([frame], timings)
        }
        guard let metal = warper as? Metal4FrameWarper else {
            throw VaelisError.invalidFrame("Multi-phase interpolation requires Metal4FrameWarper")
        }
        guard inFlight < slotCount else { throw FlowCapacityError.busy }
        inFlight += 1
        defer { inFlight -= 1 }
        let start = DispatchTime.now().uptimeNanoseconds
        let (estimate, flowMs) = try await estimatePair(previous, current)
        let (frames, warpMs, health) = try await metal.measuredFrames(previous: previous, current: current, estimate: estimate,
                                                           timesteps: multiplier.timesteps)
        return (frames, FrameTimings(flowMs: flowMs, warpMs: warpMs, metalFXMs: 0, totalMs: Self.elapsed(start), flowHealth: health))
    }

    private func estimatePair(_ previous: CapturedFrame, _ current: CapturedFrame) async throws -> (FlowEstimate, Double) {
        if let timed = estimator as? any TimedFlowEstimator {
            return try await timed.timedEstimate(previous: previous, current: current)
        }
        let start = DispatchTime.now().uptimeNanoseconds
        let estimate = try await estimator.estimate(previous: previous, current: current)
        await waitForReadiness(estimate.readyPoint)
        return (estimate, Self.elapsed(start))
    }

    private static func elapsed(_ start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }

    // Custom stages expose only readiness, not command-buffer timestamps.
    // Their elapsed time is host-observed completion latency, not GPU busy time.
    private func waitForReadiness(_ point: GPUReadyPoint?) async {
        guard let point, point.event.signaledValue < point.value else { return }
        await withCheckedContinuation { done in
            point.event.notify(listener, atValue: point.value) { _, _ in done.resume() }
        }
    }
}

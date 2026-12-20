import Metal
import VaelisCore

enum StageResult: Sendable {
    case estimate(FlowEstimate, flowMs: Double)
    case frames([CapturedFrame], flowMs: Double, warpMs: Double, health: FlowHealthMetrics)
}

protocol WarpEncodingEstimator: TimedFlowEstimator {
    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper?) async throws -> StageResult
    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper, timesteps: [Float]) async throws -> StageResult
}

extension WarpEncodingEstimator {
    func timedEstimate(previous: CapturedFrame, current: CapturedFrame) async throws -> (FlowEstimate, Double) {
        let result = try await execute(previous: previous, current: current, warper: nil)
        guard case let .estimate(field, ms) = result else { throw VaelisError.gpuExecutionFailed("Missing flow output") }
        return (field, ms)
    }

    // The monolithic estimators have only one free argument table in their
    // final submission. Keep midpoint fusion and batch their other phases.
    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper, timesteps: [Float]) async throws -> StageResult {
        if timesteps == [0.5] { return try await execute(previous: previous, current: current, warper: warper) }
        let (field, ms) = try await timedEstimate(previous: previous, current: current)
        let batch = try await warper.measuredFrames(previous: previous, current: current, estimate: field, timesteps: timesteps)
        guard let health = batch.health else { throw VaelisError.invalidFrame("No warp phases") }
        return .frames(batch.frames, flowMs: ms, warpMs: batch.gpuMs, health: health)
    }
}

/// Fused consumers never reference these textures beyond retirement. Standalone
/// clients get views that independently lease the backing; retaining either view
/// prevents overwrite even across subsequent calls.
final class WarpTail {
    private(set) var fields: EstimateOutput
    private weak var publishedFlow: (any MTLTexture)?
    private weak var publishedMask: (any MTLTexture)?
    private let counters: any MTL4CounterHeap
    private let ticksPerSecond: Double
    var leased: Bool { publishedFlow != nil || publishedMask != nil }

    init(device: any MTLDevice, spec: FlowModelSpec) throws {
        fields = try EstimateOutput(spec, device: device)
        let descriptor = MTL4CounterHeapDescriptor()
        descriptor.type = .timestamp
        descriptor.count = 2
        counters = try device.makeCounterHeap(descriptor: descriptor)
        ticksPerSecond = Double(device.queryTimestampFrequency())
    }

    func prepare(_ slot: FlowSlot, table: Int) throws {
        if leased {
            fields = try EstimateOutput(fields.spec, device: slot.device)
            publishedFlow = nil
            publishedMask = nil
        }
        fields.bind(slot, table: table)
    }

    func encode(_ warper: Metal4FrameWarper, previous: CapturedFrame, current: CapturedFrame,
                midpoint: CapturedFrame, slot: FlowSlot, table: Int) throws {
        try encode(warper, previous: previous, current: current, frames: [midpoint], timesteps: [0.5], slot: slot, table: table)
    }

    func encode(_ warper: Metal4FrameWarper, previous: CapturedFrame, current: CapturedFrame,
                frames: [CapturedFrame], timesteps: [Float], slot: FlowSlot, table: Int) throws {
        slot.commands.writeTimestamp(counterHeap: counters, index: 0)
        try warper.encode(previous: previous, current: current, spec: fields.spec, flow: fields.flow,
                          mask: fields.mask, timesteps: timesteps, frames: frames, slot: slot, table: table, after: .dispatch)
        slot.commands.writeTimestamp(counterHeap: counters, index: 1)
    }

    func result(_ point: GPUReadyPoint, midpoint: CapturedFrame?, stageMs: Double, slot: FlowSlot) throws -> StageResult {
        try result(point, frames: midpoint.map { [$0] }, stageMs: stageMs, slot: slot)
    }

    func result(_ point: GPUReadyPoint, frames: [CapturedFrame]?, stageMs: Double, slot: FlowSlot) throws -> StageResult {
        guard let frames else {
            guard let flow = fields.flow.makeTextureView(pixelFormat: .rgba16Float),
                  let mask = fields.mask.makeTextureView(pixelFormat: .r16Float) else {
                throw VaelisError.metal4SetupFailed("Cannot lease packed field views")
            }
            publishedFlow = flow
            publishedMask = mask
            return try .estimate(FlowEstimate(spec: fields.spec, flow: flow, mask: mask, readyPoint: point), flowMs: stageMs)
        }
        guard ticksPerSecond > 0, let data = try counters.resolveCounterRange(0..<2), data.count == 16 else {
            throw VaelisError.gpuExecutionFailed("Missing warp timestamps")
        }
        let begin = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let end = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt64.self) }
        guard begin > 0, end >= begin else { throw VaelisError.gpuExecutionFailed("Invalid warp timestamps") }
        let ms = Double(end - begin) * 1000 / ticksPerSecond
        return .frames(frames, flowMs: stageMs - ms, warpMs: ms, health: slot.flowHealth)
    }
}

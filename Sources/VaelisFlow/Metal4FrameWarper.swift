import Synchronization
import Metal
import VaelisCore

public actor Metal4FrameWarper: FrameWarper {
    private final class Entry {
        var slot: FlowSlot?
        let texture: any MTLTexture
        weak var lease: CapturedFrame?
        var running = false
        weak var preparedFlow: (any MTLTexture)?
        weak var preparedMask: (any MTLTexture)?
        var preparedPoint: GPUReadyPoint?
        var preparedShape: FlowShape?

        func hasPreparedMask(for field: FlowEstimate) -> Bool {
            guard let prior = preparedPoint, let point = field.readyPoint else { return false }
            return preparedShape == field.spec.shape && preparedFlow === field.flow && preparedMask === field.mask
                && prior.event === point.event && prior.value == point.value
        }

        init(_ device: any MTLDevice, _ spec: FlowModelSpec) throws {
            texture = try makeTexture(device, .rgba16Float, spec.width, spec.height)
        }
    }

    private let queue: any MTL4CommandQueue
    private let device: any MTLDevice
    private let prepareBoundaryMask, warp, warpRGB, warpNV12: any MTLComputePipelineState
    private let protection: Mutex<HUDProtectionParams>
    private let capacity: Int
    private var ring: [Entry] = []
    private var cursor = 0

    public init(context: Metal4Context, slotCount: Int = 6, hudProtection: HUDProtectionConfig = .disabled) throws {
        guard slotCount > 0 else { throw VaelisError.metal4SetupFailed("Warper requires at least one output slot") }
        queue = try context.device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
        protection = Mutex(HUDProtectionParams(hudProtection))
        capacity = slotCount
        device = context.device
        let kernels = try Kernels(context)
        prepareBoundaryMask = try kernels.pipeline("prepareBoundaryMask")
        warp = try kernels.pipeline("warp", warpKind: .max)
        warpRGB = try kernels.pipeline("warp", warpKind: 0)
        warpNV12 = try kernels.pipeline("warp", warpKind: 1)
    }

    public func setHUDProtection(_ config: HUDProtectionConfig) async {
        let next = HUDProtectionParams(config)
        protection.withLock { $0 = next }
    }

    public func midpoint(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate) async throws -> CapturedFrame {
        try await timedMidpoint(previous: previous, current: current, estimate: estimate).frame
    }

    /// GPU time excludes encoder setup, callback delivery, and upstream readiness waits.
    public func timedMidpoint(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate) async throws
        -> (frame: CapturedFrame, gpuMs: Double) {
        try await timedFrame(previous: previous, current: current, estimate: estimate, timestep: 0.5)
    }

    public func timedFrame(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate, timestep: Float) async throws
        -> (frame: CapturedFrame, gpuMs: Double) {
        let result = try await measuredFrame(previous: previous, current: current, estimate: estimate, timestep: timestep)
        return (result.frame, result.gpuMs)
    }

    func measuredFrame(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate, timestep: Float) async throws
        -> (frame: CapturedFrame, gpuMs: Double, health: FlowHealthMetrics) {
        guard timestep > 0 && timestep < 1 else { throw VaelisError.invalidFrame("Warp timestep must be in (0, 1)") }
        let spec = estimate.spec
        try validate(previous, spec, device)
        try validate(current, spec, device)
        guard current.presentationTimeNs > previous.presentationTimeNs,
              estimate.flow.device.registryID == device.registryID,
              estimate.readyPoint?.event.device?.registryID ?? device.registryID == device.registryID else {
            throw VaelisError.invalidFrame("Warper requires increasing PTS and same-device flow")
        }
        let entry = try acquire(spec)
        entry.running = true
        defer {
            entry.running = false
            withExtendedLifetime((previous, current, estimate)) {}
        }
        let slot = try entry.slot ?? FlowSlot(device, tables: 1, queue: queue)
        entry.slot = slot
        // Multiple presentation phases may reuse the same immutable estimate.
        // An unversioned or freshly packed field always rebuilds its bounds.
        let reuseMask = entry.hasPreparedMask(for: estimate)
        entry.preparedPoint = nil
        slot.begin()
        defer {
            // A retired (or aborted) warp must not pin leased output views
            // in an idle residency set until the next use of this warp slot.
            slot.resources.removeAllocation(estimate.flow)
            slot.resources.removeAllocation(estimate.mask)
            slot.resources.commit()
        }
        do {
            try encode(previous: previous, current: current, spec: spec, flow: estimate.flow, mask: estimate.mask,
                       timestep: timestep, into: entry.texture, slot: slot, table: 0, after: [], reuseMask: reuseMask)
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (point, ms) = try await slot.finish(waits: [previous.readyPoint, current.readyPoint, estimate.readyPoint])
        entry.preparedFlow = estimate.flow
        entry.preparedMask = estimate.mask
        entry.preparedShape = estimate.spec.shape
        entry.preparedPoint = estimate.readyPoint
        return (try frame(previous, current, entry, point, timestep: timestep), ms, slot.flowHealth)
    }

    /// GPU time is the sum over all phases. Outputs independently lease their textures.
    public func timedFrames(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate, timesteps: [Float]) async throws
        -> (frames: [CapturedFrame], gpuMs: Double) {
        let result = try await measuredFrames(previous: previous, current: current, estimate: estimate, timesteps: timesteps)
        return (result.frames, result.gpuMs)
    }

    func measuredFrames(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate, timesteps: [Float]) async throws
        -> (frames: [CapturedFrame], gpuMs: Double, health: FlowHealthMetrics?) {
        var last: Float = 0
        for t in timesteps {
            guard t > last && t < 1 else { throw VaelisError.invalidFrame("Warp timesteps must increase within (0, 1)") }
            last = t
        }
        var frames: [CapturedFrame] = []
        var health: FlowHealthMetrics?
        var totalMs: Double = 0
        for t in timesteps {
            let (frame, ms, metrics) = try await measuredFrame(previous: previous, current: current, estimate: estimate, timestep: t)
            health = metrics
            frames.append(frame)
            totalMs += ms
        }
        return (frames, totalMs, health)
    }

    func reserve(previous: CapturedFrame, current: CapturedFrame, spec: FlowModelSpec, point: GPUReadyPoint) throws -> CapturedFrame {
        try validate(previous, spec, device)
        try validate(current, spec, device)
        guard current.presentationTimeNs > previous.presentationTimeNs else { throw VaelisError.invalidFrame("Non-increasing PTS") }
        return try frame(previous, current, acquire(spec), point, timestep: 0.5)
    }

    private func frame(_ previous: CapturedFrame, _ current: CapturedFrame, _ entry: Entry,
                       _ point: GPUReadyPoint, timestep: Float) throws -> CapturedFrame {
        let interval = current.presentationTimeNs - previous.presentationTimeNs
        let pts = previous.presentationTimeNs + UInt64((Double(interval) * Double(timestep)).rounded())
        let frame = try CapturedFrame(texture: entry.texture, presentationTimeNs: pts,
                                      captureHostTimeNs: current.captureHostTimeNs, frameIndex: current.frameIndex,
                                      colorRange: current.colorRange, readyPoint: point)
        entry.lease = frame
        return frame
    }

    nonisolated func encode(previous: CapturedFrame, current: CapturedFrame, spec: FlowModelSpec,
                            flow: any MTLTexture, mask: any MTLTexture, timestep: Float, into output: any MTLTexture,
                            slot: FlowSlot, table: Int, after stages: MTLStages, reuseMask: Bool = false) throws {
        let grid = Grid(spec, previous, current, timestep: timestep)
        let pipeline: any MTLComputePipelineState
        switch (grid.kind0, grid.kind1) {
        case (0, 0): pipeline = warpRGB
        case (1, 1): pipeline = warpNV12
        default: pipeline = warp
        }
        try slot.constant(grid, table: table, index: 0)
        let hud = protection.withLock { $0 }.nativeBounds(width: spec.width, height: spec.height)
        try slot.constant(hud, table: table, index: 1)
        slot.bind(previous, table: table, index: 0)
        slot.bind(current, table: table, index: 2)
        slot.bind(flow, table: table, index: 4)
        slot.bind(mask, table: table, index: 5)
        slot.bind(output, table: table, index: 6)
        let packed = try slot.boundaryMask(width: spec.shape.contentWidth, height: spec.shape.contentHeight)
        slot.bind(packed, table: table, index: 7)
        if !reuseMask {
            slot.beginFlowHealth(table: table)
            try slot.dispatch(prepareBoundaryMask, table: table, width: packed.width, height: packed.height, after: stages)
        }
        // For static detection each 32-lane SIMD covers an 8×4 neighborhood.
        let group = hud.guardEnabled != 0 ? MTLSize(width: 8, height: 32, depth: 1)
                                          : MTLSize(width: 32, height: 8, depth: 1)
        try slot.dispatch(pipeline, table: table, width: spec.width, height: spec.height, after: reuseMask ? stages : .dispatch, group: group)
    }

    private func acquire(_ spec: FlowModelSpec) throws -> Entry {
        for i in ring.indices {
            let index = (cursor + i) % ring.count
            let entry = ring[index]
            guard !entry.running, entry.lease == nil else { continue }
            if entry.texture.width != spec.width || entry.texture.height != spec.height {
                ring[index] = try Entry(device, spec)
            }
            cursor = (index + 1) % ring.count
            return ring[index]
        }
        guard ring.count < capacity else { throw FlowCapacityError.busy }
        let entry = try Entry(device, spec)
        ring.append(entry)
        return entry
    }
}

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
        warp = try kernels.pipeline("warp", constant: .max)
        warpRGB = try kernels.pipeline("warp", constant: 0)
        warpNV12 = try kernels.pipeline("warp", constant: 1)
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
        let result = try await batch(previous, current, estimate, [timestep])
        return (result.frames[0], result.gpuMs, result.health)
    }

    /// GPU time covers the whole submission. Each output independently leases its texture.
    public func timedFrames(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate, timesteps: [Float]) async throws
        -> (frames: [CapturedFrame], gpuMs: Double) {
        let result = try await measuredFrames(previous: previous, current: current, estimate: estimate, timesteps: timesteps)
        return (result.frames, result.gpuMs)
    }

    func measuredFrames(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate, timesteps: [Float]) async throws
        -> (frames: [CapturedFrame], gpuMs: Double, health: FlowHealthMetrics?) {
        if timesteps.isEmpty { return ([], 0, nil) }
        let result = try await batch(previous, current, estimate, timesteps)
        return (result.frames, result.gpuMs, result.health)
    }

    var standaloneMaskPasses: Int { ring.reduce(0) { $0 + ($1.slot?.boundaryMaskPasses ?? 0) } }

    private func batch(_ previous: CapturedFrame, _ current: CapturedFrame, _ estimate: FlowEstimate, _ timesteps: [Float]) async throws
        -> (frames: [CapturedFrame], gpuMs: Double, health: FlowHealthMetrics) {
        guard estimate.flow.device.registryID == device.registryID,
              estimate.readyPoint?.event.device?.registryID ?? device.registryID == device.registryID else {
            throw VaelisError.invalidFrame("Warper requires same-device flow")
        }
        let entries = try acquireBatch(previous, current, estimate.spec, timesteps)
        defer {
            for entry in entries { entry.running = false }
            withExtendedLifetime((previous, current, estimate)) {}
        }
        let owner = entries[0]
        if (owner.slot?.tables.count ?? 0) < entries.count {
            owner.slot = try FlowSlot(device, tables: max(3, entries.count), queue: queue)
            owner.preparedPoint = nil
        }
        guard let slot = owner.slot else { throw VaelisError.metal4SetupFailed("Missing warp slot") }
        let frames = try zip(entries, timesteps).map { try frame(previous, current, $0, slot.nextPoint, timestep: $1) }
        let reuseMask = owner.hasPreparedMask(for: estimate)
        owner.preparedPoint = nil
        slot.begin()
        defer { slot.releaseDynamicResources() }
        do {
            try encode(previous: previous, current: current, spec: estimate.spec, flow: estimate.flow, mask: estimate.mask,
                       timesteps: timesteps, frames: frames, slot: slot, table: 0, after: [], reuseMask: reuseMask)
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (_, ms) = try await slot.finish(waits: [previous.readyPoint, current.readyPoint, estimate.readyPoint])
        owner.preparedFlow = estimate.flow
        owner.preparedMask = estimate.mask
        owner.preparedShape = estimate.spec.shape
        owner.preparedPoint = estimate.readyPoint
        return (frames, ms, slot.flowHealth)
    }

    private func acquireBatch(_ previous: CapturedFrame, _ current: CapturedFrame,
                              _ spec: FlowModelSpec, _ timesteps: [Float]) throws -> [Entry] {
        try validate(previous, spec, device)
        try validate(current, spec, device)
        guard current.presentationTimeNs > previous.presentationTimeNs, !timesteps.isEmpty else {
            throw VaelisError.invalidFrame("Warp requires increasing PTS and at least one phase")
        }
        var last: Float = 0
        for t in timesteps {
            guard t > last && t < 1 else { throw VaelisError.invalidFrame("Warp timesteps must increase within (0, 1)") }
            last = t
        }
        guard timesteps.count <= capacity else { throw FlowCapacityError.busy }
        var entries: [Entry] = []
        do {
            for _ in timesteps {
                let entry = try acquire(spec)
                entry.running = true
                entries.append(entry)
            }
            return entries
        } catch {
            for entry in entries { entry.running = false }
            throw error
        }
    }

    func reserve(previous: CapturedFrame, current: CapturedFrame, spec: FlowModelSpec, point: GPUReadyPoint) throws -> CapturedFrame {
        try reserve(previous: previous, current: current, spec: spec, point: point, timesteps: [0.5])[0]
    }

    // Hand off protection from running flags to the estimator's strong frame
    // leases before leaving this actor. No frame is published before feedback.
    func reserve(previous: CapturedFrame, current: CapturedFrame, spec: FlowModelSpec, point: GPUReadyPoint,
                 timesteps: [Float]) throws -> [CapturedFrame] {
        let entries = try acquireBatch(previous, current, spec, timesteps)
        defer { for entry in entries { entry.running = false } }
        return try zip(entries, timesteps).map { try frame(previous, current, $0, point, timestep: $1) }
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
                            flow: any MTLTexture, mask: any MTLTexture, timesteps: [Float], frames: [CapturedFrame],
                            slot: FlowSlot, table: Int, after stages: MTLStages, reuseMask: Bool = false) throws {
        guard !frames.isEmpty, timesteps.count == frames.count, table + frames.count <= slot.tables.count else {
            throw VaelisError.metal4SetupFailed("Warp requires one argument table per phase")
        }
        var grid = Grid(spec, previous, current)
        let pipeline: any MTLComputePipelineState
        switch (grid.kind0, grid.kind1) {
        case (0, 0): pipeline = warpRGB
        case (1, 1): pipeline = warpNV12
        default: pipeline = warp
        }
        let packed = try slot.boundaryMask(width: spec.shape.contentWidth, height: spec.shape.contentHeight)
        let hud = protection.withLock { $0 }.nativeBounds(width: spec.width, height: spec.height)
        // The mask pass and first warp share an immutable table. No argument
        // or constant is rewritten after the encoder starts referencing it.
        for i in frames.indices {
            let t = table + i
            grid.timestep = timesteps[i]
            try slot.constant(grid, table: t, index: 0)
            try slot.constant(hud, table: t, index: 1)
            slot.bind(previous, table: t, index: 0)
            slot.bind(current, table: t, index: 2)
            slot.bind(flow, table: t, index: 4)
            slot.bind(mask, table: t, index: 5)
            slot.bind(frames[i].textures[0], table: t, index: 6)
            slot.bind(packed, table: t, index: 7)
        }
        let encoder = try slot.computeEncoder(after: stages)
        defer { encoder.endEncoding() }
        if !reuseMask {
            slot.beginFlowHealth(table: table)
            slot.dispatch(prepareBoundaryMask, table: table, width: packed.width, height: packed.height, encoder: encoder)
            encoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
        }
        // For static detection each 32-lane SIMD covers an 8×4 neighborhood.
        let group = hud.guardEnabled != 0 ? MTLSize(width: 8, height: 32, depth: 1)
                                          : MTLSize(width: 32, height: 8, depth: 1)
        for i in frames.indices {
            slot.dispatch(pipeline, table: table + i, width: spec.width, height: spec.height, encoder: encoder, group: group)
        }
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

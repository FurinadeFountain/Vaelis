import Foundation
import Metal
import VaelisCore

/// The six learned subgraphs share immutable models. Each admitted pair owns
/// its ANE endpoints and command storage until the final feedback callback.
public actor ANEHybridFlowEstimator: WarpEncodingEstimator {
    // Keep ANE prediction dispatch and Metal command commits on a dedicated
    // userInteractive executor so macOS keeps host transitions off E-cores.
    private let executionQueue = DispatchSerialQueue(label: "Vaelis.ANEHybrid", qos: .userInteractive)
    public nonisolated var unownedExecutor: UnownedSerialExecutor { executionQueue.asUnownedSerialExecutor() }

    public let backend: FlowBackend = .aneHybrid
    public let spec: FlowModelSpec
    private let device: any MTLDevice
    private let models: [HybridModel]
    private let prep: FlowPreprocessor
    private let pack: any MTLComputePipelineState
    private let prepare, accumulate: [any MTLComputePipelineState]
    private var scratches: ScratchPool<Scratch>
    private var outputs: [OutputSlot] = []
    private var cache: [PackedFrame]
    private(set) var encodedFrameCount = 0

    private struct FrameKey: Equatable {
        let index, pts, host: UInt64
        let textures: [UInt64]
        init(_ frame: CapturedFrame) {
            index = frame.frameIndex
            pts = frame.presentationTimeNs
            host = frame.captureHostTimeNs
            textures = frame.textures.map { $0.gpuResourceID._impl }
        }
    }

    // Actor-owned, LRU ordered. Reserve both endpoints before suspending so
    // (B,C) can join a pending B even while (A,B) is still encoding A. A
    // producer publishes only after packFeatures feedback, never after ML alone.
    private final class PackedFrame {
        let rgb, features: any MTLTexture
        weak var source: CapturedFrame?
        var key: FrameKey?
        var users = 0
        var completion: Result<Void, Error>?
        var waiters: [CheckedContinuation<Void, Error>] = []

        init(_ spec: FlowModelSpec, device: any MTLDevice) throws {
            rgb = try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight)
            features = try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight)
        }

        func complete(_ result: Result<Void, Error>) {
            guard completion == nil else { return }
            if case .failure = result { source = nil }
            completion = result
            for waiter in waiters { waiter.resume(with: result) }
            waiters.removeAll(keepingCapacity: true)
        }
    }

    private func claim(_ frame: CapturedFrame) throws -> (entry: PackedFrame, producer: Bool) {
        let key = FrameKey(frame)
        let match = cache.firstIndex { $0.source === frame && $0.key == key }
        guard let index = match ?? cache.firstIndex(where: { $0.users == 0 }) else { throw FlowCapacityError.busy }
        let entry = cache.remove(at: index)
        cache.append(entry)
        if match == nil {
            entry.source = frame
            entry.key = key
            entry.completion = nil
        }
        entry.users += 1
        return (entry, match == nil)
    }

    private func waitForPack(_ entry: PackedFrame) async throws {
        if let result = entry.completion { return try result.get() }
        try await withCheckedThrowingContinuation { entry.waiters.append($0) }
    }

    private struct Block {
        let input: HybridInputBuffer
        let prediction: HybridPrediction
        init(_ model: HybridModel, device: any MTLDevice) throws {
            input = try HybridInputBuffer(device: device, shape: model.module.input.shape)
            prediction = try HybridPrediction(model, input: input.array, device: device)
        }
    }

    private final class Scratch {
        let slot: FlowSlot
        let image: SurfacePlane
        let encoder: HybridPrediction
        let blocks: [Block]
        let flows: [any MTLTexture]
        var fusedTail: WarpTail?

        init(_ models: [HybridModel], device: any MTLDevice, spec: FlowModelSpec, cache: [PackedFrame]) throws {
            slot = try FlowSlot(device, tables: 4)
            image = try SurfacePlane(device: device, shape: spec.shape, channels: 3)
            encoder = try HybridPrediction(models[0], input: image.array, device: device)
            blocks = try models.dropFirst().map { try Block($0, device: device) }
            flows = try (0..<2).map { _ in try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight) }
            var fixed: [any MTLAllocation] = [image.texture, encoder.output.texture, flows[0], flows[1]]
            for frame in cache { fixed += [frame.rgb, frame.features] }
            for block in blocks { fixed += [block.input.buffer, block.prediction.output.texture] }
            fixed.append(try slot.boundaryMask(width: spec.shape.contentWidth, height: spec.shape.contentHeight))
            try slot.installStaticResources(fixed)
        }
    }

    // Standalone leases are bounded independently of scratch reuse. A fused
    // tail never needs a published view and cannot overwrite either lease.
    private final class OutputSlot {
        let tail: WarpTail
        var reserved = false
        init(_ spec: FlowModelSpec, device: any MTLDevice) throws {
            tail = try WarpTail(device: device, spec: spec)
        }
    }

    private func reserveOutput() throws -> OutputSlot {
        if let free = outputs.first(where: { !$0.reserved && !$0.tail.leased }) {
            free.reserved = true
            return free
        }
        guard outputs.count < scratches.capacity else { throw FlowCapacityError.busy }
        let output = try OutputSlot(spec, device: device)
        output.reserved = true
        outputs.append(output)
        return output
    }

    public init(context: Metal4Context, spec: FlowModelSpec, package: URL,
                cache: CoreMLModelCache = CoreMLModelCache(), slotCount: Int = 2) async throws {
        self.spec = spec
        device = context.device
        scratches = try ScratchPool(capacity: slotCount)
        models = try await HybridModel.load(package, spec: spec, cache: cache)
        prep = try FlowPreprocessor(Kernels(context))
        let kernels = try Kernels(context, source: ANEHybridShaders.source, name: "VaelisANEHybrid")
        pack = try kernels.pipeline("packFeatures")
        prepare = try HybridModel.factors.map { factor in
            try factor == 1 ? kernels.pipeline("prepareBlock4") : kernels.pipeline("prepareBlock", constant: UInt32(factor))
        }
        accumulate = try HybridModel.factors.map { try kernels.pipeline("accumulateFlow", constant: UInt32($0)) }
        self.cache = try (0..<(2 * slotCount)).map { _ in try PackedFrame(spec, device: context.device) }
    }

    public func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        try await timedEstimate(previous: previous, current: current).0
    }

    public func timedEstimate(previous: CapturedFrame, current: CapturedFrame) async throws -> (FlowEstimate, Double) {
        let result = try await execute(previous: previous, current: current, warper: nil)
        guard case let .estimate(field, ms) = result else { throw VaelisError.gpuExecutionFailed("Missing hybrid estimate") }
        return (field, ms)
    }

    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper?) async throws -> StageResult {
        try await run(previous, current, warper: warper, timesteps: [0.5])
    }

    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper, timesteps: [Float]) async throws -> StageResult {
        try await run(previous, current, warper: warper, timesteps: timesteps)
    }

    private func run(_ previous: CapturedFrame, _ current: CapturedFrame, warper: Metal4FrameWarper?, timesteps: [Float]) async throws -> StageResult {
        let start = FlowTrace.now
        try validate(previous, spec, device)
        try validate(current, spec, device)
        let scratch = try scratches.acquire { try Scratch(models, device: device, spec: spec, cache: cache) }
        let slot = scratch.slot
        defer {
            slot.releaseDynamicResources()
            scratches.release(scratch)
            withExtendedLifetime((previous, current)) {}
        }
        let output: OutputSlot?
        let tail: WarpTail
        if warper != nil {
            output = nil
            tail = try scratch.fusedTail ?? WarpTail(device: device, spec: spec)
            scratch.fusedTail = tail
        } else {
            let free = try reserveOutput()
            output = free
            tail = free.tail
        }
        defer { output?.reserved = false }

        let first = try claim(previous)
        defer { first.entry.users -= 1 }
        let second = try claim(current)
        defer { second.entry.users -= 1 }
        var trace = FlowTrace.enabled ? Trace() : nil
        do {
            var pending: PackedFrame?
            if first.producer {
                try await encode(previous, scratch: scratch, packFirst: nil, trace: &trace)
                pending = first.entry
            }
            if second.producer {
                try await encode(current, scratch: scratch, packFirst: pending, trace: &trace)
                pending = second.entry
            }
            // Work on our independent input before waiting for another pair.
            // A repeated endpoint within this pair is packed just once.
            if !first.producer { try await waitForPack(first.entry) }
            if !second.producer && second.entry !== first.entry { try await waitForPack(second.entry) }
            for (i, block) in scratch.blocks.enumerated() {
                slot.begin()
                do {
                    if i == 0, let pending { try packEncoded(pending, scratch: scratch) }
                    if (1...3).contains(i) { try update(i - 1, scratch: scratch, fields: tail.fields) }
                    try prepareInput(i, scratch: scratch, first: first.entry, second: second.entry,
                                     barrier: i == 0 ? pending != nil : i != 4)
                } catch {
                    slot.commands.endCommandBuffer()
                    throw error
                }
                _ = try await slot.finish(waits: [], publishReadyPoint: false)
                if i == 0 { pending?.complete(.success(())) }
                trace?.begin()
                try block.prediction.run()
                trace?.endBlock(i)
            }
        } catch {
            if first.producer { first.entry.complete(.failure(error)) }
            if second.producer { second.entry.complete(.failure(error)) }
            throw error
        }

        let frames = try await warper?.reserve(previous: previous, current: current, spec: spec,
                                               point: slot.nextPoint, timesteps: timesteps)
        slot.begin()
        do {
            try update(4, scratch: scratch, fields: tail.fields)
            if let warper, let frames {
                try tail.encode(warper, previous: previous, current: current, frames: frames,
                                timesteps: timesteps, slot: slot, table: 1)
            }
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (point, _) = try await slot.finish(waits: [previous.readyPoint, current.readyPoint])
        let total = (FlowTrace.now - start) * 1000
        let result = try tail.result(point, frames: frames, stageMs: total, slot: slot)
        trace?.report(result, total: total, hit: !first.producer)
        return result
    }

    private func encode(_ frame: CapturedFrame, scratch: Scratch, packFirst: PackedFrame?, trace: inout Trace?) async throws {
        let slot = scratch.slot
        slot.begin()
        do {
            if let packFirst { try packEncoded(packFirst, scratch: scratch) }
            try prep.encode(frame, spec: spec, into: .surface(scratch.image), slot: slot, table: 1,
                            after: packFirst == nil ? [] : .dispatch)
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        _ = try await slot.finish(waits: [frame.readyPoint], publishReadyPoint: false)
        packFirst?.complete(.success(()))
        trace?.begin()
        try scratch.encoder.run()
        trace?.endEncoder()
        encodedFrameCount += 1
    }

    private func packEncoded(_ frame: PackedFrame, scratch: Scratch) throws {
        let slot = scratch.slot
        for (index, texture) in [scratch.image.texture, scratch.encoder.output.texture, frame.rgb, frame.features].enumerated() {
            slot.bind(texture, table: 0, index: index)
        }
        try slot.dispatch(pack, table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
    }

    private func prepareInput(_ i: Int, scratch: Scratch, first: PackedFrame, second: PackedFrame, barrier: Bool) throws {
        let slot = scratch.slot, block = scratch.blocks[i], factor = HybridModel.factors[i]
        let prev = max(0, i - 1)
        // Block 4 reads the s=4 field and reconstructs s=2 in registers.
        let flow = scratch.flows[i == 4 ? 0 : prev % 2]
        for (index, texture) in [first.rgb, second.rgb, first.features, second.features,
                                 flow, scratch.blocks[prev].prediction.output.texture].enumerated() {
            slot.bind(texture, table: 1, index: index)
        }
        if i == 4 { slot.bind(scratch.flows[1], table: 1, index: 6) }
        slot.bind(block.input.buffer, table: 1, index: 0)
        try slot.constant(block.input.rowElements, table: 1, index: 1)
        try slot.dispatch(prepare[i], table: 1, width: spec.shape.paddedWidth/factor,
                          height: spec.shape.paddedHeight/factor, after: barrier ? .dispatch : [])
    }

    private func update(_ index: Int, scratch: Scratch, fields: EstimateOutput) throws {
        let slot = scratch.slot
        slot.bind(scratch.blocks[index].prediction.output.texture, table: 0, index: 0)
        slot.bind(scratch.flows[(index + 1) % 2], table: 0, index: 1)
        slot.bind(index == 4 ? fields.flow : scratch.flows[index % 2], table: 0, index: 2)
        if index == 4 { slot.bind(fields.mask, table: 0, index: 3) }
        try slot.dispatch(accumulate[index], table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
    }

    private struct Trace {
        var start = 0.0, enc = 0.0
        var blocks = [Double](repeating: 0, count: 5)
        mutating func begin() { start = FlowTrace.now }
        mutating func endEncoder() { enc += (FlowTrace.now - start) * 1000 }
        mutating func endBlock(_ i: Int) { blocks[i] = (FlowTrace.now - start) * 1000 }
        func report(_ result: StageResult, total: Double, hit: Bool) {
            let warp: Double
            if case let .frames(_, _, ms, _) = result { warp = ms } else { warp = 0 }
            // Wall remainder includes prep/pack, GPU feedback, cache waits and host scheduling.
            let glue = total - enc - blocks.reduce(0, +) - warp
            let times = [enc] + blocks + [glue, warp, total]
            let names = ["enc", "b0", "b1", "b2", "b3", "b4", "glue", "warp", "total"]
            let fields = zip(names, times).map { $0 + "=" + String(format: "%.3f", $1) }
            print("hybrid,\(FlowTrace.index),hit=\(hit ? 1 : 0)," + fields.joined(separator: ","))
        }
    }
}

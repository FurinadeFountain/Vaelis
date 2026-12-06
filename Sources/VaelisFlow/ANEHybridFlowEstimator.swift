import Metal
import VaelisCore

/// The six learned subgraphs share cached immutable models. Each admitted
/// pair owns its ANE endpoints and Metal command storage until completion.
public actor ANEHybridFlowEstimator: TimedFlowEstimator {
    public let backend: FlowBackend = .aneHybrid
    public let spec: FlowModelSpec
    private let device: any MTLDevice
    private let models: [HybridModel]
    private let prep: FlowPreprocessor
    private let pack, prepare, accumulate: any MTLComputePipelineState
    private var scratches: ScratchPool<Scratch>
    private let outputs: [OutputSlot]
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

    private struct PackedFrame {
        let rgb, features: any MTLTexture
        init(_ spec: FlowModelSpec, device: any MTLDevice) throws {
            rgb = try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight)
            features = try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight)
        }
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
        let packed: [PackedFrame]
        let blocks: [Block]
        let flows: [any MTLTexture]
        weak var lastFrame: CapturedFrame?
        var lastKey: FrameKey?
        var lastSlot = 0

        init(_ models: [HybridModel], device: any MTLDevice, spec: FlowModelSpec) throws {
            slot = try FlowSlot(device, tables: 2)
            image = try SurfacePlane(device: device, shape: spec.shape, channels: 3)
            encoder = try HybridPrediction(models[0], input: image.array, device: device)
            blocks = try models.dropFirst().map { try Block($0, device: device) }
            packed = try (0..<2).map { _ in try PackedFrame(spec, device: device) }
            flows = try (0..<2).map { _ in try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight) }
        }
    }

    /// Reserve during inference, then lease via independent texture views.
    /// Retaining either returned texture pins the backing, even after another estimate.
    private final class OutputSlot {
        let fields: EstimateOutput
        var reserved = false
        weak var flowLease: (any MTLTexture)?
        weak var maskLease: (any MTLTexture)?
        var available: Bool { !reserved && flowLease == nil && maskLease == nil }

        init(_ spec: FlowModelSpec, device: any MTLDevice) throws {
            fields = try EstimateOutput(spec, device: device)
        }

        func publish(_ point: GPUReadyPoint) throws -> FlowEstimate {
            guard let flow = fields.flow.makeTextureView(pixelFormat: .rgba16Float),
                  let mask = fields.mask.makeTextureView(pixelFormat: .r16Float) else {
                throw VaelisError.metal4SetupFailed("Cannot lease hybrid flow and mask")
            }
            flowLease = flow
            maskLease = mask
            return try FlowEstimate(spec: fields.spec, flow: flow, mask: mask, readyPoint: point)
        }
    }

    public init(context: Metal4Context, spec: FlowModelSpec, package: URL,
                cache: CoreMLModelCache = CoreMLModelCache(), slotCount: Int = 2) async throws {
        self.spec = spec
        device = context.device
        models = try await HybridModel.load(package, spec: spec, cache: cache)
        prep = try FlowPreprocessor(Kernels(context))
        let kernels = try Kernels(context, source: ANEHybridShaders.source, name: "VaelisANEHybrid")
        pack = try kernels.pipeline("packFeatures")
        prepare = try kernels.pipeline("prepareBlock")
        accumulate = try kernels.pipeline("accumulateFlow")
        scratches = try ScratchPool(capacity: slotCount)
        outputs = try (0..<slotCount).map { _ in try OutputSlot(spec, device: context.device) }
    }

    public func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        try await timedEstimate(previous: previous, current: current).0
    }

    public func timedEstimate(previous: CapturedFrame, current: CapturedFrame) async throws -> (FlowEstimate, Double) {
        let start = DispatchTime.now().uptimeNanoseconds
        try validate(previous, spec, device)
        try validate(current, spec, device)
        guard let output = outputs.first(where: \.available) else { throw FlowCapacityError.busy }
        let scratch = try scratches.acquire { try Scratch(models, device: device, spec: spec) }
        output.reserved = true
        defer {
            output.reserved = false
            scratches.release(scratch)
            withExtendedLifetime((previous, current)) {}
        }

        let hit = scratch.lastFrame === previous && scratch.lastKey == FrameKey(previous)
        let first = scratch.packed[scratch.lastSlot], second = scratch.packed[1 - scratch.lastSlot]
        scratch.lastFrame = nil
        if !hit {
            try await encode(previous, scratch: scratch)
        }
        // On a miss, pack A before overwriting the shared encoder input with B.
        try await encode(current, scratch: scratch, packFirst: hit ? nil : first)

        let slot = scratch.slot
        for (i, block) in scratch.blocks.enumerated() {
            let factor = HybridModel.factors[i]
            slot.begin()
            do {
                if i == 0 {
                    try packEncoded(second, scratch: scratch)
                } else {
                    try update(i - 1, scratch: scratch, output: output)
                }
                let table = 1
                let prev = max(0, i - 1)
                for (index, texture) in [first.rgb, second.rgb, first.features, second.features,
                                        scratch.flows[prev % 2], scratch.blocks[prev].prediction.output.texture].enumerated() {
                    slot.bind(texture, table: table, index: index)
                }
                slot.bind(block.input.buffer, table: table, index: 0)
                try slot.constant(SIMD2(UInt32(factor), block.input.rowElements), table: table, index: 1)
                try slot.dispatch(prepare, table: table, width: spec.shape.paddedWidth/factor,
                                  height: spec.shape.paddedHeight/factor, after: .dispatch)
            } catch {
                slot.commands.endCommandBuffer()
                throw error
            }
            _ = try await slot.finish(waits: [])
            try block.prediction.run()
        }
        slot.begin()
        do { try update(4, scratch: scratch, output: output) }
        catch { slot.commands.endCommandBuffer(); throw error }
        let (point, _) = try await slot.finish(waits: [])
        scratch.lastKey = FrameKey(current)
        scratch.lastFrame = current
        scratch.lastSlot = 1 - scratch.lastSlot
        let field = try output.publish(point)
        return (field, Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
    }

    private func encode(_ frame: CapturedFrame, scratch: Scratch, packFirst: PackedFrame? = nil) async throws {
        let slot = scratch.slot
        slot.begin()
        do {
            if let packFirst {
                try packEncoded(packFirst, scratch: scratch)
            }
            try prep.encode(frame, spec: spec, into: .surface(scratch.image), slot: slot, table: 1,
                            after: packFirst == nil ? [] : .dispatch)
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        _ = try await slot.finish(waits: [frame.readyPoint])
        try scratch.encoder.run()
        encodedFrameCount += 1
    }

    private func packEncoded(_ frame: PackedFrame, scratch: Scratch) throws {
        let slot = scratch.slot
        for (index, texture) in [scratch.image.texture, scratch.encoder.output.texture, frame.rgb, frame.features].enumerated() {
            slot.bind(texture, table: 0, index: index)
        }
        try slot.dispatch(pack, table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
    }

    private func update(_ index: Int, scratch: Scratch, output: OutputSlot) throws {
        let slot = scratch.slot
        let previous = scratch.flows[(index + 1) % 2]
        let next = index == 4 ? output.fields.flow : scratch.flows[index % 2]
        for (i, texture) in [scratch.blocks[index].prediction.output.texture, previous, next, output.fields.mask].enumerated() {
            slot.bind(texture, table: 0, index: i)
        }
        try slot.constant(UInt32(HybridModel.factors[index]), table: 0, index: 0)
        try slot.dispatch(accumulate, table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
    }
}

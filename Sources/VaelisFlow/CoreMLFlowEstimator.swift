// The SDK does not mark MLModel Sendable. Only its concurrent async prediction
// API leaves this actor; every prediction owns separate inputs and backings.
@preconcurrency import CoreML
import CoreVideo
import Metal
import VaelisCore

public actor CoreMLFlowEstimator: WarpEncodingEstimator {
    private final class Scratch {
        let tail: WarpTail
        let slot: FlowSlot
        let first, second, flow, mask: SurfacePlane
        let forward, reverse: MLDictionaryFeatureProvider
        // A capture lease is immutable. A weak identity hit permits reuse
        // without pinning a capture-ring entry or confusing recycled textures.
        weak var lastCurrent: CapturedFrame?
        var lastWasSecond = false
        let options: MLPredictionOptions
        init(_ device: any MTLDevice, spec: FlowModelSpec, queue: any MTL4CommandQueue) throws {
            let shape = spec.shape
            tail = try WarpTail(device: device, spec: spec)
            slot = try FlowSlot(device, tables: 2, queue: queue)
            first = try SurfacePlane(device: device, shape: shape, channels: 3)
            second = try SurfacePlane(device: device, shape: shape, channels: 3)
            flow = try SurfacePlane(device: device, shape: shape, channels: 4)
            mask = try SurfacePlane(device: device, shape: shape, channels: 1)
            forward = try MLDictionaryFeatureProvider(dictionary: ["img0": first.array, "img1": second.array])
            reverse = try MLDictionaryFeatureProvider(dictionary: ["img0": second.array, "img1": first.array])
            options = MLPredictionOptions()
            options.outputBackings = ["flow": flow.array, "mask": mask.array]
        }
    }

    public let spec: FlowModelSpec
    public let backend: FlowBackend
    private let model: MLModel
    private let device: any MTLDevice
    private let prep: FlowPreprocessor
    private let pack: any MTLComputePipelineState
    private let queue: any MTL4CommandQueue
    private var slots: ScratchPool<Scratch>

    public init(context: Metal4Context, spec: FlowModelSpec, package: URL, computeUnits: FlowComputeUnits,
                cache: CoreMLModelCache = CoreMLModelCache(), slotCount: Int = 2) async throws {
        queue = try context.device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
        self.spec = spec
        backend = .coreMLANE(computeUnits)
        model = try await cache.load(package: package, computeUnits: computeUnits)
        let description = model.modelDescription
        let inputs = description.inputDescriptionsByName, outputs = description.outputDescriptionsByName
        guard Set(inputs.keys) == Set(FlowModelSpec.inputNames), Set(outputs.keys) == Set(FlowModelSpec.outputNames) else {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: "Expected img0, img1 → flow, mask")
        }
        for (name, feature) in inputs.merging(outputs, uniquingKeysWith: { a, _ in a }) {
            let shape = name == "flow" ? spec.flowTensorShape : name == "mask" ? spec.maskTensorShape : spec.imageTensorShape
            guard let constraint = feature.multiArrayConstraint,
                  constraint.dataType == .float16, constraint.shape.map(\.intValue) == shape else {
                throw VaelisError.modelLoadFailed(url: package, diagnostics: "\(name) must be FP16 \(shape)")
            }
        }
        device = context.device
        let kernels = try Kernels(context)
        prep = try FlowPreprocessor(kernels)
        pack = try kernels.pipeline("packSurface")
        slots = try ScratchPool(capacity: slotCount)
    }

    public func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        try await timedEstimate(previous: previous, current: current).0
    }

    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper?) async throws -> StageResult {
        let scratch = try slots.acquire { try Scratch(device, spec: spec, queue: queue) }
        defer {
            slots.release(scratch)
            withExtendedLifetime((previous,current)) {}
        }
        let slot = scratch.slot
        let reusePrevious = scratch.lastCurrent === previous
        let reversed = reusePrevious && scratch.lastWasSecond
        scratch.lastCurrent = nil
        slot.begin()
        do {
            if !reusePrevious {
                try prep.encode(previous, spec: spec, into: .surface(scratch.first), slot: slot, table: 0)
            }
            try prep.encode(current, spec: spec, into: .surface(reversed ? scratch.first : scratch.second),
                            slot: slot, table: 1)
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (_, prepMs) = try await slot.finish(waits: [previous.readyPoint, current.readyPoint])
        scratch.lastCurrent = current
        scratch.lastWasSecond = !reversed
        let start = DispatchTime.now().uptimeNanoseconds
        let result: any MLFeatureProvider
        do {
            result = try await model.prediction(from: reversed ? scratch.reverse : scratch.forward, options: scratch.options)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw VaelisError.gpuExecutionFailed("Core ML prediction (\(backend)): \(error)")
        }
        let inferenceMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        for (name, plane) in [("flow", scratch.flow), ("mask", scratch.mask)] {
            let returned = result.featureValue(for: name)?.multiArrayValue
            guard returned === plane.array || (returned?.pixelBuffer != nil && returned?.pixelBuffer === plane.array.pixelBuffer) else {
                throw VaelisError.gpuExecutionFailed("Core ML did not use the requested \(name) IOSurface output")
            }
        }
        let midpoint = try await warper?.reserve(previous: previous, current: current, spec: spec, point: slot.nextPoint)
        slot.begin()
        do {
            try scratch.tail.prepare(slot, table: 0)
            slot.bind(scratch.flow.texture, table: 0, index: 2)
            slot.bind(scratch.mask.texture, table: 0, index: 3)
            try slot.dispatch(pack, table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
            if let warper, let midpoint {
                try scratch.tail.encode(warper, previous: previous, current: current, midpoint: midpoint, slot: slot, table: 1)
            }
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (point, packMs) = try await slot.finish(waits: [])
        if FlowTrace.enabled {
            print("coreml,\(FlowTrace.index),\(prepMs),\(inferenceMs),\(packMs)")
        }
        return try scratch.tail.result(point, midpoint: midpoint, stageMs: prepMs + inferenceMs + packMs, slot: slot)
    }
}

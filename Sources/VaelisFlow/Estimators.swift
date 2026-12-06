import Foundation
import Metal
import VaelisCore

protocol TimedFlowEstimator: FlowEstimator {
    func timedEstimate(previous: CapturedFrame, current: CapturedFrame) async throws -> (FlowEstimate, Double)
}

/// Actor-owned. Reserve before suspension; never allow a concurrent pair to
/// reuse mutable input/output tensors or the ML intermediates heap.
struct ScratchPool<Item> {
    let capacity: Int
    private var idle: [Item] = []
    private var live = 0

    init(capacity: Int) throws {
        guard capacity > 0 else { throw VaelisError.metal4SetupFailed("Flow requires at least one slot") }
        self.capacity = capacity
    }

    mutating func acquire(_ create: () throws -> Item) throws -> Item {
        if let slot = idle.popLast() { return slot }
        guard live < capacity else { throw FlowCapacityError.busy }
        let slot = try create()
        live += 1
        return slot
    }

    mutating func release(_ slot: Item) { idle.append(slot) }
}

struct EstimateOutput {
    let spec: FlowModelSpec
    let flow, mask: any MTLTexture
    init(_ spec: FlowModelSpec, device: any MTLDevice) throws {
        self.spec = spec
        flow = try makeTexture(device, .rgba16Float, spec.shape.paddedWidth, spec.shape.paddedHeight)
        mask = try makeTexture(device, .r16Float, spec.shape.paddedWidth, spec.shape.paddedHeight)
    }
    init(_ spec: FlowModelSpec, slot: FlowSlot, table: Int) throws {
        try self.init(spec, device: slot.device)
        bind(slot, table: table)
    }
    func bind(_ slot: FlowSlot, table: Int) {
        slot.bind(flow, table: table, index: 0)
        slot.bind(mask, table: table, index: 1)
    }
    func estimate(_ ready: GPUReadyPoint) throws -> FlowEstimate {
        try FlowEstimate(spec: spec, flow: flow, mask: mask, readyPoint: ready)
    }
}

public actor IdentityFlowEstimator: TimedFlowEstimator {
    public let backend: FlowBackend = .identitySynthetic
    public let spec: FlowModelSpec
    private let slot: FlowSlot
    private let fill: any MTLComputePipelineState
    private let offsets: SIMD4<Float>
    private let weight: Float
    private var cached: FlowEstimate?
    private var building = false

    /// Explicit backward offsets in model-grid pixels, not an inter-frame velocity.
    public init(context: Metal4Context, spec: FlowModelSpec, offsets: SIMD4<Float> = .zero, mask: Float = 0.5) throws {
        guard (0...1).contains(mask), (0..<4).allSatisfy({ Float16(offsets[$0]).isFinite }) else {
            throw VaelisError.invalidFrame("Invalid synthetic offsets/mask")
        }
        self.spec = spec
        self.offsets = offsets
        weight = mask
        slot = try FlowSlot(context.device, tables: 1)
        fill = try Kernels(context).pipeline("synthetic")
    }

    public func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        try await timedEstimate(previous: previous, current: current).0
    }

    func timedEstimate(previous: CapturedFrame, current: CapturedFrame) async throws -> (FlowEstimate, Double) {
        try validate(previous, spec, slot.device)
        try validate(current, spec, slot.device)
        if let cached { return (cached, 0) }
        guard !building else { throw FlowCapacityError.busy }
        building = true
        defer { building = false }
        slot.begin()
        let output: EstimateOutput
        do {
            output = try EstimateOutput(spec, slot: slot, table: 0)
            try slot.constant(offsets, table: 0, index: 1)
            try slot.constant(weight, table: 0, index: 2)
            try slot.dispatch(fill, table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (point, ms) = try await slot.finish(waits: [])
        let estimate = try output.estimate(point)
        cached = estimate
        return (estimate, ms)
    }
}

public actor Metal4MLFlowEstimator: WarpEncodingEstimator {
    // Metal lowers the ML graph synchronously inside queue.commit. Keep that
    // frame-deadline work off the cooperative executor shared with capture.
    private let executionQueue = DispatchSerialQueue(label: "Vaelis.MetalML", qos: .userInteractive)
    public nonisolated var unownedExecutor: UnownedSerialExecutor { executionQueue.asUnownedSerialExecutor() }

    private struct Scratch {
        let tail: WarpTail
        let slot: FlowSlot
        let tensors: [String: TensorPlane]
        let heap: any MTLHeap
        let networkResources: any MTLResidencySet

        init(_ device: any MTLDevice, spec: FlowModelSpec, heapSize: Int, indices: [String: Int], queue: any MTL4CommandQueue) throws {
            tail = try WarpTail(device: device, spec: spec)
            slot = try FlowSlot(device, tables: 5, queue: queue)
            tensors = try ["img0":3,"img1":3,"flow":4,"mask":1].mapValues {
                try TensorPlane(device: device, shape: spec.shape, channels: $0)
            }
            let desc = MTLHeapDescriptor()
            desc.size = max(heapSize, 1)
            desc.storageMode = .private
            guard let heap = device.makeHeap(descriptor: desc) else {
                throw VaelisError.metal4SetupFailed("ML intermediates heap allocation failed (\(heapSize) bytes)")
            }
            self.heap = heap
            // Bindings and heap never change for this scratch, even when two
            // predictions overlap. Commit their residency once per slot.
            networkResources = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
            networkResources.addAllocation(heap)
            for (name, plane) in tensors {
                networkResources.addAllocation(plane.tensor)
                slot.tables[2].setResource(plane.tensor.gpuResourceID, bufferIndex: indices[name]!)
            }
            networkResources.commit()
        }
    }

    public let backend: FlowBackend = .metal4ML
    public let spec: FlowModelSpec
    private let state: any MTL4MachineLearningPipelineState
    private let indices: [String:Int]
    private let prep: FlowPreprocessor
    private let pack: any MTLComputePipelineState
    private let queue: any MTL4CommandQueue
    private var slots: ScratchPool<Scratch>

    public init(context: Metal4Context, spec: FlowModelSpec, package: URL, slotCount: Int = 2) throws {
        queue = try context.device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
        self.spec = spec
        slots = try ScratchPool(capacity: slotCount)
        guard package.pathExtension == "mtlpackage", FileManager.default.fileExists(atPath: package.path) else {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: "Expected installed .mtlpackage")
        }
        do {
            let function = MTL4LibraryFunctionDescriptor()
            function.library = try context.device.makeLibrary(URL: package)
            function.name = "main"
            let desc = MTL4MachineLearningPipelineDescriptor()
            desc.machineLearningFunctionDescriptor = function
            let options = MTL4PipelineOptions()
            options.shaderReflection = [.bindingInfo, .bufferTypeInfo]
            desc.options = options
            state = try context.compiler.makeMachineLearningPipelineState(descriptor: desc)
        } catch {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: String(describing: error))
        }
        let shapes = ["img0":spec.imageTensorShape, "img1":spec.imageTensorShape,
                      "flow":spec.flowTensorShape, "mask":spec.maskTensorShape]
        var indices: [String:Int] = [:]
        for binding in state.reflection?.bindings ?? [] {
            guard let tensor = binding as? any MTLTensorBinding, let expected = shapes[binding.name],
                  tensor.tensorDataType == .float16, tensor.dimensions?.extents == Array(expected.reversed()),
                  (0..<4).contains(binding.index) else {
                throw VaelisError.modelLoadFailed(url: package, diagnostics: "Invalid FP16 tensor binding \(binding.name)")
            }
            indices[binding.name] = binding.index
        }
        guard indices.count == 4, Set(indices.values).count == 4 else {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: "Expected img0, img1, flow, mask")
        }
        self.indices = indices
        let kernels = try Kernels(context)
        prep = try FlowPreprocessor(kernels)
        pack = try kernels.pipeline("packTensor")
    }

    public func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        try await timedEstimate(previous: previous, current: current).0
    }

    func execute(previous: CapturedFrame, current: CapturedFrame, warper: Metal4FrameWarper?) async throws -> StageResult {
        let scratch = try slots.acquire { try Scratch(state.device, spec: spec, heapSize: state.intermediatesHeapSize, indices: indices, queue: queue) }
        defer {
            slots.release(scratch)
            withExtendedLifetime((previous,current)) {}
        }
        let slot = scratch.slot
        let midpoint = try await warper?.reserve(previous: previous, current: current, spec: spec, point: slot.nextPoint)
        slot.begin()
        do {
            try prep.encode(previous, spec: spec, into: .tensor(scratch.tensors["img0"]!), slot: slot, table: 0)
            try prep.encode(current, spec: spec, into: .tensor(scratch.tensors["img1"]!), slot: slot, table: 1)
            slot.commands.useResidencySet(scratch.networkResources)
            guard let encoder = slot.commands.makeMachineLearningCommandEncoder() else {
                throw VaelisError.metal4SetupFailed("Cannot create Metal ML encoder")
            }
            encoder.barrier(afterQueueStages: .dispatch, beforeStages: .machineLearning, visibilityOptions: [.device, .resourceAlias])
            encoder.setPipelineState(state)
            encoder.setArgumentTable(slot.tables[2])
            encoder.dispatchNetwork(intermediatesHeap: scratch.heap)
            encoder.endEncoding()

            try scratch.tail.prepare(slot, table: 3)
            slot.bind(scratch.tensors["flow"]!.buffer, table: 3, index: 1)
            slot.bind(scratch.tensors["mask"]!.buffer, table: 3, index: 2)
            try slot.dispatch(pack, table: 3, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight, after: .machineLearning)
            if let warper, let midpoint {
                try scratch.tail.encode(warper, previous: previous, current: current, midpoint: midpoint, slot: slot, table: 4)
            }
        } catch {
            slot.commands.endCommandBuffer()
            throw error
        }
        let (point, ms) = try await slot.finish(waits: [previous.readyPoint, current.readyPoint])
        return try scratch.tail.result(point, midpoint: midpoint, stageMs: ms, slot: slot)
    }
}

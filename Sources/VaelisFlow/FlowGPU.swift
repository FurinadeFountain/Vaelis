import Foundation
import Metal
import VaelisCore

public enum FlowCapacityError: Error, Sendable {
    /// Caller should count this pair as a drop, not enqueue it for a later retry.
    case busy
}

func validate(_ frame: CapturedFrame, _ spec: FlowModelSpec, _ device: any MTLDevice) throws {
    guard frame.width == spec.width, frame.height == spec.height,
          frame.textures.allSatisfy({ $0.device.registryID == device.registryID }),
          frame.readyPoint?.event.device?.registryID ?? device.registryID == device.registryID else {
        throw VaelisError.invalidFrame("Flow input must be \(spec.width)×\(spec.height) on \(device.name)")
    }
}

struct Grid {
    var native, content, padded: SIMD2<UInt32>
    var kind0, full0, kind1, full1: UInt32
    var timestep: Float
    var reserved: UInt32 = 0 // 48-byte constant block, mirrored in MSL.

    init(_ spec: FlowModelSpec, _ first: CapturedFrame, _ second: CapturedFrame? = nil, timestep: Float = 0.5) {
        func kind(_ frame: CapturedFrame) -> UInt32 {
            switch frame.pixelFormat {
            case .bgra8Unorm, .rgba16Float: return 0
            case .nv12VideoRange420v: return 1
            case .yuyv422yuvs:
                switch frame.textures[0].pixelFormat {
                case .gbgr422: return 2
                case .rgba8Unorm: return 3
                default: return 4  // CapturedFrame validates the full-width RG8 view.
                }
            }
        }
        native = SIMD2(UInt32(spec.width), UInt32(spec.height))
        content = SIMD2(UInt32(spec.shape.contentWidth), UInt32(spec.shape.contentHeight))
        padded = SIMD2(UInt32(spec.shape.paddedWidth), UInt32(spec.shape.paddedHeight))
        kind0 = kind(first)
        full0 = first.colorRange == .fullRange ? 1 : 0
        kind1 = second.map(kind) ?? 0
        full1 = second?.colorRange == .fullRange ? 1 : 0
        self.timestep = timestep
    }
}

func makeTexture(_ device: any MTLDevice, _ format: MTLPixelFormat, _ width: Int, _ height: Int) throws -> any MTLTexture {
    if FlowTrace.enabled { FlowTrace.mark("texBegin") }
    defer { if FlowTrace.enabled { FlowTrace.mark("texEnd") } }
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    desc.usage = [.shaderRead, .shaderWrite]
    desc.storageMode = .private
    guard let result = device.makeTexture(descriptor: desc) else {
        throw VaelisError.metal4SetupFailed("Cannot allocate \(width)×\(height) \(format) texture")
    }
    return result
}

struct Kernels: Sendable {
    let context: Metal4Context
    let library: any MTLLibrary

    init(_ context: Metal4Context, source: String = FlowShaders.source, name: String = "VaelisFlow") throws {
        self.context = context
        library = try context.makeLibrary(source: source, name: name)
    }

    func pipeline(_ name: String, constant: UInt32? = nil) throws -> any MTLComputePipelineState {
        let fn = MTL4LibraryFunctionDescriptor()
        fn.library = library
        fn.name = name
        let desc = MTL4ComputePipelineDescriptor()
        if var constant {
            let constants = MTLFunctionConstantValues()
            constants.setConstantValue(&constant, type: .uint, index: 0)
            let specialized = MTL4SpecializedFunctionDescriptor()
            specialized.functionDescriptor = fn
            specialized.constantValues = constants
            desc.computeFunctionDescriptor = specialized
        } else {
            desc.computeFunctionDescriptor = fn
        }
        do {
            return try context.compiler.makeComputePipelineState(descriptor: desc, compilerTaskOptions: nil)
        } catch {
            throw VaelisError.shaderCompilationFailed(name: name, diagnostics: String(describing: error))
        }
    }
}

// Slots may share their owning actor's private queue. Wait/commit/signal run
// without suspension on that actor; allocators and event values remain per slot.
final class FlowSlot {
    let device: any MTLDevice
    let queue: any MTL4CommandQueue
    let allocator: any MTL4CommandAllocator
    let commands: any MTL4CommandBuffer
    let resources: any MTLResidencySet
    private var staticResources: (any MTLResidencySet)?
    let event: any MTLSharedEvent
    let tables: [any MTL4ArgumentTable]
    private var packedBoundaryMask: (any MTLTexture)?
    private let healthCounts: any MTLBuffer
    private let submission: [any MTL4CommandBuffer]
    private var sequence: UInt64 = 0
    // Each argument table is immutable while its encoded dispatch is in flight.
    // Constants occupy disjoint slices, rewritten only after slot feedback.
    private let constants: any MTLBuffer
    private static let constantStride = 256

    init(_ device: any MTLDevice, tables count: Int, queue sharedQueue: (any MTL4CommandQueue)? = nil) throws {
        self.device = device
        if FlowTrace.enabled, sharedQueue == nil { FlowTrace.mark("queueCreate") }
        queue = try sharedQueue ?? device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
        allocator = try device.makeCommandAllocator(descriptor: MTL4CommandAllocatorDescriptor())
        resources = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        guard let cmd = device.makeCommandBuffer(), let event = device.makeSharedEvent(),
              let healthCounts = device.makeBuffer(length: 16, options: .storageModeShared),
              let constants = device.makeBuffer(length: count * 4 * Self.constantStride, options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Cannot allocate flow command buffer, event or constants")
        }
        self.healthCounts = healthCounts
        submission = [cmd]
        commands = cmd
        self.event = event
        self.constants = constants
        let desc = MTL4ArgumentTableDescriptor()
        desc.maxBufferBindCount = 4
        desc.maxTextureBindCount = 8
        tables = try (0..<count).map { _ in try device.makeArgumentTable(descriptor: desc) }
    }

    // Each in-flight command slot owns its scratch. Standalone and fused
    // warps share this path; preparing the mask needs no host synchronization.
    func boundaryMask(width: Int, height: Int) throws -> any MTLTexture {
        if let packedBoundaryMask, packedBoundaryMask.width == width, packedBoundaryMask.height == height {
            return packedBoundaryMask
        }
        let texture = try makeTexture(device, .rg16Float, width, height)
        packedBoundaryMask = texture
        return texture
    }

    private(set) var boundaryMaskPasses = 0

    func beginFlowHealth(table: Int) {
        boundaryMaskPasses += 1
        healthCounts.contents().storeBytes(of: SIMD4<UInt32>.zero, as: SIMD4<UInt32>.self)
        bind(healthCounts, table: table, index: 2)
    }

    // Only read after completion feedback, before the slot returns to its pool.
    var flowHealth: FlowHealthMetrics {
        let counts = healthCounts.contents().load(as: SIMD4<UInt32>.self)
        let total = Float(max(counts.x, 1))
        return FlowHealthMetrics(extremeMotionFraction: Float(counts.y) / total,
                                 collapseFraction: Float(counts.z) / total)
    }

    var nextPoint: GPUReadyPoint { GPUReadyPoint(event: event, value: sequence + 1) }

    // Install once, before the first submission. Never add capture or output leases here.
    func installStaticResources(_ allocations: [any MTLAllocation]) throws {
        let set = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        set.addAllocation(constants)
        set.addAllocation(healthCounts)
        for allocation in allocations { set.addAllocation(allocation) }
        set.commit()
        staticResources = set
    }

    func begin() {
        allocator.reset()
        if resources.allocationCount > 0 { resources.removeAllAllocations() }
        commands.beginCommandBuffer(allocator: allocator)
        if let staticResources {
            commands.useResidencySet(staticResources)
        } else {
            resources.addAllocation(constants)
        }
    }

    func releaseDynamicResources() {
        resources.removeAllAllocations()
        resources.commit()
    }

    func constant<T: BitwiseCopyable>(_ value: T, table: Int, index: Int) throws {
        guard MemoryLayout<T>.stride <= Self.constantStride, (0..<4).contains(index) else {
            throw VaelisError.metal4SetupFailed("Flow shader constants exceed their argument slot")
        }
        let offset = (table * 4 + index) * Self.constantStride
        constants.contents().storeBytes(of: value, toByteOffset: offset, as: T.self)
        tables[table].setAddress(constants.gpuAddress + UInt64(offset), index: index)
    }

    func bind(_ texture: any MTLTexture, table: Int, index: Int) {
        if staticResources?.containsAllocation(texture) != true { resources.addAllocation(texture) }
        tables[table].setTexture(texture.gpuResourceID, index: index)
    }

    func bind(_ buffer: any MTLBuffer, table: Int, index: Int) {
        if staticResources?.containsAllocation(buffer) != true { resources.addAllocation(buffer) }
        tables[table].setAddress(buffer.gpuAddress, index: index)
    }

    func bind(_ frame: CapturedFrame, table: Int, index: Int) {
        bind(frame.textures[0], table: table, index: index)
        if frame.textures.count == 1 {
            tables[table].setTexture(frame.textures[0].gpuResourceID, index: index + 1)
        } else {
            bind(frame.textures[1], table: table, index: index + 1)
        }
    }

    func dispatch(_ pipeline: any MTLComputePipelineState, table: Int, width: Int, height: Int,
                  after stages: MTLStages = [],
                  group: MTLSize = MTLSize(width: 32, height: 8, depth: 1)) throws {
        let encoder = try computeEncoder(after: stages)
        dispatch(pipeline, table: table, width: width, height: height, encoder: encoder, group: group)
        encoder.endEncoding()
    }

    func computeEncoder(after stages: MTLStages) throws -> any MTL4ComputeCommandEncoder {
        guard let encoder = commands.makeComputeCommandEncoder() else {
            throw VaelisError.metal4SetupFailed("Cannot create compute encoder")
        }
        if !stages.isEmpty {
            encoder.barrier(afterQueueStages: stages, beforeStages: .dispatch, visibilityOptions: [.device, .resourceAlias])
        }
        return encoder
    }

    func dispatch(_ pipeline: any MTLComputePipelineState, table: Int, width: Int, height: Int,
                  encoder: any MTL4ComputeCommandEncoder,
                  group: MTLSize = MTLSize(width: 32, height: 8, depth: 1)) {
        encoder.setComputePipelineState(pipeline)
        encoder.setArgumentTable(tables[table])
        encoder.dispatchThreads(threadsPerGrid: MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: group)
    }

    // The ordinary publishing overload retains a nonoptional point for callers.
    func finish(waits: [GPUReadyPoint?], isolation: isolated (any Actor)? = #isolation) async throws -> (GPUReadyPoint, Double) {
        let (point, ms) = try await finish(waits: waits, publishReadyPoint: true, isolation: isolation)
        guard let point else { throw VaelisError.gpuExecutionFailed("Missing flow ready point") }
        return (point, ms)
    }

    func finish(waits: [GPUReadyPoint?], publishReadyPoint: Bool = true,
                isolation: isolated (any Actor)? = #isolation) async throws -> (GPUReadyPoint?, Double) {
        // Purely static hybrid stages need no dynamic residency set.
        if resources.allocationCount > 0 {
            resources.commit()
            commands.useResidencySet(resources)
        }
        commands.endCommandBuffer()
        let point = publishReadyPoint ? nextPoint : nil
        if let point { sequence = point.value }
        let duration: Double = try await withCheckedThrowingContinuation { continuation in
            let options = MTL4CommitOptions()
            let index = FlowTrace.enabled ? FlowTrace.index : 0
            options.addFeedbackHandler { feedback in
                if FlowTrace.enabled {
                    let wake = FlowTrace.now
                    print("feedback,\(index),\(feedback.gpuStartTime),\(feedback.gpuEndTime),\(wake)")
                }
                if let error = feedback.error {
                    continuation.resume(throwing: VaelisError.gpuExecutionFailed(error.localizedDescription))
                } else {
                    continuation.resume(returning: (feedback.gpuEndTime - feedback.gpuStartTime) * 1000)
                }
            }
            for case let wait? in waits where wait.event.signaledValue < wait.value {
                queue.waitForEvent(wait.event, value: wait.value)
            }
            if FlowTrace.enabled {
                FlowTrace.measureCommit { queue.commit(submission, options: options) }
            } else {
                queue.commit(submission, options: options)
            }
            if let point { queue.signalEvent(event, value: point.value) }
        }
        if FlowTrace.enabled { FlowTrace.mark("resume") }
        return (point, duration)
    }
}

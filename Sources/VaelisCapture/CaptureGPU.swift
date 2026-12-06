import Foundation
import Metal
import Synchronization
import VaelisCore

// Exclusively checked out until Metal reports completion. Concurrent callers
// never rewrite another dispatch's constants, reduction, bindings or allocator.
private final class CaptureSubmission: @unchecked Sendable {
    let commands: any MTL4CommandBuffer
    let allocator: any MTL4CommandAllocator
    let table: any MTL4ArgumentTable
    let residency: any MTLResidencySet
    let storage: any MTLBuffer
    static let resultOffset = 256

    init(device: any MTLDevice) throws {
        guard let commands = device.makeCommandBuffer(),
              let storage = device.makeBuffer(length: Self.resultOffset + MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared) else {
            throw VaelisError.gpuExecutionFailed("Allocating capture submission")
        }
        self.commands = commands
        self.storage = storage
        allocator = try device.makeCommandAllocator(descriptor: MTL4CommandAllocatorDescriptor())
        let descriptor = MTL4ArgumentTableDescriptor()
        descriptor.maxBufferBindCount = 2
        descriptor.maxTextureBindCount = 3
        table = try device.makeArgumentTable(descriptor: descriptor)
        table.setAddress(storage.gpuAddress, index: 0)
        table.setAddress(storage.gpuAddress + UInt64(Self.resultOffset), index: 1)
        residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    }
}

final class CaptureGPU: Sendable {
    let device: any MTLDevice
    private let queue: any MTL4CommandQueue
    private let pipeline: any MTLComputePipelineState
    private let event: any MTLSharedEvent
    private static let trace = ProcessInfo.processInfo.environment["VAELIS_TRACE"] == "1"
    private let timeline = Mutex<UInt64>(0)

    private let idle = Mutex<[CaptureSubmission]>([])

    init(context: Metal4Context, kernel: String) throws {
        device = context.device
        let descriptor = MTL4CommandQueueDescriptor()
        descriptor.label = kernel
        queue = try device.makeMTL4CommandQueue(descriptor: descriptor)
        guard let event = device.makeSharedEvent() else {
            throw VaelisError.metal4SetupFailed("Could not allocate \(kernel) timeline")
        }
        self.event = event
        let function = MTL4LibraryFunctionDescriptor()
        function.library = try context.makeLibrary(source: captureShaders, name: kernel)
        function.name = kernel
        let descriptorPSO = MTL4ComputePipelineDescriptor()
        descriptorPSO.computeFunctionDescriptor = function
        do {
            pipeline = try context.compiler.makeComputePipelineState(descriptor: descriptorPSO, compilerTaskOptions: nil)
        } catch {
            throw VaelisError.shaderCompilationFailed(name: kernel, diagnostics: error.localizedDescription)
        }
    }

    func texture(width: Int, height: Int, format: MTLPixelFormat) throws -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .private
        descriptor.usage = [.shaderRead, .shaderWrite]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw VaelisError.gpuExecutionFailed("Could not allocate \(width)x\(height) \(format) texture")
        }
        return texture
    }

    // Await actual feedback, not merely the event: a failed frame must never
    // be published downstream. No lock is held while encoding or waiting.
    func dispatch(textures: [any MTLTexture], parameters: SIMD4<UInt32>, inputs: [CapturedFrame],
                  grid: MTLSize, group: MTLSize, reduce: Bool = false) async throws
        -> (point: GPUReadyPoint, result: SIMD4<Float>) {
        guard textures.allSatisfy({ $0.device.registryID == device.registryID }) else {
            throw VaelisError.gpuExecutionFailed("Input from another GPU")
        }
        let slot = try idle.withLock { $0.popLast() } ?? CaptureSubmission(device: device)
        let commands = slot.commands, allocator = slot.allocator, table = slot.table, residency = slot.residency
        let result = slot.storage.contents().advanced(by: CaptureSubmission.resultOffset)
        if reduce { result.storeBytes(of: SIMD4<Float>.zero, as: SIMD4<Float>.self) }
        slot.storage.contents().storeBytes(of: parameters, as: SIMD4<UInt32>.self)
        allocator.reset()
        residency.addAllocation(slot.storage)
        for (index, texture) in textures.enumerated() {
            table.setTexture(texture.gpuResourceID, index: index)
            residency.addAllocation(texture)
        }
        defer {
            // Never retain the driver's IOSurface in an idle residency set.
            residency.removeAllAllocations()
            residency.commit()
            idle.withLock { if $0.count < 2 { $0.append(slot) } }
            withExtendedLifetime((inputs, textures)) {}
        }
        residency.commit()
        commands.beginCommandBuffer(allocator: allocator)
        commands.useResidencySet(residency)
        guard let encoder = commands.makeComputeCommandEncoder() else {
            commands.endCommandBuffer()
            throw VaelisError.gpuExecutionFailed("Creating compute encoder")
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setArgumentTable(table)
        encoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
        commands.endCommandBuffer()
        let point: GPUReadyPoint = try await withCheckedThrowingContinuation { continuation in
            timeline.withLock { value in
                value += 1
                let point = GPUReadyPoint(event: event, value: value)
                let options = MTL4CommitOptions()
                options.addFeedbackHandler { feedback in
                    if Self.trace {
                        print("captureGPU,\(self.queue.label ?? "capture"),\((feedback.gpuEndTime - feedback.gpuStartTime) * 1000)")
                    }
                    if let error = feedback.error {
                        continuation.resume(throwing: VaelisError.gpuExecutionFailed(error.localizedDescription))
                    } else {
                        continuation.resume(returning: point)
                    }
                }
                for input in inputs {
                    if let point = input.readyPoint, point.event.signaledValue < point.value {
                        queue.waitForEvent(point.event, value: point.value)
                    }
                }
                queue.commit([commands], options: options)
                queue.signalEvent(event, value: value)
            }
        }
        return (point, reduce ? result.load(as: SIMD4<Float>.self) : .zero)
    }
}

extension CapturedFrame {
    var captureShaderLayout: UInt32 {
        switch pixelFormat {
        case .nv12VideoRange420v: return 0
        case .bgra8Unorm, .rgba16Float: return 1
        case .yuyv422yuvs:
            switch textures[0].pixelFormat {
            case .rg8Unorm: return 2
            case .rgba8Unorm: return 3
            default: return 4 // Validated .gbgr422 in CapturedFrame.
            }
        }
    }
}

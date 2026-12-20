import Foundation
import Metal
import Synchronization
import VaelisCore

// Keep sampling geometry and the shader ABI identical on both submission paths.
struct CaptureDifference {
    let parameters: SIMD4<UInt32>
    let grid: MTLSize
    let group = MTLSize(width: 256, height: 1, depth: 1)

    init(_ frame: CapturedFrame) {
        parameters = SIMD4(frame.captureShaderLayout, frame.colorRange == .fullRange ? 1 : 0,
                           UInt32(frame.width), UInt32(frame.height))
        let workers = min(65_536, ((frame.width * frame.height + 255) / 256) * 256)
        grid = MTLSize(width: workers, height: 1, depth: 1)
    }
}

// A single-use handoff between independently constructed ingest and detector
// instances. Weak lease checks also exclude ABA reuse of texture IDs and PTS.
enum CaptureDifferenceCache {
    private struct FrameKey: Equatable {
        let texture: ObjectIdentifier
        let index, pts: UInt64

        init(_ frame: CapturedFrame) {
            texture = ObjectIdentifier(frame.textures[0])
            index = frame.frameIndex
            pts = frame.presentationTimeNs
        }
    }

    private struct Entry {
        weak var previous, current: CapturedFrame?
        let deviceID: UInt64
        let from, to: FrameKey
        let parameters: SIMD4<UInt32>
        let result: SIMD4<Float>
    }

    private static let entries = Mutex<[Entry?]>(Array(repeating: nil, count: 8))

    static func publish(previous: CapturedFrame, current: CapturedFrame, result: SIMD4<Float>) {
        let entry = Entry(previous: previous, current: current, deviceID: current.textures[0].device.registryID,
                          from: FrameKey(previous), to: FrameKey(current),
                          parameters: CaptureDifference(current).parameters, result: result)
        entries.withLock { slots in
            slots[Int(current.frameIndex % UInt64(slots.count))] = entry
        }
    }

    static func take(previous: CapturedFrame, current: CapturedFrame, deviceID: UInt64,
                     pass: CaptureDifference) -> SIMD4<Float>? {
        entries.withLock { slots in
            let i = Int(current.frameIndex % UInt64(slots.count))
            guard let entry = slots[i], entry.deviceID == deviceID, entry.parameters == pass.parameters,
                  entry.from == FrameKey(previous), entry.to == FrameKey(current),
                  entry.previous === previous, entry.current === current else { return nil }
            slots[i] = nil
            return entry.result
        }
    }
}

// Exclusively checked out until Metal reports completion. Concurrent callers
// never rewrite another dispatch's constants, reduction, bindings or allocator.
private final class CaptureSubmission: @unchecked Sendable {
    let commands: any MTL4CommandBuffer
    let allocator: any MTL4CommandAllocator
    let table: any MTL4ArgumentTable
    let differenceTable: (any MTL4ArgumentTable)?
    let residency: any MTLResidencySet
    let storage: any MTLBuffer
    static let differenceOffset = 256
    static let resultOffset = 512

    var resultAddress: UnsafeMutableRawPointer {
        storage.contents().advanced(by: Self.resultOffset)
    }

    init(device: any MTLDevice, fuseDifference: Bool) throws {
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
        // The conversion bindings and constants must remain intact through feedback.
        differenceTable = fuseDifference ? try device.makeArgumentTable(descriptor: descriptor) : nil
        differenceTable?.setAddress(storage.gpuAddress + UInt64(Self.differenceOffset), index: 0)
        differenceTable?.setAddress(storage.gpuAddress + UInt64(Self.resultOffset), index: 1)
        residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    }
}

final class CaptureGPU: Sendable {
    let device: any MTLDevice
    private let queue: any MTL4CommandQueue
    private let pipeline: any MTLComputePipelineState
    private let differencePipeline: (any MTLComputePipelineState)?
    private let event: any MTLSharedEvent
    private static let trace = ProcessInfo.processInfo.environment["VAELIS_TRACE"] == "1"
    private let timeline = Mutex<UInt64>(0)

    private let idle = Mutex<[CaptureSubmission]>([])

    init(context: Metal4Context, kernel: String, fuseDifference: Bool = false) throws {
        device = context.device
        let descriptor = MTL4CommandQueueDescriptor()
        descriptor.label = kernel
        queue = try device.makeMTL4CommandQueue(descriptor: descriptor)
        guard let event = device.makeSharedEvent() else {
            throw VaelisError.metal4SetupFailed("Could not allocate \(kernel) timeline")
        }
        self.event = event
        let library = try context.makeLibrary(source: captureShaders, name: kernel)
        func compile(_ name: String) throws -> any MTLComputePipelineState {
            let function = MTL4LibraryFunctionDescriptor()
            function.library = library
            function.name = name
            let descriptorPSO = MTL4ComputePipelineDescriptor()
            descriptorPSO.computeFunctionDescriptor = function
            do {
                return try context.compiler.makeComputePipelineState(descriptor: descriptorPSO, compilerTaskOptions: nil)
            } catch {
                throw VaelisError.shaderCompilationFailed(name: name, diagnostics: error.localizedDescription)
            }
        }
        pipeline = try compile(kernel)
        differencePipeline = fuseDifference ? try compile("captureDifference") : nil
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
                  grid: MTLSize, group: MTLSize, reduce: Bool = false,
                  differenceFrom previous: CapturedFrame? = nil) async throws
        -> (point: GPUReadyPoint, result: SIMD4<Float>) {
        guard textures.allSatisfy({ $0.device.registryID == device.registryID }) else {
            throw VaelisError.gpuExecutionFailed("Input from another GPU")
        }
        let slot = try idle.withLock { $0.popLast() } ?? CaptureSubmission(device: device, fuseDifference: differencePipeline != nil)
        let commands = slot.commands, allocator = slot.allocator, table = slot.table, residency = slot.residency
        let readsResult = reduce || previous != nil
        if readsResult {
            slot.resultAddress.storeBytes(of: SIMD4<Float>.zero, as: SIMD4<Float>.self)
        }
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
            withExtendedLifetime((inputs, textures, previous)) {}
        }
        let fused: (CaptureDifference, any MTLComputePipelineState, any MTL4ArgumentTable)?
        if let previous {
            guard let differencePipeline, let bindings = slot.differenceTable, textures.count == 3,
                  previous.textures[0].device.registryID == device.registryID else {
                throw VaelisError.gpuExecutionFailed("Invalid fused capture difference bindings")
            }
            let pass = CaptureDifference(previous)
            slot.storage.contents().advanced(by: CaptureSubmission.differenceOffset)
                .storeBytes(of: pass.parameters, as: SIMD4<UInt32>.self)
            bindings.setTexture(previous.textures[0].gpuResourceID, index: 0)
            bindings.setTexture(textures[2].gpuResourceID, index: 1)
            residency.addAllocation(previous.textures[0])
            fused = (pass, differencePipeline, bindings)
        } else {
            fused = nil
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
        if let (pass, differencePipeline, bindings) = fused {
            encoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
            encoder.setComputePipelineState(differencePipeline)
            encoder.setArgumentTable(bindings)
            encoder.dispatchThreads(threadsPerGrid: pass.grid, threadsPerThreadgroup: pass.group)
        }
        encoder.endEncoding()
        commands.endCommandBuffer()
        return try await withCheckedThrowingContinuation { continuation in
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
                        let result = readsResult ? slot.resultAddress.load(as: SIMD4<Float>.self) : .zero
                        continuation.resume(returning: (point, result))
                    }
                }
                func waitForInput(_ input: CapturedFrame) {
                    if let point = input.readyPoint, point.event.signaledValue < point.value {
                        queue.waitForEvent(point.event, value: point.value)
                    }
                }
                for input in inputs { waitForInput(input) }
                if let previous { waitForInput(previous) }
                queue.commit([commands], options: options)
                queue.signalEvent(event, value: value)
            }
        }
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

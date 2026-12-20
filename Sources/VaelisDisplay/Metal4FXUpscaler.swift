import Metal
import MetalFX
import QuartzCore
import VaelisCore

public struct DisplayMeasurement: Sendable {
    public let scalerPath: String
    public let gpuMs: Double        // Complete display submission, including any native YCbCr decode.
    public let metalFXMs: Double    // Scaler pass including any fused color transform; zero for 1:1.
    public let width, height: Int
}

public struct OffscreenDisplayFrame: Sendable {
    public let frame: CapturedFrame
    public let measurement: DisplayMeasurement
}

/// Exactly one owner submits and presents this display-link drawable, once.
struct DrawableSlot: @unchecked Sendable {
    let drawable: any CAMetalDrawable
    let residency: any MTLResidencySet
}

/// One reusable GPU slot. The window pacer never dispatches a second submission
/// until feedback retires this slot. Headless callers await each frame likewise.
public actor Metal4FXUpscaler {
    private let gpu: DisplayRenderSlot
    private var benchmarkTarget: (any MTLTexture)?
    private var inFlight = false
    var scalerBuildCount: Int { gpu.scalerBuildCount }

    public init(context: Metal4Context) throws {
        gpu = try DisplayRenderSlot(context: context)
    }

    /// No NSApplication, CAMetalLayer, drawable, or WindowServer presentation is required.
    /// The result owns its texture, so subsequent frames cannot overwrite it.
    public func renderOffscreen(_ frame: CapturedFrame, width: Int, height: Int,
                                originalReference: CapturedFrame? = nil,
                                colorSettings: DisplayColorSettings = .init(),
                                splitCompare: SplitCompareState = .init(),
                                calibrationPattern: Bool = false) async throws -> OffscreenDisplayFrame {
        let options = CompositeOptions(color: colorSettings, split: splitCompare, calibrationPattern: calibrationPattern)
        return try await renderOffscreen(frame, width: width, height: height, originalReference: originalReference,
                                         options: options, storageMode: .private)
    }

    func renderOffscreen(_ frame: CapturedFrame, width: Int, height: Int, originalReference: CapturedFrame?,
                         options: CompositeOptions, storageMode: MTLStorageMode) async throws -> OffscreenDisplayFrame {
        let output = try gpu.makeTexture(width: width, height: height, format: options.color.pixelFormat,
                                         storageMode: storageMode)
        let measurement = try await render(frame, originalReference: originalReference, options: options,
                                           output: output)
        let result = try CapturedFrame(texture: output, presentationTimeNs: frame.presentationTimeNs,
                                       captureHostTimeNs: frame.captureHostTimeNs, frameIndex: frame.frameIndex,
                                       colorRange: frame.colorRange)
        return OffscreenDisplayFrame(frame: result, measurement: measurement)
    }

    /// Throughput benchmark without an escaping output lease: recycle one private
    /// texture instead of allocating a new 5K surface on every iteration.
    public func measureOffscreen(_ frame: CapturedFrame, width: Int, height: Int) async throws -> DisplayMeasurement {
        guard !inFlight else { throw VaelisError.gpuExecutionFailed("Display command slot is in flight") }
        let target = try gpu.reusableTexture(benchmarkTarget, width: width, height: height)
        benchmarkTarget = target
        return try await render(frame, output: target)
    }

    private func render(_ frame: CapturedFrame, originalReference: CapturedFrame? = nil,
                        options: CompositeOptions = .init(), output: any MTLTexture) async throws -> DisplayMeasurement {
        guard !inFlight else { throw VaelisError.gpuExecutionFailed("Display command slot is in flight") }
        inFlight = true
        defer { inFlight = false }
        return try await withCheckedThrowingContinuation { continuation in
            do {
                try gpu.submit(frame, originalReference: originalReference, options: options, output: output, slot: nil) {
                    continuation.resume(with: $0)
                }
            } catch {
                continuation.resume(throwing: error)
            }
        }
    }
}

/// Exclusively owned by the window pacer or by the offscreen actor. Submission
/// commits synchronously; only GPU retirement and timestamp resolution are deferred.
final class DisplayRenderSlot {
    // After encoding, only the Metal feedback handler uses these resources
    // until it signals the owning actor/pacer that this slot can be reused.
    private struct FeedbackResources: @unchecked Sendable {
        let counters: any MTL4CounterHeap
        let residency: any MTLResidencySet
        let output: any MTLTexture
    }

    private let context: Metal4Context
    private let queue: any MTL4CommandQueue
    private let allocator: any MTL4CommandAllocator
    private let buffer: any MTL4CommandBuffer
    private let residency: any MTLResidencySet
    private let counters: any MTL4CounterHeap
    private let ticksPerSecond: Double
    private let conversion: DisplayColorConversion
    private let composite: DisplayComposite
    private var lanczos: Lanczos3Scaler?
    // Keep the two possible RGB formats for the current geometry: alternating
    // original (BGRA8) and warped (RGBA16Float) slots must not recompile MetalFX.
    private struct FormatPair: Hashable { let input, output: MTLPixelFormat }
    private var scalers: [FormatPair: any MTL4FXSpatialScaler] = [:]
    private var drawableStaging: (any MTLTexture)?
    private var scratch: (any MTLTexture)?
    private(set) var scalerBuildCount = 0

    init(context: Metal4Context) throws {
        self.context = context
        guard let queue = context.device.makeMTL4CommandQueue(),
              let allocator = context.device.makeCommandAllocator(),
              let buffer = context.device.makeCommandBuffer() else {
            throw VaelisError.metal4SetupFailed("Display queue/command slot on \(context.device.name)")
        }
        self.queue = queue
        self.allocator = allocator
        self.buffer = buffer
        let counterDescriptor = MTL4CounterHeapDescriptor()
        counterDescriptor.type = .timestamp
        counterDescriptor.count = 2
        do {
            residency = try context.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
            counters = try context.device.makeCounterHeap(descriptor: counterDescriptor)
        } catch {
            throw VaelisError.metal4SetupFailed("Display timing/residency: \(error)")
        }
        ticksPerSecond = Double(context.device.queryTimestampFrequency())
        conversion = try DisplayColorConversion(context: context)
        composite = try DisplayComposite(context: context)
    }

    func reusableTexture(_ current: (any MTLTexture)?, width: Int, height: Int,
                         format: MTLPixelFormat = .bgra8Unorm) throws -> any MTLTexture {
        if let current, current.width == width, current.height == height, current.pixelFormat == format { return current }
        return try makeTexture(width: width, height: height, format: format)
    }

    func makeTexture(width: Int, height: Int, format: MTLPixelFormat,
                     storageMode: MTLStorageMode = .private) throws -> any MTLTexture {
        guard width > 0, height > 0 else { throw VaelisError.invalidFrame("Display size \(width)x\(height)") }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width,
                                                                  height: height, mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite, .renderTarget]
        descriptor.storageMode = storageMode
        guard let texture = context.device.makeTexture(descriptor: descriptor) else {
            throw VaelisError.metal4SetupFailed("Cannot allocate format \(format.rawValue) \(width)x\(height) on \(context.device.name)")
        }
        return texture
    }

    private func lanczosScaler() throws -> Lanczos3Scaler {
        if let lanczos { return lanczos }
        let scaler = try Lanczos3Scaler(context: context)
        lanczos = scaler
        return scaler
    }

    private func spatialScaler(input: any MTLTexture, output: any MTLTexture) -> (any MTL4FXSpatialScaler)? {
        if let previous = scalers.values.first,
           previous.inputWidth != input.width || previous.inputHeight != input.height ||
           previous.outputWidth != output.width || previous.outputHeight != output.height {
            scalers.removeAll()
        }
        let formats = FormatPair(input: input.pixelFormat, output: output.pixelFormat)
        if let cached = scalers[formats] { return cached }
        let descriptor = MTLFXSpatialScalerDescriptor()
        descriptor.inputWidth = input.width
        descriptor.inputHeight = input.height
        descriptor.outputWidth = output.width
        descriptor.outputHeight = output.height
        descriptor.colorTextureFormat = input.pixelFormat
        descriptor.outputTextureFormat = output.pixelFormat
        descriptor.colorProcessingMode = .perceptual
        guard let newScaler = descriptor.makeSpatialScaler(device: context.device, compiler: context.compiler) else {
            return nil
        }
        scalers[formats] = newScaler
        scalerBuildCount += 1
        return newScaler
    }

    func submit(_ frame: CapturedFrame, originalReference: CapturedFrame? = nil,
                options: CompositeOptions = .init(), output: any MTLTexture, slot: DrawableSlot?,
                completion: @escaping @Sendable (Result<DisplayMeasurement, any Error>) -> Void) throws {
        let raw = options.split.isEnabled ? (originalReference ?? frame) : frame
        guard raw.textures.allSatisfy({ $0.device.registryID == context.device.registryID }),
              frame.textures.allSatisfy({ $0.device.registryID == context.device.registryID }),
              output.device.registryID == context.device.registryID else {
            throw VaelisError.invalidFrame("Display resources must belong to \(context.device.name)")
        }
        let direct = frame.width == output.width && frame.height == output.height
        let isRGB = frame.pixelFormat == .bgra8Unorm || frame.pixelFormat == .rgba16Float
        let convert = !isRGB || (direct && !options.isNeeded && frame.textures[0].pixelFormat != output.pixelFormat)
        var input = frame.textures[0]
        if convert {
            if direct && !options.isNeeded {
                input = output
            } else {
                input = try reusableTexture(scratch, width: frame.width, height: frame.height)
                scratch = input
            }
        }
        let heavyMinify = !direct && (frame.width > output.width * 2 || frame.height > output.height * 2)
        var usesLanczos = !direct && (options.color.scalerMode == .lanczos3AR || heavyMinify)
        var metalFXFallback = false
        let fuseLanczosCompositeCandidate = {
            usesLanczos && options.isNeeded && options.color.casStrength == 0
                && !options.split.isEnabled && !options.calibrationPattern
        }
        var fuseLanczosComposite = fuseLanczosCompositeCandidate()
        var separateComposite = options.isNeeded && !fuseLanczosComposite
        var scaleTarget = output
        if separateComposite && !direct {
            scaleTarget = try reusableTexture(drawableStaging, width: output.width, height: output.height,
                                              format: output.pixelFormat)
            drawableStaging = scaleTarget
        } else if fuseLanczosComposite {
            // Release a previous split/CAS surface on return to direct output.
            drawableStaging = nil
        }
        var activeScaler: (any MTL4FXSpatialScaler)? = nil
        if !direct && !usesLanczos {
            if let scaler = spatialScaler(input: input, output: scaleTarget) {
                activeScaler = scaler
            } else {
                // MetalFX Spatial does not support all downscale ratios/geometries (e.g. small external screens).
                // Route explicitly to anti-aliased Lanczos3-AR Minify rather than aborting display presentation.
                usesLanczos = true
                metalFXFallback = true
                fuseLanczosComposite = fuseLanczosCompositeCandidate()
                separateComposite = options.isNeeded && !fuseLanczosComposite
                if fuseLanczosComposite {
                    scaleTarget = output
                    drawableStaging = nil
                }
            }
        }
        let activeLanczos = usesLanczos ? try lanczosScaler() : nil
        defer {
            activeScaler?.colorTexture = nil
            activeScaler?.outputTexture = nil
        }
        var needsDrawableBlit = false
        if let activeScaler {
            guard input.usage.isEmpty || input.usage.isSuperset(of: activeScaler.colorTextureUsage) else {
                throw VaelisError.invalidFrame("MetalFX input usage \(input.usage.rawValue); requires \(activeScaler.colorTextureUsage.rawValue)")
            }
            // CAMetalLayer may vend managed IOSurface textures even on M4 Max.
            // MetalFX mandates private output. Scale once at the final drawable
            // dimensions, then byte-copy that surface, with no further resampling.
            needsDrawableBlit = !options.isNeeded && (output.storageMode != .private ||
                (!output.usage.isEmpty && !output.usage.isSuperset(of: activeScaler.outputTextureUsage)))
            if needsDrawableBlit {
                scaleTarget = try reusableTexture(drawableStaging, width: output.width, height: output.height)
                drawableStaging = scaleTarget
            }
        }

        let lanczosPass: Lanczos3Scaler.Pass?
        allocator.reset()
        buffer.beginCommandBuffer(allocator: allocator)
        do {
            for texture in frame.textures { residency.addAllocation(texture) }
            if raw !== frame {
                for texture in raw.textures { residency.addAllocation(texture) }
            }
            if separateComposite { residency.addAllocation(composite.parameters) }
            if convert && input !== output { residency.addAllocation(input) }
            // CAMetalLayer maintains its drawable and presentation resources.
            if slot == nil { residency.addAllocation(output) }
            if scaleTarget !== output { residency.addAllocation(scaleTarget) }
            if convert { residency.addAllocation(conversion.parameters) }
            lanczosPass = try activeLanczos?.prepare(input: input, output: scaleTarget,
                                                     composite: fuseLanczosComposite ? options : nil, residency: residency)
            residency.commit()
            buffer.useResidencySet(residency)
            if let slot { buffer.useResidencySet(slot.residency) }
            if convert { try conversion.encode(frame: frame, into: input, buffer: buffer) }
            if !direct { buffer.writeTimestamp(counterHeap: counters, index: 0) }
            if let activeScaler {
                activeScaler.colorTexture = input
                activeScaler.inputContentWidth = input.width
                activeScaler.inputContentHeight = input.height
                activeScaler.outputTexture = scaleTarget
                activeScaler.encode(commandBuffer: buffer)
            } else if let lanczosPass {
                try lanczosPass.encode(buffer: buffer)
            }
            if !direct { buffer.writeTimestamp(counterHeap: counters, index: 1) }
            if separateComposite {
                try composite.encode(enhanced: direct ? input : scaleTarget, raw: raw, output: output,
                                     options: options, scalerStages: direct ? [] : (usesLanczos ? .dispatch : .all), buffer: buffer)
            } else if needsDrawableBlit || (direct && !convert) {
                guard let encoder = buffer.makeComputeCommandEncoder() else {
                    throw VaelisError.gpuExecutionFailed("Cannot create display blit encoder")
                }
                if needsDrawableBlit {
                    encoder.barrier(afterQueueStages: .all, beforeStages: .blit, visibilityOptions: .device)
                }
                encoder.copy(sourceTexture: needsDrawableBlit ? scaleTarget : input, destinationTexture: output)
                encoder.endEncoding()
            }
        } catch {
            buffer.endCommandBuffer()
            residency.removeAllAllocations()
            residency.commit()
            throw error
        }
        buffer.endCommandBuffer()

        let name = usesLanczos ? "Lanczos3-AR" : "MTL4FXSpatialScaler"
        let path = direct ? "Direct1:1" : "\(name)(\(frame.width)x\(frame.height)->\(output.width)x\(output.height))"
        var activePath = lanczosPass?.minify == true ? path + "+Minify" : path
        if metalFXFallback { activePath += "+MetalFXFallback" }
        else if heavyMinify && options.color.scalerMode == .metalFX { activePath += "+AutoDownscale" }
        let pathLabel: String
        if fuseLanczosComposite { pathLabel = activePath + "+FusedComposite" }
        else if separateComposite { pathLabel = activePath + "+DisplayComposite" }
        else if needsDrawableBlit { pathLabel = activePath + "+DrawableBlit" }
        else { pathLabel = activePath }
        let commitOptions = MTL4CommitOptions()
        let resources = FeedbackResources(counters: counters, residency: residency, output: output)
        commitOptions.addFeedbackHandler { [ticksPerSecond] feedback in
            let result = Result {
                if let error = feedback.error { throw VaelisError.gpuExecutionFailed("Display: \(error)") }
                let scalerMs = try Self.scalerTime(direct: direct, counters: resources.counters, ticksPerSecond: ticksPerSecond)
                return DisplayMeasurement(scalerPath: pathLabel, gpuMs: (feedback.gpuEndTime - feedback.gpuStartTime) * 1000,
                                          metalFXMs: scalerMs, width: resources.output.width, height: resources.output.height)
            }
            resources.residency.removeAllAllocations()
            resources.residency.commit()
            withExtendedLifetime((frame, raw, slot)) {}
            completion(result)
        }
        if let point = frame.readyPoint { queue.waitForEvent(point.event, value: point.value) }
        if raw !== frame, let point = raw.readyPoint { queue.waitForEvent(point.event, value: point.value) }
        if let slot { queue.waitForDrawable(slot.drawable) }
        queue.commit([buffer], options: commitOptions)
        if let slot {
            queue.signalDrawable(slot.drawable)
            slot.drawable.present()
        }
    }

    private static func scalerTime(direct: Bool, counters: any MTL4CounterHeap, ticksPerSecond: Double) throws -> Double {
        guard !direct else { return 0 }

        guard ticksPerSecond > 0, let data = try counters.resolveCounterRange(0..<2),
              data.count == 2 * MemoryLayout<UInt64>.size else {
            throw VaelisError.gpuExecutionFailed("Missing scaler GPU timestamps")
        }
        let start = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let end = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt64.self) }
        guard end >= start, start > 0 else { throw VaelisError.gpuExecutionFailed("Invalid scaler GPU timestamps") }
        return Double(end - start) / ticksPerSecond * 1000
    }
}

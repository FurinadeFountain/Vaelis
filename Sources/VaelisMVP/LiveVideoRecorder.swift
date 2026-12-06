import AVFoundation
import Metal
import Synchronization
import VaelisCore
import VideoToolbox

/// The serial worker alone owns AVFoundation/Core Video state. offer() never
/// waits for conversion or encoding; the source leases stay alive through GPU completion.
final class LiveVideoRecorder: @unchecked Sendable {
    let url: URL
    private let queue = DispatchQueue(label: "io.vaelis.hevc", qos: .utility)
    private let capacity = DispatchSemaphore(value: 1)
    private let drops = Mutex(0)
    private let onFailure: @Sendable () -> Void
    private var output: Output?
    private var failure: (any Error)?

    init(url: URL, onFailure: @escaping @Sendable () -> Void) {
        self.url = url
        self.onFailure = onFailure
    }

    func offer(_ batch: PresentationBatch) {
        let frames = batch.generated + [batch.original]
        guard capacity.wait(timeout: .now()) == .success else {
            drops.withLock { $0 += frames.count }
            return
        }
        queue.async { [self] in
            defer { capacity.signal() }
            guard failure == nil else { return }
            do {
                if output == nil { output = try Output(url: url, frame: batch.original) }
                for frame in frames {
                    if try output?.append(frame) == false { drops.withLock { $0 += 1 } }
                }
            } catch {
                failure = error
                onFailure()
            }
        }
    }

    /// The owner detaches this recorder before calling finish; all admitted
    /// frames are ahead of this queue item, including the last GPU conversion.
    func finish() async throws -> Int {
        try await withCheckedThrowingContinuation { done in
            queue.async { [self] in
                guard failure == nil, let output, output.firstPTS != nil else {
                    output?.writer.cancelWriting()
                    done.resume(throwing: failure ?? UsageError("No video frames recorded"))
                    return
                }
                output.input.markAsFinished()
                output.writer.finishWriting { [self] in
                    if output.writer.status == .completed { done.resume(returning: drops.withLock { $0 }) }
                    else { done.resume(throwing: output.writer.error ?? UsageError("HEVC finalization failed")) }
                }
            }
        }
    }

    private final class Output: @unchecked Sendable {
        let writer: AVAssetWriter
        let input: AVAssetWriterInput
        let adaptor: AVAssetWriterInputPixelBufferAdaptor
        let commands: any MTLCommandQueue
        let convert: any MTLComputePipelineState
        let cache: CVMetalTextureCache
        let width, height: Int
        var firstPTS: UInt64?
        var lastPTS: UInt64?

        init(url: URL, frame: CapturedFrame) throws {
            width = frame.width; height = frame.height
            guard width.isMultiple(of: 2), height.isMultiple(of: 2) else { throw UsageError("HEVC 4:2:0 needs even dimensions") }
            let device = frame.textures[0].device
            guard let commands = device.makeCommandQueue() else { throw UsageError("Cannot create HEVC Metal queue") }
            self.commands = commands
            let library = try device.makeLibrary(source: Self.shader, options: nil)
            guard let kernel = library.makeFunction(name: "rgbToP010") else { throw UsageError("Missing RGB to P010 kernel") }
            convert = try device.makeComputePipelineState(function: kernel)
            var cache: CVMetalTextureCache?
            let status = CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
            guard status == kCVReturnSuccess, let cache else { throw UsageError("HEVC texture cache: " + String(status)) }
            self.cache = cache
            writer = try AVAssetWriter(outputURL: url, fileType: .mov)
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
                AVVideoEncoderSpecificationKey: [kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: true],
                AVVideoCompressionPropertiesKey: [AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main10_AutoLevel,
                                                  AVVideoAllowFrameReorderingKey: false],
                AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]
            ]
            input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            input.expectsMediaDataInRealTime = true
            adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
                kCVPixelBufferMetalCompatibilityKey as String: true, kCVPixelBufferIOSurfacePropertiesKey as String: [:]
            ])
            guard writer.canAdd(input) else { throw UsageError("Hardware HEVC Main10 unavailable") }
            writer.add(input)
            guard writer.startWriting() else { throw writer.error ?? UsageError("Cannot start HEVC writer") }
            writer.startSession(atSourceTime: .zero)
        }

        func append(_ frame: CapturedFrame) throws -> Bool {
            guard writer.status == .writing else { throw writer.error ?? UsageError("HEVC writer stopped") }
            guard input.isReadyForMoreMediaData else { return false }
            guard frame.width == width, frame.height == height, let pool = adaptor.pixelBufferPool else {
                throw UsageError("HEVC frame size changed or pixel buffer pool unavailable")
            }
            let pts = frame.presentationTimeNs
            if let lastPTS, pts <= lastPTS { return false }
            var pixel: CVPixelBuffer?
            let result = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(nil, pool,
                [kCVPixelBufferPoolAllocationThresholdKey: 12] as CFDictionary, &pixel)
            if result == kCVReturnWouldExceedAllocationThreshold { return false }
            guard result == kCVReturnSuccess, let pixel else { throw UsageError("HEVC pixel pool: " + String(result)) }
            func plane(_ index: Int, _ format: MTLPixelFormat) throws -> CVMetalTexture {
                var view: CVMetalTexture?
                let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixel,
                    [kCVMetalTextureUsage: MTLTextureUsage.shaderWrite.rawValue] as CFDictionary,
                    format, CVPixelBufferGetWidthOfPlane(pixel, index), CVPixelBufferGetHeightOfPlane(pixel, index), index, &view)
                guard status == kCVReturnSuccess, let view else { throw UsageError("HEVC Metal plane: " + String(status)) }
                return view
            }
            let y = try plane(0, .r16Unorm), uv = try plane(1, .rg16Unorm)
            guard let yTexture = CVMetalTextureGetTexture(y), let uvTexture = CVMetalTextureGetTexture(uv),
                  let command = commands.makeCommandBuffer() else { throw UsageError("Cannot create HEVC conversion") }
            if let point = frame.readyPoint { command.encodeWaitForEvent(point.event, value: point.value) }
            guard let encoder = command.makeComputeCommandEncoder() else { throw UsageError("No HEVC compute encoder") }
            encoder.setComputePipelineState(convert)
            encoder.setTexture(frame.textures[0], index: 0)
            encoder.setTexture(yTexture, index: 1); encoder.setTexture(uvTexture, index: 2)
            encoder.dispatchThreads(.init(width: width / 2, height: height / 2, depth: 1),
                                    threadsPerThreadgroup: .init(width: 8, height: 8, depth: 1))
            encoder.endEncoding()
            withExtendedLifetime((frame, y, uv)) { command.commit(); command.waitUntilCompleted() }
            guard command.status == .completed else { throw command.error ?? UsageError("HEVC GPU conversion failed") }
            CVBufferSetAttachments(pixel, [kCVImageBufferColorPrimariesKey: kCVImageBufferColorPrimaries_ITU_R_709_2,
                kCVImageBufferTransferFunctionKey: kCVImageBufferTransferFunction_ITU_R_709_2,
                kCVImageBufferYCbCrMatrixKey: kCVImageBufferYCbCrMatrix_ITU_R_709_2] as CFDictionary, .shouldPropagate)
            let time = CMTime(value: Int64(pts - (firstPTS ?? pts)), timescale: 1_000_000_000)
            guard input.isReadyForMoreMediaData else { return false }
            guard adaptor.append(pixel, withPresentationTime: time) else { throw writer.error ?? UsageError("Cannot append HEVC frame") }
            if firstPTS == nil { firstPTS = pts }
            lastPTS = pts
            return true
        }

        // Capture RGB is already transfer-encoded. Encode Rec.709 video range,
        // averaging each 2×2 block for chroma; P010 stores its 10 bits at the MSB.
        private static let shader = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void rgbToP010(texture2d<float, access::read> rgb [[texture(0)]],
                              texture2d<float, access::write> y [[texture(1)]],
                              texture2d<float, access::write> uv [[texture(2)]], uint2 p [[thread_position_in_grid]]) {
            float2 chroma = 0;
            for (uint i = 0; i < 4; ++i) {
                uint2 q = 2 * p + uint2(i % 2, i / 2);
                float3 c = saturate(rgb.read(q).rgb);
                float l = dot(c, float3(0.2126, 0.7152, 0.0722));
                y.write(float4(round(64 + 876*l) * (64.0/65535.0)), q);
                chroma += float2((c.b-l)/1.8556, (c.r-l)/1.5748);
            }
            uv.write(float4(round(512 + 224*chroma) * (64.0/65535.0), 0, 0), p);
        }
        """
    }
}

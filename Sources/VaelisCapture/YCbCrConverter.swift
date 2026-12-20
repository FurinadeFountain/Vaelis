import Metal
import VaelisCore

public struct YCbCrConverter: Sendable {
    private let gpu: CaptureGPU

    public init(context: Metal4Context) throws {
        try self.init(context: context, fuseDifference: false)
    }

    init(context: Metal4Context, fuseDifference: Bool) throws {
        gpu = try CaptureGPU(context: context, kernel: "captureConvert", fuseDifference: fuseDifference)
    }

    public func convert(_ frame: CapturedFrame, outputFormat: MTLPixelFormat = .rgba16Float,
                        colorRange: ColorRangeMode? = nil,
                        restoration: CaptureRestorationMode = .off,
                        isMJPEG: Bool = false, ditherRemoval: Bool = false) async throws -> CapturedFrame {
        guard outputFormat == .rgba16Float || outputFormat == .bgra8Unorm else {
            throw VaelisError.invalidFrame("Converter output must be RGBA16Float or BGRA8Unorm")
        }
        let source = frame.textures[0]
        guard source.device.registryID == gpu.device.registryID else {
            throw VaelisError.invalidFrame("Color converter and source are on different GPUs")
        }
        if source.pixelFormat == outputFormat && restoration == .off { return frame }
        let output = try makeOutput(width: frame.width, height: frame.height, format: outputFormat)
        return try await convert(frame, into: output, colorRange: colorRange,
                                 restoration: restoration, isMJPEG: isMJPEG, ditherRemoval: ditherRemoval)
    }

    func makeOutput(width: Int, height: Int, format: MTLPixelFormat) throws -> any MTLTexture {
        try gpu.texture(width: width, height: height, format: format)
    }

    nonisolated(nonsending) func convert(_ frame: CapturedFrame, into output: any MTLTexture,
                 colorRange: ColorRangeMode? = nil,
                 restoration: CaptureRestorationMode = .off,
                 isMJPEG: Bool = false, ditherRemoval: Bool = false,
                 differenceFrom previous: CapturedFrame? = nil) async throws -> CapturedFrame {
        let source = frame.textures[0]
        // RGB is already decoded; changing its storage type never expands its range.
        let range = frame.captureShaderLayout == 1 ? frame.colorRange : colorRange ?? frame.colorRange
        let restoreCode = restoration.resolvedKernelMode(isMJPEG: isMJPEG)
        let flags: UInt32 = (output.pixelFormat == .rgba16Float ? 1 : 0) | (ditherRemoval ? 2 : 0)
        let parameters = SIMD4<UInt32>(
            frame.captureShaderLayout, range == .fullRange ? 1 : 0, restoreCode, flags
        )
        // The restoration kernel cooperatively fills one 16x16 luma tile per group.
        let ready = try await gpu.dispatch(textures: [source, frame.textures.last!, output], parameters: parameters,
                                           inputs: [frame], grid: .init(width: frame.width, height: frame.height, depth: 1),
                                           group: .init(width: 16, height: 16, depth: 1), differenceFrom: previous)
        let rgb = try CapturedFrame(texture: output, presentationTimeNs: frame.presentationTimeNs,
                                    captureHostTimeNs: frame.captureHostTimeNs, frameIndex: frame.frameIndex,
                                    colorRange: range, readyPoint: ready.point)
        if let previous {
            CaptureDifferenceCache.publish(previous: previous, current: rgb, result: ready.result)
        }
        return rgb
    }
}


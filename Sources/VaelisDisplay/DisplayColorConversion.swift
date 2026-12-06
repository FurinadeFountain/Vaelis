import Metal
import VaelisCore

/// Decode at native resolution. RGB inputs are already expanded; the RGB branch
/// only changes storage format when the 1:1 drawable has a different format.
final class DisplayColorConversion {
    let pipeline: any MTLComputePipelineState
    let arguments: any MTL4ArgumentTable
    let parameters: any MTLBuffer

    init(context: Metal4Context) throws {
        let function = MTL4LibraryFunctionDescriptor()
        function.library = try context.makeLibrary(source: Self.source, name: "VaelisDisplayColor")
        function.name = "displayRGB"
        let descriptor = MTL4ComputePipelineDescriptor()
        descriptor.computeFunctionDescriptor = function
        do {
            pipeline = try context.compiler.makeComputePipelineState(descriptor: descriptor, compilerTaskOptions: nil)
            let table = MTL4ArgumentTableDescriptor()
            table.maxTextureBindCount = 3
            table.maxBufferBindCount = 1
            arguments = try context.device.makeArgumentTable(descriptor: table)
        } catch {
            throw VaelisError.metal4SetupFailed("Display color conversion: \(error)")
        }
        guard let buffer = context.device.makeBuffer(length: 8, options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Display color parameters")
        }
        parameters = buffer
    }

    func encode(frame: CapturedFrame, into target: any MTLTexture, buffer: any MTL4CommandBuffer) throws {
        guard let encoder = buffer.makeComputeCommandEncoder() else {
            throw VaelisError.gpuExecutionFailed("Cannot create display color encoder")
        }
        let first = frame.textures[0]
        parameters.contents().storeBytes(of: SIMD2<UInt32>(Self.mode(for: frame), frame.colorRange == .videoRange ? 1 : 0),
                                         as: SIMD2<UInt32>.self)
        arguments.setAddress(parameters.gpuAddress, index: 0)
        arguments.setTexture(first.gpuResourceID, index: 0)
        arguments.setTexture((frame.textures.last ?? first).gpuResourceID, index: 1)
        arguments.setTexture(target.gpuResourceID, index: 2)
        encoder.setComputePipelineState(pipeline)
        encoder.setArgumentTable(arguments)
        encoder.dispatchThreads(threadsPerGrid: MTLSize(width: target.width, height: target.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
        encoder.barrier(afterStages: .dispatch, beforeQueueStages: .all, visibilityOptions: .device)
        encoder.endEncoding()
    }

    static func mode(for frame: CapturedFrame) -> UInt32 {
        let first = frame.textures[0]
        let mode: UInt32
        switch frame.pixelFormat {
        case .bgra8Unorm, .rgba16Float: mode = 0
        case .nv12VideoRange420v: mode = 1
        case .yuyv422yuvs:
            switch first.pixelFormat {
            case .rgba8Unorm: mode = 2
            case .rg8Unorm: mode = 3
            default: mode = 4 // Validated .gbgr422 view: Metal delivers (Cr,Y,Cb,1).
            }
        }
        return mode
    }

    static let decoderSource = """
    #include <metal_stdlib>
    using namespace metal;

    inline float4 sourceRGB(texture2d<float, access::sample> packed,
                            texture2d<float, access::read> uv, uint2 params, uint2 p) {
        constexpr sampler nearestPixel(coord::pixel, address::clamp_to_edge, filter::nearest);
        float4 pixel = packed.sample(nearestPixel, float2(p) + 0.5);
        if (params.x == 0) {
            return pixel;
        }
        float3 yuv;
        if (params.x == 1) {
            yuv = float3(pixel.r, uv.read(p / 2).rg);
        } else if (params.x == 2) {
            float4 pair = packed.read(uint2(p.x / 2, p.y));
            yuv = float3((p.x & 1) ? pair.b : pair.r, pair.g, pair.a);
        } else if (params.x == 3) {
            uint2 even = uint2(p.x & ~1u, p.y);
            yuv = float3(pixel.r, packed.read(even).g, packed.read(even + uint2(1, 0)).g);
        } else {
            yuv = pixel.gbr;
        }
        yuv = yuv * 255.0 - float3(params.y ? 16.0 : 0.0, 128, 128);
        yuv /= params.y ? float3(219, 224, 224) : float3(255);
        float3 rgb = float3(yuv.x + 1.5748 * yuv.z,
                            yuv.x - 0.187324 * yuv.y - 0.468124 * yuv.z,
                            yuv.x + 1.8556 * yuv.y);
        return float4(saturate(rgb), 1);
    }
    """

    private static let source = decoderSource + """

    kernel void displayRGB(texture2d<float, access::sample> packed [[texture(0)]],
                           texture2d<float, access::read> uv [[texture(1)]],
                           texture2d<float, access::write> out [[texture(2)]],
                           constant uint2 &params [[buffer(0)]],
                           uint2 p [[thread_position_in_grid]]) {
        out.write(sourceRGB(packed, uv, params, p), p);
    }
    """
}

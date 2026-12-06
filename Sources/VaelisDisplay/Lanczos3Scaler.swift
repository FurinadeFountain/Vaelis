import Foundation
import Metal
import VaelisCore

/// Separable Lanczos3 in one dispatch. Horizontal reconstructions live in tile
/// memory, not a second full-resolution surface. No CPU access to image data.
final class Lanczos3Scaler {
    private let pipeline: any MTLComputePipelineState
    private let arguments: any MTL4ArgumentTable
    let phases: any MTLBuffer

    init(context: Metal4Context) throws {
        let function = MTL4LibraryFunctionDescriptor()
        function.library = try context.makeLibrary(source: Self.source, name: "VaelisLanczos3")
        function.name = "lanczos3AR"
        let descriptor = MTL4ComputePipelineDescriptor()
        descriptor.computeFunctionDescriptor = function
        pipeline = try context.compiler.makeComputePipelineState(descriptor: descriptor, compilerTaskOptions: nil)
        let table = MTL4ArgumentTableDescriptor()
        table.maxTextureBindCount = 2
        table.maxBufferBindCount = 1
        arguments = try context.device.makeArgumentTable(descriptor: table)

        // Six normalized windowed-sinc coefficients per phase; shared across
        // both axes, all resolutions and input/output formats.
        var weights = [SIMD8<Float16>]()
        for phase in 0...1024 {
            var row = SIMD8<Double>(repeating: 0)
            for tap in 0..<6 {
                let x = Double(tap - 2) - Double(phase) / 1024
                if x == 0 { row[tap] = 1 }
                else if abs(x) < 3 {
                    let a = Double.pi * x
                    row[tap] = 3 * sin(a) * sin(a / 3) / (a * a)
                }
            }
            weights.append(SIMD8<Float16>(row / row.sum()))
        }
        guard let phases = context.device.makeBuffer(bytes: weights, length: weights.count * MemoryLayout<SIMD8<Float16>>.stride,
                                                     options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Lanczos3 phase table")
        }
        self.phases = phases
    }

    func encode(input: any MTLTexture, output: any MTLTexture, buffer: any MTL4CommandBuffer) throws {
        guard let encoder = buffer.makeComputeCommandEncoder() else {
            throw VaelisError.gpuExecutionFailed("Cannot create Lanczos3 encoder")
        }
        arguments.setTexture(input.gpuResourceID, index: 0)
        arguments.setTexture(output.gpuResourceID, index: 1)
        arguments.setAddress(phases.gpuAddress, index: 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setArgumentTable(arguments)
        let rows = max(1, min(8, 8 * output.height / input.height))
        encoder.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: (output.width + 31) / 32, height: (output.height + rows - 1) / rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        encoder.endEncoding()
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    struct Phase { half4 a, b; };

    inline half4 reconstruct(thread half4 (&s)[6], Phase w) {
        // Accumulate relative to the center so constant fields are bit-exact.
        half4 r = s[2] + (s[0]-s[2])*w.a.x + (s[1]-s[2])*w.a.y +
                         (s[3]-s[2])*w.a.w + (s[4]-s[2])*w.b.x + (s[5]-s[2])*w.b.y;
        half4 lo = min(min(s[1], s[2]), min(s[3], s[4]));
        half4 hi = max(max(s[1], s[2]), max(s[3], s[4]));
        return clamp(r, lo, hi);
    }

    kernel void lanczos3AR(texture2d<half, access::read> src [[texture(0)]],
                           texture2d<half, access::write> dst [[texture(1)]],
                           constant Phase *phases [[buffer(0)]],
                           uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
        threadgroup half4 horizontal[14][32];
        int2 size(src.get_width(), src.get_height());
        float2 ratio = float2(size) / float2(dst.get_width(), dst.get_height());
        int rows = clamp(int(8u * dst.get_height() / src.get_height()), 1, 8);
        int x = int(g.x * 32 + t.x), y0 = int(g.y) * rows;
        float sx = (x + 0.5f) * ratio.x - 0.5f;
        int ix = int(floor(sx));
        Phase wx = phases[uint(round(fract(sx) * 1024))];
        int first = int(floor((y0 + 0.5f) * ratio.y - 0.5f)) - 2;
        int last = int(floor((y0 + rows - 0.5f) * ratio.y - 0.5f)) + 3;
        for (int row = int(t.y); row <= last - first; row += 8) {
            half4 taps[6];
            int sy = clamp(first + row, 0, size.y - 1);
            for (int i = 0; i < 6; ++i)
                taps[i] = src.read(uint2(clamp(ix + i - 2, 0, size.x - 1), sy));
            horizontal[row][t.x] = reconstruct(taps, wx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int y = y0 + int(t.y);
        if (t.y >= uint(rows) || x >= int(dst.get_width()) || y >= int(dst.get_height())) return;
        float sy = (y + 0.5f) * ratio.y - 0.5f;
        int offset = int(floor(sy)) - 2 - first;
        half4 taps[6];
        for (int i = 0; i < 6; ++i) taps[i] = horizontal[offset+i][t.x];
        dst.write(reconstruct(taps, phases[uint(round(fract(sy) * 1024))]), uint2(x,y));
    }
    """
}

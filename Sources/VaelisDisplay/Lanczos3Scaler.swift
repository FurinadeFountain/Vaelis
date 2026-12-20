import Foundation
import Metal
import VaelisCore

/// Separable Lanczos3 in one dispatch. Horizontal reconstructions live in tile
/// memory, not a second full-resolution surface. No CPU access to image data.
final class Lanczos3Scaler {
    private struct CompositeParams {
        var tone = SIMD4<Float>.zero // boost, knee, resolved headroom, P3 vibrance
        var support = SIMD4<Int32>.zero // x/y radii, then x/y anti-ringing radii
    }

    private struct Variant: Hashable {
        let minify: Bool
        let transform: UInt32
    }

    private let context: Metal4Context
    private let library: any MTLLibrary
    private var pipelines: [Variant: any MTLComputePipelineState] = [:]
    private let arguments: any MTL4ArgumentTable
    private let parameters: any MTLBuffer
    private let phases: any MTLBuffer
    private var lowPass: (size: SIMD4<Int>, weights: any MTLBuffer, support: SIMD4<Int32>)?

    private static func lanczos3(_ x: Double) -> Double {
        if x == 0 { return 1 }
        guard abs(x) < 3 else { return 0 }
        let a = Double.pi * x
        return 3 * sin(a) * sin(a / 3) / (a * a)
    }

    init(context: Metal4Context) throws {
        self.context = context
        library = try context.makeLibrary(source: Self.source, name: "VaelisLanczos3")
        let table = MTL4ArgumentTableDescriptor()
        table.maxTextureBindCount = 2
        table.maxBufferBindCount = 2
        arguments = try context.device.makeArgumentTable(descriptor: table)
        guard let parameters = context.device.makeBuffer(length: MemoryLayout<CompositeParams>.stride,
                                                         options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Lanczos3 composite parameters")
        }
        self.parameters = parameters

        // Six normalized windowed-sinc coefficients per phase; shared across
        // both axes, all enlargement ratios and input/output formats.
        var weights = [SIMD8<Float16>]()
        for phase in 0...1024 {
            var row = SIMD8<Double>(repeating: 0)
            for tap in 0..<6 {
                row[tap] = Self.lanczos3(Double(tap - 2) - Double(phase) / 1024)
            }
            weights.append(SIMD8<Float16>(row / row.sum()))
        }
        guard let phases = context.device.makeBuffer(bytes: weights, length: weights.count * MemoryLayout<SIMD8<Float16>>.stride,
                                                     options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Lanczos3 phase table")
        }
        self.phases = phases
    }

    private func pipeline(for variant: Variant) throws -> any MTLComputePipelineState {
        if let cached = pipelines[variant] { return cached }
        let function = MTL4LibraryFunctionDescriptor()
        function.library = library
        function.name = variant.minify ? "lanczos3ARMinify" : "lanczos3AR"
        var transform = variant.transform
        let constants = MTLFunctionConstantValues()
        constants.setConstantValue(&transform, type: .uint, index: 0)
        let specialized = MTL4SpecializedFunctionDescriptor()
        specialized.functionDescriptor = function
        specialized.constantValues = constants
        let descriptor = MTL4ComputePipelineDescriptor()
        descriptor.computeFunctionDescriptor = specialized
        let state = try context.compiler.makeComputePipelineState(descriptor: descriptor, compilerTaskOptions: nil)
        pipelines[variant] = state
        return state
    }

    /// One record per destination coordinate: first source index, then 2r
    /// normalized taps. Rebuild only on resize. The table is O(input + output)
    /// per axis even for tiny windows; no support truncation beyond 4:1.
    private func minificationWeights(size: SIMD4<Int>, params: inout CompositeParams) throws -> any MTLBuffer {
        if let lowPass, lowPass.size == size {
            params.support = lowPass.support
            return lowPass.weights
        }
        var records = [Float]()
        records.reserveCapacity(6 * (size.x + size.y) + 3 * (size.z + size.w))
        for axis in 0..<2 {
            let count = size[axis + 2]
            let ratio = Double(size[axis]) / Double(count)
            let scale = ratio > 1.01 ? ratio : 1
            let radius = Int(ceil(3 * scale))
            params.support[axis] = Int32(radius)
            params.support[axis + 2] = Int32(ceil(2 * scale))
            var taps = [Double](repeating: 0, count: 2 * radius)
            for p in 0..<count {
                let center = (Double(p) + 0.5) * ratio - 0.5
                let first = Int(floor(center)) + 1 - radius
                var sum = 0.0
                for k in taps.indices {
                    taps[k] = Self.lanczos3((Double(first + k) - center) / scale)
                    sum += taps[k]
                }
                records.append(Float(first))
                for tap in taps { records.append(Float(tap / sum)) }
            }
        }
        guard let weights = context.device.makeBuffer(bytes: records, length: records.count * MemoryLayout<Float>.stride,
                                                      options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Lanczos3 low-pass table for \(size)")
        }
        lowPass = (size, weights, params.support)
        return weights
    }

    /// Argument table and constants belong to one serial display slot.
    struct Pass {
        let minify: Bool
        let pipeline: any MTLComputePipelineState
        let arguments: any MTL4ArgumentTable
        let groups: MTLSize

        func encode(buffer: any MTL4CommandBuffer) throws {
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw VaelisError.gpuExecutionFailed("Cannot create Lanczos3 encoder")
            }
            encoder.setComputePipelineState(pipeline)
            encoder.setArgumentTable(arguments)
            encoder.dispatchThreadgroups(threadgroupsPerGrid: groups,
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            encoder.endEncoding()
        }
    }

    func prepare(input: any MTLTexture, output: any MTLTexture, composite: CompositeOptions?,
                 residency: any MTLResidencySet) throws -> Pass {
        let minify = input.width * 100 > output.width * 101 || input.height * 100 > output.height * 101
        var params = CompositeParams()
        var transform: UInt32 = 0
        if let composite {
            let edr = composite.color.edr
            if edr.isEnabled {
                transform = 3
                params.tone = SIMD4(edr.highlightBoost, edr.kneeStart,
                                    edr.resolvedHeadroom(composite.screenHeadroom), edr.gamutVibrance)
            } else {
                switch composite.color.colorSpace {
                case .rec709: transform = 0
                case .sRGB: transform = 1
                case .displayP3: transform = 2
                }
            }
        }
        let state = try pipeline(for: Variant(minify: minify, transform: transform))
        let size = SIMD4(input.width, input.height, output.width, output.height)
        let weights = minify ? try minificationWeights(size: size, params: &params) : phases
        residency.addAllocation(weights)
        arguments.setAddress(weights.gpuAddress, index: 0)
        if minify || transform != 0 {
            parameters.contents().storeBytes(of: params, as: CompositeParams.self)
            residency.addAllocation(parameters)
            arguments.setAddress(parameters.gpuAddress, index: 1)
        }
        arguments.setTexture(input.gpuResourceID, index: 0)
        arguments.setTexture(output.gpuResourceID, index: 1)
        let rows = minify ? 8 : max(1, min(8, 8 * output.height / input.height))
        let groups = MTLSize(width: (output.width + 31) / 32, height: (output.height + rows - 1) / rows, depth: 1)
        return Pass(minify: minify, pipeline: state, arguments: arguments, groups: groups)
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    constant uint outputTransform [[function_constant(0)]];
    struct CompositeParams { float4 tone; int4 support; };

    // Keep in sync with DisplayComposite's enhanced, pointwise branch.
    inline float4 displayPixel(half4 value, constant CompositeParams &c) {
        // Plain Rec.709 uses the unorm drawable clamp. When staging, leave
        // the reconstructed FP16 value untouched for DisplayComposite.
        if (outputTransform == 0) return float4(value);
        float3 code = saturate(float3(value.rgb));
        // The former SDR staging surface was BGRA8Unorm. Preserve its
        // code-value quantization before the EOTF, not after it.
        if (outputTransform != 3) code = rint(code * 255.0) / 255.0;
        // Match the macOS ITU-R 709 display profile (2.4 EOTF), not the camera OETF.
        float3 linear = pow(code, float3(2.4));
        float lift = 0.0;
        if (outputTransform == 3) {
            // Hybrid luma + channel-peak key so saturated red/blue neon & fire lift
            // alongside white speculars while midtones below knee stay ColorSync-exact.
            float luminance = dot(linear, float3(0.2126, 0.7152, 0.0722));
            float peak = max(linear.r, max(linear.g, linear.b));
            float key = mix(luminance, peak, 0.45);
            float knee = pow(c.tone.y, 2.4);
            float t = saturate((key - knee) / max(1.0 - knee, 1e-4));
            float shoulder = t * t * (3.0 - 2.0 * t);
            float specular = pow(t, 2.2);
            lift = mix(shoulder, specular, 0.45);
            float targetPeak = min(c.tone.x, c.tone.z);
            float gain = 1.0 + lift * (targetPeak - 1.0);
            linear *= min(gain, c.tone.z / max(peak, 1e-6));
        }
        if (outputTransform >= 2) {
            // D65 linear Rec.709 -> linear Display P3; Metal matrices take columns.
            linear = float3x3(float3(0.822462, 0.033194, 0.017083),
                              float3(0.177538, 0.966806, 0.072397),
                              float3(0, 0, 0.910520)) * linear;
            // P3 vibrance applies only above the EDR knee (lift > 0). It leaves below-knee
            // shadows, midtones and skin tones, as well as all D65 neutrals, bit-exact.
            if (outputTransform == 3 && c.tone.w > 0.001 && lift > 0.0 && any(code != code.xxx)) {
                float yP3 = dot(linear, float3(0.228975, 0.691739, 0.079287));
                if (yP3 > 1e-5 && yP3 < c.tone.z) {
                    float3 chroma = linear - float3(yP3);
                    // The most negative and most positive slopes hit the two
                    // gamut faces first. Limit chroma, never the entire RGB vector.
                    float lo = min3(chroma.r, chroma.g, chroma.b);
                    float hi = max3(chroma.r, chroma.g, chroma.b);
                    float satBoost = 1.0 + c.tone.w * lift;
                    float maxScale = lo < 0 ? yP3 / -lo : satBoost;
                    if (hi > 0) maxScale = min(maxScale, (c.tone.z - yP3) / hi);
                    float applied = min(satBoost, maxScale);
                    linear = float3(yP3) + chroma * applied;
                }
                linear = clamp(linear, float3(0.0), float3(c.tone.z));
            }
        }
        float3 result = linear;
        if (outputTransform != 3) {
            result = select(1.055 * pow(linear, float3(1.0 / 2.4)) - 0.055,
                            12.92 * linear, linear <= 0.0031308);
        }
        return float4(result, 1);
    }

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
                           texture2d<float, access::write> dst [[texture(1)]],
                           constant Phase *phases [[buffer(0)]],
                           constant CompositeParams &c [[buffer(1)]],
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
        half4 value = reconstruct(taps, phases[uint(round(fract(sy) * 1024))]);
        dst.write(displayPixel(value, c), uint2(x,y));
    }

    // Clamp to the two inner lobes on each axis. Stream the footprint in
    // 32-row strips so even extreme reductions use only 8 KiB of tile memory.
    kernel void lanczos3ARMinify(texture2d<half, access::read> src [[texture(0)]],
                                 texture2d<float, access::write> dst [[texture(1)]],
                                 device const float *weights [[buffer(0)]],
                                 constant CompositeParams &c [[buffer(1)]],
                                 uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
        threadgroup half4 horizontal[32][32];
        uint2 p = g * uint2(32, 8) + t;
        uint2 extent(dst.get_width(), dst.get_height());
        uint2 q = min(p, extent - 1);
        int2 radius = c.support.xy, margin = radius - c.support.zw;
        int2 taps = radius * 2;
        int2 stride = taps + 1;
        device const float *wx = weights + q.x * stride.x;
        device const float *rows = weights + extent.x * stride.x;
        device const float *wy = rows + q.y * stride.y;
        int x0 = int(wx[0]), y0 = int(wy[0]);
        int first = int(rows[g.y * 8 * stride.y]);
        int end = int(rows[min(g.y * 8 + 7, extent.y - 1) * stride.y]) + taps.y;
        float4 sum(0);
        half4 lo(INFINITY), hi(-INFINITY);
        for (int base = first; base < end; base += 32) {
            int count = min(32, end - base);
            for (int row = int(t.y); row < count; row += 8) {
                int sy = clamp(base + row, 0, int(src.get_height()) - 1);
                float4 h(0);
                half4 low(INFINITY), high(-INFINITY);
                for (int i = 0; i < taps.x; ++i) {
                    half4 s = src.read(uint2(clamp(x0 + i, 0, int(src.get_width()) - 1), sy));
                    h += float4(s) * wx[i+1];
                    if (i >= margin.x && i < taps.x - margin.x) {
                        low = min(low, s);
                        high = max(high, s);
                    }
                }
                horizontal[row][t.x] = clamp(half4(h), low, high);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = max(0, base - y0); j < min(taps.y, base + count - y0); ++j) {
                half4 s = horizontal[y0 + j - base][t.x];
                sum += float4(s) * wy[j+1];
                if (j >= margin.y && j < taps.y - margin.y) {
                    lo = min(lo, s);
                    hi = max(hi, s);
                }
            }
            if (base + count < end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (all(p < extent)) dst.write(displayPixel(clamp(half4(sum), lo, hi), c), p);
    }
    """
}

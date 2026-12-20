import Metal
import VaelisCore

/// Final display transform. The enhanced image arrives at drawable resolution;
/// only the intentionally unenhanced comparison uses native source texels.
final class DisplayComposite {
    private struct Constants {
        let source: SIMD4<UInt32> // unpack mode, limited range, native width and height
        let flags: SIMD4<UInt32>  // divider column, split enabled, output transform, calibration pattern
        let tone: SIMD4<Float>    // highlight boost, code-space knee, display headroom, P3 vibrance
        let detail: SIMD4<Float>  // casStrength, unused, unused, unused
    }

    private let pipeline: any MTLComputePipelineState
    private let arguments: any MTL4ArgumentTable
    let parameters: any MTLBuffer

    init(context: Metal4Context) throws {
        let function = MTL4LibraryFunctionDescriptor()
        function.library = try context.makeLibrary(source: DisplayColorConversion.decoderSource + Self.source,
                                                   name: "VaelisDisplayComposite")
        function.name = "displayComposite"
        let desc = MTL4ComputePipelineDescriptor()
        desc.computeFunctionDescriptor = function
        let table = MTL4ArgumentTableDescriptor()
        table.maxTextureBindCount = 4
        table.maxBufferBindCount = 1
        pipeline = try context.compiler.makeComputePipelineState(descriptor: desc, compilerTaskOptions: nil)
        arguments = try context.device.makeArgumentTable(descriptor: table)
        guard let storage = context.device.makeBuffer(length: MemoryLayout<Constants>.stride, options: .storageModeShared) else {
            throw VaelisError.metal4SetupFailed("Display composite parameters")
        }
        parameters = storage
    }

    func encode(enhanced: any MTLTexture, raw: CapturedFrame, output: any MTLTexture,
                options: CompositeOptions, scalerStages: MTLStages, buffer: any MTL4CommandBuffer) throws {
        let edr = options.color.edr
        let transform: UInt32
        if edr.isEnabled {
            transform = 3 // extended linear Display P3
        } else {
            switch options.color.colorSpace {
            case .rec709: transform = 0
            case .sRGB: transform = 1
            case .displayP3: transform = 2
            }
        }
        let constants = Constants(
            source: SIMD4(DisplayColorConversion.mode(for: raw), raw.colorRange == .videoRange ? 1 : 0,
                          UInt32(raw.width), UInt32(raw.height)),
            flags: SIMD4(UInt32((Float(output.width) * options.split.dividerPosition).rounded()),
                         options.split.isEnabled ? 1 : 0, transform, options.calibrationPattern ? 1 : 0),
            tone: SIMD4(edr.highlightBoost, edr.kneeStart, edr.resolvedHeadroom(options.screenHeadroom), edr.gamutVibrance),
            detail: SIMD4(options.color.casStrength, 0, 0, 0))
        parameters.contents().storeBytes(of: constants, as: Constants.self)
        arguments.setAddress(parameters.gpuAddress, index: 0)
        arguments.setTexture(enhanced.gpuResourceID, index: 0)
        arguments.setTexture(raw.textures[0].gpuResourceID, index: 1)
        arguments.setTexture(raw.textures[raw.textures.count - 1].gpuResourceID, index: 2)
        arguments.setTexture(output.gpuResourceID, index: 3)
        guard let encoder = buffer.makeComputeCommandEncoder() else {
            throw VaelisError.gpuExecutionFailed("Cannot create display composite encoder")
        }
        // A native decode already publishes its writes; RGB producers have
        // queue event fences. Only scaling creates another dependency here.
        if !scalerStages.isEmpty {
            encoder.barrier(afterQueueStages: scalerStages, beforeStages: .dispatch, visibilityOptions: .device)
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setArgumentTable(arguments)
        encoder.dispatchThreads(threadsPerGrid: MTLSize(width: output.width, height: output.height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
        encoder.endEncoding()
    }

    private static let source = """

    struct Composite { uint4 source; uint4 flags; float4 tone; float4 detail; };

    // Input is nonlinear Rec.709 code, so this is perceptual Y', not linear light.
    inline float3 sharpenLuma(texture2d<float, access::read> tex, uint2 p, float strength) {
        const float3 coefficients(0.2126, 0.7152, 0.0722);
        float3 rgb = saturate(tex.read(p).rgb);
        float y = dot(rgb, coefficients), low = y, high = y, sum = 0;
        int2 limit(tex.get_width() - 1, tex.get_height() - 1);
        // Binomial low-pass, expressed around the center to preserve DC exactly.
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                if (i == 0 && j == 0) continue;
                uint2 q = uint2(clamp(int2(p) + int2(i,j), int2(0), limit));
                float neighbor = dot(saturate(tex.read(q).rgb), coefficients);
                low = min(low, neighbor);
                high = max(high, neighbor);
                sum += (y - neighbor) * ((i == 0 || j == 0) ? 2.0 : 1.0);
            }
        }
        float span = high - low;
        float gate = smoothstep(4.0/255.0, 0.055, span) * (1.0 - smoothstep(0.35, 0.65, span));
        float delta = (3.0 * strength) * gate * (sum / 16.0);
        // A common offset preserves Cb/Cr. Limit its magnitude before any channel clips.
        float room = delta > 0 ? min(high - y, 1.0 - max3(rgb.r, rgb.g, rgb.b))
                               : min(y - low, min3(rgb.r, rgb.g, rgb.b));
        return rgb + delta * (room / max(room + abs(delta), 1e-8));
    }

    /// GPU-generated 4-zone SDR Rec.709 calibration chart evaluated through the exact
    /// live DisplayComposite EOTF + XDR EDR + P3 vibrance pipeline.
    /// Returns (Rec.709 code, bypassEDRReferenceFlag).
    inline float4 calibrationChartPixel(float2 uv, float aspect) {
        // Dark neutral surround (Rec.709 0.08) so eyes judge highlight & chroma accurately
        float3 bg = float3(0.08);

        // Zone 1 (top, y in [0.06, 0.34]): Highlight Clipping & EDR Lift Ramp
        // Leftmost box: 100% SDR reference white (bypassEDR = 1.0)
        // Next 5 boxes: 0.72 (knee), 0.85, 0.92, 0.96, 1.00 with nested contrast diamonds
        // (PS5-style "barely visible diamond" highlight clip check)
        if (uv.y >= 0.06 && uv.y <= 0.34 && uv.x >= 0.05 && uv.x <= 0.95) {
            float localX = (uv.x - 0.05) / 0.90;
            float localY = (uv.y - 0.06) / 0.28;
            int idx = clamp(int(floor(localX * 6.0)), 0, 5);
            float cellX = fract(localX * 6.0);
            if (cellX < 0.03 || cellX > 0.97) { return float4(bg, 0.0); }

            // Thin white border around SDR reference box (idx == 0)
            if (idx == 0) {
                if (cellX < 0.06 || cellX > 0.94 || localY < 0.04 || localY > 0.96) {
                    return float4(float3(0.45), 1.0);
                }
                return float4(float3(1.0), 1.0); // Reference SDR white (locked 1.0x)
            }

            float levels[5] = { 0.72, 0.85, 0.92, 0.96, 1.00 };
            float diamondLevels[5] = { 0.76, 0.89, 0.95, 0.99, 0.96 };
            float baseV = levels[idx - 1];
            float diamV = diamondLevels[idx - 1];
            float2 d = abs(float2((cellX - 0.5) * 0.90 / 6.0 * aspect, (localY - 0.5) * 0.28));
            float dist = d.x + d.y;
            float v = (dist < 0.055) ? diamV : baseV;
            return float4(float3(v), 0.0);
        }

        // Zone 2 (upper-middle, y in [0.38, 0.50]): Midtone & Shadow Anchor (0% .. 70%)
        // All steps are <= kneeStart (0.70), proving midtones & shadows stay invariant under EDR.
        if (uv.y >= 0.38 && uv.y <= 0.50 && uv.x >= 0.05 && uv.x <= 0.95) {
            float localX = (uv.x - 0.05) / 0.90;
            int step = clamp(int(floor(localX * 8.0)), 0, 7);
            float gray[8] = { 0.00, 0.05, 0.12, 0.20, 0.32, 0.45, 0.58, 0.70 };
            float cellX = fract(localX * 8.0);
            if (cellX < 0.015 || cellX > 0.985) { return float4(bg, 0.0); }
            return float4(float3(gray[step]), 0.0);
        }

        // Zone 3 (lower-middle, y in [0.54, 0.76]): Neon Primaries + Skin-Tone & Neutral Anchors
        // Top half: 6 saturated Rec.709 primaries (R, G, B, C, M, Y) ramping 0.72 -> 1.00 vertically
        // Bottom half: 3 realistic skin-tone patches + 3 neutral gray patches (watch for over-saturation!)
        if (uv.y >= 0.54 && uv.y <= 0.76 && uv.x >= 0.05 && uv.x <= 0.95) {
            float localX = (uv.x - 0.05) / 0.90;
            float localY = (uv.y - 0.54) / 0.22;
            int col = clamp(int(floor(localX * 6.0)), 0, 5);
            float cellX = fract(localX * 6.0);
            if (cellX < 0.025 || cellX > 0.975 || abs(localY - 0.54) < 0.03) { return float4(bg, 0.0); }
            if (localY < 0.54) {
                float3 primaries[6] = {
                    float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1),
                    float3(0, 1, 1), float3(1, 0, 1), float3(1, 1, 0)
                };
                float t = localY / 0.54;
                float scale = mix(0.72, 1.00, t);
                return float4(primaries[col] * scale, 0.0);
            } else {
                // Bottom row: 3 natural skin tones (light / medium / deep) + 3 D65 neutrals
                float3 anchors[6] = {
                    float3(0.84, 0.67, 0.56), // fair skin
                    float3(0.71, 0.52, 0.40), // medium skin
                    float3(0.45, 0.30, 0.22), // deep skin
                    float3(0.25, 0.25, 0.25), // dark gray
                    float3(0.50, 0.50, 0.50), // mid gray
                    float3(0.85, 0.85, 0.85)  // bright highlight neutral
                };
                return float4(anchors[col], 0.0);
            }
        }

        // Zone 4 (bottom, y in [0.80, 0.94]): Smooth Blue Sky Gradient + Fine Contrast Bar
        if (uv.y >= 0.80 && uv.y <= 0.94 && uv.x >= 0.05 && uv.x <= 0.95) {
            float localX = (uv.x - 0.05) / 0.90;
            float3 deepSky = float3(0.18, 0.30, 0.52);
            float3 horizon = float3(0.96, 0.97, 0.95);
            return float4(mix(deepSky, horizon, localX), 0.0);
        }

        return float4(bg, 0.0);
    }

    kernel void displayComposite(texture2d<float, access::read> enhanced [[texture(0)]],
                                 texture2d<float, access::sample> raw [[texture(1)]],
                                 texture2d<float, access::read> uv [[texture(2)]],
                                 texture2d<float, access::write> out [[texture(3)]],
                                 constant Composite &c [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        bool calibrate = c.flags.w != 0;
        bool split = !calibrate && (c.flags.y != 0);
        int offset = int(p.x) - int(c.flags.x);
        if (split && (offset == -1 || offset == 0)) {
            out.write(float4(1), p); // two physical pixels, SDR reference white even on XDR
            return;
        }
        bool baseline = split && offset < 0;
        float3 code;
        if (calibrate) {
            float2 extent(out.get_width(), out.get_height());
            float2 normUV = (float2(p) + 0.5) / extent;
            float4 chart = calibrationChartPixel(normUV, extent.x / max(extent.y, 1.0));
            code = chart.rgb;
            if (chart.a > 0.5) { baseline = true; } // Reference SDR white bypasses EDR lift
        } else if (baseline) {
            float2 extent(out.get_width(), out.get_height());
            uint2 native = uint2((float2(p) + 0.5) * float2(c.source.zw) / extent);
            code = sourceRGB(raw, uv, c.source.xy, min(native, c.source.zw - 1)).rgb;
        } else if (c.detail.x > 0) {
            code = sharpenLuma(enhanced, p, c.detail.x);
        } else {
            code = enhanced.read(p).rgb;
        }
        code = saturate(code);
        if (c.flags.z == 0) { out.write(float4(code, 1), p); return; }

        // Match the macOS ITU-R 709 display profile (2.4 EOTF), not the camera OETF.
        float3 linear = pow(code, float3(2.4));
        float lift = 0.0;
        if (c.flags.z == 3 && !baseline) {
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
        if (c.flags.z >= 2) {
            // D65 linear Rec.709 -> linear Display P3; Metal matrices take columns.
            linear = float3x3(float3(0.822462, 0.033194, 0.017083),
                              float3(0.177538, 0.966806, 0.072397),
                              float3(0, 0, 0.910520)) * linear;
            // P3 vibrance applies only above the EDR knee (lift > 0). It leaves below-knee
            // shadows, midtones and skin tones, as well as all D65 neutrals, bit-exact.
            if (c.flags.z == 3 && !baseline && c.tone.w > 0.001 && lift > 0.0 && any(code != code.xxx)) {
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
        if (c.flags.z != 3) {
            result = select(1.055 * pow(linear, float3(1.0 / 2.4)) - 0.055,
                            12.92 * linear, linear <= 0.0031308);
        }
        out.write(float4(result, 1), p);
    }
    """
}

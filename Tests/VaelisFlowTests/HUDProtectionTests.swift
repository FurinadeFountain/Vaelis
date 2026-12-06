import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowFixture {
    // Binary channels make the integer-motion oracle exact in BGRA8 and FP16.
    // Lower band: the two inputs agree on flat stripes but the midpoint differs.
    static let hudSource = """
    bool glyph(int2 p) {
        int2 center = abs(p - int2(1920,1080));
        return (center.x == 0 && center.y <= 23) || (center.y == 0 && center.x <= 23)
            || (p.x >= 40 && p.x < 180 && p.y >= 48 && p.y < 100 && p.y % 5 == 0);
    }
    half3 background(int2 p) {
        if (p.y >= 1800) return half3((p.x & 8) != 0);
        return half3(bool(p.x & 16), hashPixel(p), 0);
    }
    kernel void seedHUD(texture2d<half,access::write> dst [[texture(0)]],
                        constant int2& shift [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        dst.write(half4(glyph(int2(p)) ? half3(1) : background(int2(p)-shift),1),p);
    }
    kernel void seedHUDLuma(texture2d<half,access::write> dst [[texture(0)]],
                            constant int2& shift [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        half3 rgb = glyph(int2(p)) ? half3(1) : background(int2(p) - shift);
        dst.write(half4((16.0h + 219.0h * dot(rgb,half3(0.21h,0.72h,0.07h)))/255.0h),p);
    }
    // Report the full frame in disjoint groups: glyph, protected box/feather,
    // moving background, and flat translating stripes. No perimeter exclusion.
    kernel void checkHUD(texture2d<half,access::read> out [[texture(0)]],
                         texture2d<half,access::read> off [[texture(1)]],
                         texture2d<half,access::read> current [[texture(2)]],
                         device atomic_uint* errors [[buffer(0)]], constant uint& mode [[buffer(1)]],
                         uint2 p [[thread_position_in_grid]]) {
        int2 pos = int2(p), maxp(3839,2159), dx(8,0);
        float2 uv = float2(p)+0.5f;
        float2 d1 = max(float2(30,40)-uv,uv-float2(196,110));
        float2 d2 = max(float2(1888,1048)-uv,uv-float2(1952,1112));
        float d = min(max(d1.x,d1.y),max(d2.x,d2.y));
        float weight = 1 - smoothstep(0.0f,6.0f,d);
        half3 bg = (background(clamp(pos-dx,0,maxp)) + background(clamp(pos+dx,0,maxp)-2*dx))*0.5h;
        half3 expected = glyph(pos) ? half3(1) : bg;
        if (mode == 1) expected = half3(mix(float3(off.read(p).rgb),float3(current.read(p).rgb),weight));
        uint group = glyph(pos) ? 0 : ((d<6) ? 1 : (p.y>=1800 ? 3 : 2));
        if (any(abs(out.read(p).rgb - expected) > (mode == 1 && weight>0 && weight<1 ? 0.0005h : 0.0h)))
            atomic_fetch_add_explicit(&errors[group],1u,memory_order_relaxed);
    }
    """

    func hudErrors(_ out: CapturedFrame, off: CapturedFrame, current: CapturedFrame, mask: Bool) async throws -> SIMD4<UInt32> {
        let counters = try #require(context.device.makeBuffer(length: 16, options: .storageModeShared))
        counters.contents().storeBytes(of: SIMD4<UInt32>.zero, as: SIMD4<UInt32>.self)
        slot.begin()
        for (i, frame) in [out,off,current].enumerated() { slot.bind(frame.textures[0], table: 0, index: i) }
        slot.bind(counters, table: 0, index: 0)
        try slot.constant(mask ? UInt32(1) : UInt32(0), table: 0, index: 1)
        try slot.dispatch(checkHUD, table: 0, width: spec.width, height: spec.height)
        _ = try await slot.finish(waits: [out.readyPoint,off.readyPoint,current.readyPoint])
        return counters.contents().load(as: SIMD4<UInt32>.self)
    }
}

extension FlowTests {
    @Test func protectionConfigValidation() throws {
        let bad = HUDMaskRect(x: -0.25, y: 0.75, width: 0.75, height: 3)
        #expect(bad == HUDMaskRect(x: 0, y: 0.75, width: 0.5, height: 0.25))
        var config = HUDProtectionConfig(preset: .custom, customRects: Array(repeating: bad, count: 12))
        #expect(config.rects.count == 8)
        config.staticDiffThreshold = -.infinity
        config.staticEdgeBoost = 10
        config.featherPixels = -1
        #expect(config.staticDiffThreshold == 0.035 && config.staticEdgeBoost == 1 && config.featherPixels == 0)
        let json = try JSONEncoder().encode(config)
        #expect(try JSONDecoder().decode(HUDProtectionConfig.self, from: json) == config)
        #expect(MemoryLayout<HUDProtectionParams>.stride == 160)
        let automatic = HUDProtectionParams(.init(preset: .none, staticGuardEnabled: true))
        #expect(automatic.guardEnabled == 1 && automatic.count == 0)
        #expect(!HUDProtectionConfig(preset: .none, staticGuardEnabled: false).isEnabled)
        let masksOnly = HUDProtectionParams(.init(preset: .actionRPG, staticGuardEnabled: false))
        #expect(masksOnly.guardEnabled == 0 && masksOnly.count == 3)
        #expect(HUDProtectionConfig.defaultGameplay.isEnabled)
    }

    @Test func compressedStaticStrokeSurvivesAnUnrelatedBackgroundFlow() async throws {
        let f = try FlowFixture(width: 128, height: 64)
        func input(_ index: UInt64) throws -> CapturedFrame {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 128,
                                                              height: 64, mipmapped: false)
            d.storageMode = .shared
            d.usage = .shaderRead
            let texture = try #require(f.context.device.makeTexture(descriptor: d))
            let stroke: [Float] = [0.22,0.22,0.49,0.85,0.85,0.49,0.22,0.22]
            let pixels = (0..<(128*64)).map { offset -> SIMD4<Float16> in
                let x = offset % 128, y = offset / 128
                let onPlate = (56..<64).contains(x) && (16..<48).contains(y)
                // A stationary stroke with antialiased shoulders.
                // Both warp taps miss them. A small inter-frame level change
                // exceeds the old single-pixel temporal threshold.
                let level: Float
                if y >= 50 {
                    // Narrow foreground crosses x=32 between endpoints; that pixel
                    // shows plain background at both capture times.
                    let center = index == 1 ? 24 : 40
                    level = abs(x-center) <= 1 ? 0.9 : 0.15
                } else if x == 57 && y == 28 && index == 2 {
                    level = 1 // A moving pixel in the same SIMD tile as the stable stroke.
                } else if onPlate {
                    level = stroke[x % 8] + (index == 2 ? 0.03 : 0)
                } else {
                    level = (x - Int(index)*16) & 16 == 0 ? 0.10 : 0.35
                }
                let gray = Float16(level)
                return [gray,gray,gray,1]
            }
            pixels.withUnsafeBytes {
                texture.replace(region: MTLRegionMake2D(0,0,128,64), mipmapLevel: 0,
                                withBytes: $0.baseAddress!, bytesPerRow: 128 * 8)
            }
            return try CapturedFrame(texture: texture, presentationTimeNs: index, captureHostTimeNs: index, frameIndex: index)
        }
        let a = try input(1), b = try input(2)
        let estimator = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [-2,0,2,0])
        let field = try await estimator.estimate(previous: a, current: b)
        let w = try Metal4FrameWarper(context: f.context)
        await w.setHUDProtection(.init(preset: .none, staticGuardEnabled: true))
        let frame = try await w.midpoint(previous: a, current: b, estimate: field)
        let moving = try await f.pixel(frame.textures[0], x: 57, y: 28)
        await w.setHUDProtection(.disabled)
        let off = try await w.midpoint(previous: a, current: b, estimate: field)
        #expect(moving == (try await f.pixel(off.textures[0], x: 57, y: 28)))
        let crossing = try await f.pixel(frame.textures[0], x: 32, y: 57)
        #expect(crossing.x > 0.89)
        for x: UInt32 in [58,59,60,61] {
            let source = try await f.pixel(b.textures[0], x: x, y: 28)
            let guarded = try await f.pixel(frame.textures[0], x: x, y: 28)
            #expect(guarded == source)
        }
    }

    @Test(arguments: [MTLPixelFormat.bgra8Unorm, .rgba16Float])
    func nativeHUDWithMovingBackground(format: MTLPixelFormat) async throws {
        let f = try FlowFixture()
        let a = try await f.frame(shift: .zero, index: 1, withHUD: true, format: format)
        let b = try await f.frame(shift: [16,0], index: 2, withHUD: true, format: format)
        let id = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [-2,0,2,0])
        let field = try await id.estimate(previous: a, current: b)
        let w = try Metal4FrameWarper(context: f.context)
        let off = try await w.midpoint(previous: a, current: b, estimate: field)
        let control = try await f.hudErrors(off, off: off, current: b, mask: false)
        print("4K HUD off vs ideal (glyph, nearby, background, stripes): \(control)")
        #expect(control.x > 0 && control.y > 0)
        let boxes = [HUDMaskRect(x: 30/3840, y: 40/2160, width: 166/3840, height: 70/2160),
                     HUDMaskRect(x: 1888/3840, y: 1048/2160, width: 64/3840, height: 64/2160)]
        for mask in [true,false] {
            await w.setHUDProtection(.init(isEnabled: true, staticGuardEnabled: !mask, rects: mask ? boxes : []))
            let out = try await w.midpoint(previous: a, current: b, estimate: field)
            let errors = try await f.hudErrors(out, off: off, current: b, mask: mask)
            print("4K \(mask ? "rect + feather" : "automatic") HUD oracle: \(errors) differing / 8294400 pixels")
            #expect(errors == .zero)
        }
    }

    @Test(arguments: [PixelFormatKind.bgra8Unorm, .rgba16Float, .nv12VideoRange420v])
    func hudWarpLatencyAt4K(format: PixelFormatKind) async throws {
        let f = try FlowFixture()
        func input(_ shift: Int32, _ index: UInt64) async throws -> CapturedFrame {
            if format != .nv12VideoRange420v {
                return try await f.frame(shift: [shift,0], index: index, withHUD: true,
                                         format: format == .rgba16Float ? .rgba16Float : .bgra8Unorm)
            }
            let frame = try yuv(f, format: .r8Unorm, range: .videoRange, index: index)
            f.slot.begin()
            f.slot.bind(frame.textures[0], table: 0, index: 0)
            try f.slot.constant(SIMD2<Int32>(shift,0), table: 0, index: 0)
            try f.slot.dispatch(f.seedHUDLuma, table: 0, width: f.spec.width, height: f.spec.height)
            _ = try await f.slot.finish(waits: [])
            return frame
        }
        let a = try await input(0,1)
        let b = try await input(16,2)
        // Deliberately imperfect, subpixel flow: exercise the confidence and
        // occlusion paths rather than timing only perfectly matching taps.
        let id = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [-1.875,0,1.875,0])
        let estimate = try await id.estimate(previous: a, current: b)
        let w = try Metal4FrameWarper(context: f.context)
        var eightMasks = HUDProtectionConfig.defaultGameplay
        for i in 0..<5 {
            eightMasks.rects.append(HUDMaskRect(x: Float(i)*0.2, y: 0.83, width: 0.08, height: 0.04))
        }
        for config in [HUDProtectionConfig.disabled,eightMasks] {
            await w.setHUDProtection(config)
            var samples: [Double] = []
            for i in 0..<40 {
                let (_, ms) = try await w.timedMidpoint(previous: a, current: b, estimate: estimate)
                if i >= 10 { samples.append(ms) }
            }
            samples.sort()
            let median = (samples[14] + samples[15])/2
            print(String(format: "%@ 4K %@ HUD %@ GPU 30 warm p50 %.4f p95 %.4f ms",
                         f.context.device.name, String(describing: format), String(config.isEnabled), median, samples[28]))
            if config.isEnabled && f.context.device.name == "Apple M4 Max" { #expect(median < 0.5) }
        }
    }
}

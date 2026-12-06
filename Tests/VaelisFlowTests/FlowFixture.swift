import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

@MainActor
final class FlowFixture {
    let context: Metal4Context
    let spec: FlowModelSpec
    let slot: FlowSlot
    let seedHUD, seedHUDLuma, checkHUD: any MTLComputePipelineState
    let seed, seedEdge, check, compare, probe, poison: any MTLComputePipelineState

    init(width: Int = 3840, height: Int = 2160) throws {
        context = try Metal4Context()
        spec = try FlowModelSpec(width: width, height: height, scale: .quarter)
        slot = try FlowSlot(context.device, tables: 1)
        let library = try context.makeLibrary(source: Self.source + "\n" + Self.hudSource, name: "FlowTests")
        func pipeline(_ name: String, _ context: Metal4Context) throws -> any MTLComputePipelineState {
            let fn = MTL4LibraryFunctionDescriptor()
            fn.library = library
            fn.name = name
            let desc = MTL4ComputePipelineDescriptor()
            desc.computeFunctionDescriptor = fn
            return try context.compiler.makeComputePipelineState(descriptor: desc, compilerTaskOptions: nil)
        }
        seedHUD = try pipeline("seedHUD", context)
        seedHUDLuma = try pipeline("seedHUDLuma", context)
        checkHUD = try pipeline("checkHUD", context)
        seed = try pipeline("seed", context)
        seedEdge = try pipeline("seedEdge", context)
        check = try pipeline("checkImage", context)
        compare = try pipeline("compareFrames", context)
        probe = try pipeline("probe", context)
        poison = try pipeline("field", context)
    }

    // Distinct scanlines and nonperiodic one-pixel edges. A sign reversal, an
    // extra half factor or low-resolution color warp cannot reproduce this image.
    static let source = """
    #include <metal_stdlib>
    using namespace metal;
    uint hashPixel(int2 p) {
        uint h = as_type<uint>(p.x) * 73856093u ^ as_type<uint>(p.y) * 19349663u;
        return (h ^ (h>>7) ^ (h>>13)) & 1u;
    }
    kernel void seedEdge(texture2d<half,access::write> dst [[texture(0)]], constant uint& edge [[buffer(0)]],
                         uint2 p [[thread_position_in_grid]]) {
        half gray = p.x < edge ? 0.1h : 0.9h;
        dst.write(half4(gray,gray,gray,1),p);
    }
    kernel void seed(texture2d<half,access::write> dst [[texture(0)]], constant int2& shift [[buffer(0)]],
                     uint2 p [[thread_position_in_grid]]) {
        half v = half(hashPixel(int2(p)-shift));
        dst.write(half4(v,1-v,v,1),p);
    }
    kernel void field(texture2d<half,access::write> f [[texture(0)]], texture2d<half,access::write> m [[texture(1)]],
                      constant uint2& content [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        bool valid = all(p<content);
        f.write(valid ? half4(-2,-1,2,1) : half4(64),p);
        m.write(half4(valid ? 0.5h : 0.0h),p);
    }
    kernel void checkImage(texture2d<float,access::read> out [[texture(0)]], device atomic_uint& errors [[buffer(0)]],
                           uint2 p [[thread_position_in_grid]]) {
        int2 maxp = int2(out.get_width(),out.get_height())-1, halfShift = int2(8,4);
        float a = hashPixel(clamp(int2(p)-halfShift,0,maxp));
        float b = hashPixel(clamp(int2(p)+halfShift,0,maxp) - 2*halfShift);
        float v = (a+b)*0.5;
        if (any(out.read(p) != float4(v,1-v,v,1))) atomic_fetch_add_explicit(&errors,1u,memory_order_relaxed);
    }
    kernel void compareFrames(texture2d<half,access::read> a [[texture(0)]],
                              texture2d<half,access::read> b [[texture(1)]], device atomic_uint& errors [[buffer(0)]],
                              uint2 p [[thread_position_in_grid]]) {
        if (any(as_type<ushort4>(a.read(p)) != as_type<ushort4>(b.read(p))))
            atomic_fetch_add_explicit(&errors,1u,memory_order_relaxed);
    }
    kernel void probe(texture2d<float,access::read> t [[texture(0)]], device float4& out [[buffer(0)]],
                      constant uint2& p [[buffer(1)]]) { out = t.read(p); }
    """

    func frame(shift: SIMD2<Int32>, index: UInt64, withHUD: Bool = false, format: MTLPixelFormat = .bgra8Unorm) async throws -> CapturedFrame {
        let texture = try makeTexture(context.device, format, spec.width, spec.height)
        slot.begin()
        slot.bind(texture, table: 0, index: 0)
        try slot.constant(shift, table: 0, index: 0)
        try slot.dispatch(withHUD ? seedHUD : seed, table: 0, width: spec.width, height: spec.height)
        let (point, _) = try await slot.finish(waits: [])
        return try CapturedFrame(texture: texture, presentationTimeNs: index*1000, captureHostTimeNs: index*900,
                                 frameIndex: index, readyPoint: point)
    }

    func poisonedField() async throws -> FlowEstimate {
        slot.begin()
        let out = try EstimateOutput(spec, slot: slot, table: 0)
        try slot.constant(SIMD2(UInt32(spec.shape.contentWidth), UInt32(spec.shape.contentHeight)), table: 0, index: 0)
        try slot.dispatch(poison, table: 0, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight)
        let (point, _) = try await slot.finish(waits: [])
        return try out.estimate(point)
    }

    func mismatches(_ frame: CapturedFrame, comparedTo reference: CapturedFrame? = nil) async throws -> UInt32 {
        var zero: UInt32 = 0
        let count = try #require(context.device.makeBuffer(bytes: &zero, length: 4, options: .storageModeShared))
        slot.begin()
        slot.bind(frame.textures[0], table: 0, index: 0)
        slot.bind(count, table: 0, index: 0)
        if let reference { slot.bind(reference.textures[0], table: 0, index: 1) }
        try slot.dispatch(reference == nil ? check : compare, table: 0, width: spec.width, height: spec.height)
        _ = try await slot.finish(waits: [frame.readyPoint, reference?.readyPoint])
        return count.contents().load(as: UInt32.self)
    }

    func pixel(_ t: any MTLTexture, x: UInt32, y: UInt32) async throws -> SIMD4<Float> {
        let value = try #require(context.device.makeBuffer(length: 16, options: .storageModeShared))
        slot.begin()
        slot.bind(t, table: 0, index: 0)
        slot.bind(value, table: 0, index: 0)
        try slot.constant(SIMD2(x,y), table: 0, index: 1)
        try slot.dispatch(probe, table: 0, width: 1, height: 1)
        _ = try await slot.finish(waits: [])
        return value.contents().load(as: SIMD4<Float>.self)
    }
}

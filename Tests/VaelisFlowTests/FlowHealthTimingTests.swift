import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    /// Same FP16 field, same boundary packing; only the reduction differs.
    @Test func boundaryHealthOverheadAt4K() async throws {
        let f = try FlowFixture()
        let a = try await f.frame(shift: .zero, index: 0, format: .rgba16Float)
        let spec = try FlowModelSpec(width: a.width, height: a.height, scale: .third)
        let estimator = try IdentityFlowEstimator(context: f.context, spec: spec, offsets: [24, 0, 24, 0])
        let field = try await estimator.estimate(previous: a, current: a)
        let baselineSource = """
        kernel void boundaryOnly(Image flow [[texture(4)]], Image mask [[texture(5)]],
                                 Output packed [[texture(7)]], constant Grid& g [[buffer(0)]],
                                 uint2 p [[thread_position_in_grid]]) { packBoundary(flow, mask, packed, g, p); }
        """
        let library = try f.context.makeLibrary(source: FlowShaders.source + baselineSource, name: "FlowHealthTiming")
        let function = MTL4LibraryFunctionDescriptor()
        function.library = library
        function.name = "boundaryOnly"
        let descriptor = MTL4ComputePipelineDescriptor()
        descriptor.computeFunctionDescriptor = function
        let baseline = try await f.context.compiler.makeComputePipelineState(descriptor: descriptor, compilerTaskOptions: nil)
        let measured = try Kernels(f.context).pipeline("prepareBoundaryMask")
        let slot = f.slot
        let packed = try slot.boundaryMask(width: spec.shape.contentWidth, height: spec.shape.contentHeight)
        var samples = [[Double](), [Double]()]
        for pair in 0..<72 {
            for phase in 0..<2 {
                let kind = (phase + pair) % 2
                slot.begin()
                try slot.constant(Grid(spec, a), table: 0, index: 0)
                slot.bind(field.flow, table: 0, index: 4)
                slot.bind(field.mask, table: 0, index: 5)
                slot.bind(packed, table: 0, index: 7)
                slot.beginFlowHealth(table: 0)
                try slot.dispatch(kind == 0 ? baseline : measured, table: 0, width: packed.width, height: packed.height)
                let (_, ms) = try await slot.finish(waits: [field.readyPoint])
                if pair >= 12 { samples[kind].append(ms) }
            }
        }
        let base = samples[0].sorted(), health = samples[1].sorted()
        print("boundary 4K/third FP16 GPU ms baseline p50/p95 \(base[29])/\(base[56]), health \(health[29])/\(health[56])")
        #expect(health[29] - base[29] < 0.05)
    }
}

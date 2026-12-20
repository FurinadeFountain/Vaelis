import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

@Suite(.serialized)
@MainActor
struct FlowTests {
    @Test(arguments: [MTLPixelFormat.bgra8Unorm, .rgba16Float])
    func exactMotionAt4KIncludingPaddedEdges(format: MTLPixelFormat) async throws {
        let f = try FlowFixture()
        let a = try await f.frame(shift: .zero, index: 1, format: format)
        let b = try await f.frame(shift: [16,8], index: 2, format: format)
        let identity = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [-2,-1,2,1])
        let w = try Metal4FrameWarper(context: f.context)
        let fields = [try await identity.estimate(previous: a, current: b), try await f.poisonedField()]
        for field in fields {
            let out = try await w.midpoint(previous: a, current: b, estimate: field)
            #expect(out.presentationTimeNs == 1500 && out.captureHostTimeNs == 1800 && out.frameIndex == 2)
            #expect(out.width == 3840 && out.height == 2160 && out.readyPoint != nil)
            let errors = try await f.mismatches(out)
            print("4K motion oracle: \(errors) differing / \(out.width*out.height) pixels")
            #expect(errors == 0)
        }
    }

    @Test func maskEndpointsAndOutputLease() async throws {
        let f = try FlowFixture(width: 256, height: 64)
        let a = try await f.frame(shift: .zero, index: 1)
        let b = try await f.frame(shift: [1,0], index: 2)
        let w = try Metal4FrameWarper(context: f.context, slotCount: 1)
        for weight: Float in [1,0,0.5] {
            let estimator = try IdentityFlowEstimator(context: f.context, spec: f.spec, mask: weight)
            let estimate = try await estimator.estimate(previous: a, current: b)
            let out = try await w.midpoint(previous: a, current: b, estimate: estimate)
            let p = try await f.pixel(a.textures[0], x: 17, y: 7)
            let q = try await f.pixel(b.textures[0], x: 17, y: 7)
            #expect(p != q)
            let value = try await f.pixel(out.textures[0], x: 17, y: 7)
            #expect(value == p*weight + q*(1-weight))
            await #expect(throws: FlowCapacityError.busy) {
                _ = try await w.midpoint(previous: a, current: b, estimate: estimate)
            }
            withExtendedLifetime(out) {}
        }
    }

    @Test func thirdScale4KStripesAndConstantTensor() async throws {
        let f = try FlowFixture()
        let spec = try FlowModelSpec(width: 3840, height: 2160, scale: .third)
        let shape = spec.shape, device = f.context.device
        #expect(shape.contentWidth == 1280 && shape.contentHeight == 720)
        let seed = try Kernels(f.context, source: """
        #include <metal_stdlib>
        using namespace metal;
        kernel void stripes(texture2d<half,access::write> dst [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
            dst.write(half4(half(p.x % 3 == 0), half(p.y % 3 == 0), 0.625h, 1), p);
        }
        """, name: "StripeFixture").pipeline("stripes")
        let image = try makeTexture(device, .rgba16Float, spec.width, spec.height)
        f.slot.begin()
        f.slot.bind(image, table: 0, index: 0)
        try f.slot.dispatch(seed, table: 0, width: spec.width, height: spec.height)
        let (point, _) = try await f.slot.finish(waits: [])
        let frame = try CapturedFrame(texture: image, presentationTimeNs: 1, captureHostTimeNs: 1,
                                      frameIndex: 1, readyPoint: point)
        let prep = try FlowPreprocessor(Kernels(f.context))
        let plane = try TensorPlane(device: device, shape: shape, channels: 3)
        f.slot.begin()
        try prep.encode(frame, spec: spec, into: .tensor(plane), slot: f.slot, table: 0)
        let (ready, _) = try await f.slot.finish(waits: [frame.readyPoint])

        // Read back only in this test. At 0.75 and 2.25 the outer texels each
        // contribute 0.75 / 2, versus zero for the old single center tap.
        let bytes = plane.buffer.length
        let copy = try #require(device.makeBuffer(length: bytes, options: .storageModeShared))
        f.slot.begin()
        f.slot.resources.addAllocation(plane.buffer)
        f.slot.resources.addAllocation(copy)
        let encoder = try #require(f.slot.commands.makeComputeCommandEncoder())
        encoder.copy(sourceBuffer: plane.buffer, sourceOffset: 0, destinationBuffer: copy, destinationOffset: 0, size: bytes)
        encoder.endEncoding()
        _ = try await f.slot.finish(waits: [ready])
        let values = copy.contents().bindMemory(to: Float16.self, capacity: bytes / 2)
        let stride = shape.paddedWidth * shape.paddedHeight
        for (channel, expected) in [Float16(0.375), 0.375, 0.625].enumerated() {
            let start = values + channel * stride
            let content = UnsafeBufferPointer(start: start, count: shape.contentWidth * shape.contentHeight)
            #expect(content.allSatisfy { $0.bitPattern == expected.bitPattern }, "channel \(channel), first \(start.pointee)")
        }
    }

    @Test(arguments: [PixelFormatKind.bgra8Unorm, .rgba16Float, .nv12VideoRange420v])
    func paddedPreprocessAnd4KWarpBenchmark(format: PixelFormatKind) async throws {
        let f = try FlowFixture()
        let a: CapturedFrame, b: CapturedFrame
        if format == .nv12VideoRange420v {
            a = try yuv(f, format: .r8Unorm, range: .videoRange)
            b = try yuv(f, format: .r8Unorm, range: .videoRange, index: 2)
        } else {
            let rgbFormat: MTLPixelFormat = format == .rgba16Float ? .rgba16Float : .bgra8Unorm
            a = try await f.frame(shift: .zero, index: 1, format: rgbFormat)
            b = try await f.frame(shift: [16,8], index: 2, format: rgbFormat)
        }
        let prep = try FlowPreprocessor(Kernels(f.context))
        let first = try SurfacePlane(device: f.context.device, shape: f.spec.shape, channels: 3)
        let second = try SurfacePlane(device: f.context.device, shape: f.spec.shape, channels: 3)
        let estimate = try await f.poisonedField()
        let w = try Metal4FrameWarper(context: f.context)
        let slot = try FlowSlot(f.context.device, tables: 2)
        var preprocess: [Double] = [], warp: [Double] = [], total: [Double] = []
        for i in 0..<36 {
            slot.begin()
            try prep.encode(a, spec: f.spec, into: .surface(first), slot: slot, table: 0)
            try prep.encode(b, spec: f.spec, into: .surface(second), slot: slot, table: 1)
            let (_, p) = try await slot.finish(waits: [a.readyPoint,b.readyPoint])
            let (_, m) = try await w.timedMidpoint(previous: a, current: b, estimate: estimate)
            if i >= 6 { preprocess.append(p); warp.append(m); total.append(p+m) }
        }
        let h = UInt32(f.spec.shape.paddedHeight)
        for c in 0..<3 {
            let padding = try await f.pixel(first.texture, x: 950, y: 540+UInt32(c)*h)
            #expect(padding.x == 0)
        }
        // Four bilinear taps tile the entire 4x4 cell, independent of padding.
        if format != .nv12VideoRange420v {
            var expected = SIMD4<Float>.zero
            for y: UInt32 in 0..<4 {
                for x: UInt32 in 0..<4 { expected += try await f.pixel(a.textures[0], x: x, y: y) / 16 }
            }
            for c in 0..<3 {
                let actual = try await f.pixel(first.texture, x: 0, y: UInt32(c)*h)
                #expect(actual.x == expected[c])
            }
        }
        print(String(format: "4K %@ GPU ms (30 warm samples): preprocess pair p50 %.3f, warp p50 %.3f, sum p50 %.3f p95 %.3f",
                     format.rawValue, preprocess.sorted()[15], warp.sorted()[15], total.sorted()[15], total.sorted()[28]))
        #expect(total.sorted()[15] > 0 && total.sorted()[15] < 10)
    }

    @Test(arguments: [FlowBackend.metal4ML, .coreMLANE(.cpuAndGPU)], [MTLPixelFormat.bgra8Unorm, .rgba16Float])
    func fusedMidpointMatchesSeparateSubmissions(backend: FlowBackend, format: MTLPixelFormat) async throws {
        let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let artifact = backend == .metal4ML ? "compact_packed.mtlpackage" : "compact_batch.mlpackage"
        let model = root.appending(path: "models/weights/rife_v426_scale025_" + artifact)
        guard FileManager.default.fileExists(atPath: model.path) else {
            print("Skipping installed-model parity: missing \(model.lastPathComponent)")
            return
        }
        let f = try FlowFixture()
        let a = try await f.frame(shift: .zero, index: 1, withHUD: format == .rgba16Float, format: format)
        let b = try await f.frame(shift: [16,8], index: 2, withHUD: format == .rgba16Float, format: format)
        let estimator: any FlowEstimator
        if backend == .metal4ML {
            estimator = try Metal4MLFlowEstimator(context: f.context, spec: f.spec, package: model, slotCount: 1)
        } else {
            estimator = try await CoreMLFlowEstimator(context: f.context, spec: f.spec, package: model, computeUnits: .cpuAndGPU, slotCount: 1)
        }
        let warper = try Metal4FrameWarper(context: f.context)
        let field = try await estimator.estimate(previous: a, current: b)
        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: warper)
        let disabled = try await pipeline.midpoint(previous: a, current: b)
        // Exercise scratch reuse with a different pair while the standalone field is leased.
        let c = try await f.frame(shift: [-4,2], index: 3, withHUD: format == .rgba16Float, format: format)
        do {
            let adjacent = try await pipeline.midpoint(previous: b, current: c)
            // The second call is not adjacent. A wrong recycled input plane
            // (or reversed feature order) changes the bitwise prediction.
            let cold = try await pipeline.midpoint(previous: b, current: c)
            #expect(try await f.mismatches(adjacent.frame, comparedTo: cold.frame) == 0)
        }
        for config in [HUDProtectionConfig.disabled, .defaultGameplay] {
            let supported = await pipeline.setHUDProtection(config)
            #expect(supported)
            let separate = try await warper.midpoint(previous: a, current: b, estimate: field)
            let fused = config.isEnabled ? try await pipeline.midpoint(previous: a, current: b) : disabled
            let errors = try await f.mismatches(fused.frame, comparedTo: separate)
            print("4K \(artifact) \(a.pixelFormat.rawValue) HUD \(config.isEnabled) fused vs unfused: \(errors) differing / \(f.spec.width * f.spec.height) pixels")
            #expect(errors == 0)
            if config.isEnabled {
                let changed = try await f.mismatches(fused.frame, comparedTo: disabled.frame)
                #expect(changed > 0)
            }
        }
    }

    @Test func missingArtifactsThrowLoaderErrors() async throws {
        let ctx = try Metal4Context()
        let spec = try FlowModelSpec(width: 3840, height: 2160, scale: .quarter)
        let base = URL.temporaryDirectory.appending(path: UUID().uuidString)
        do {
            _ = try Metal4MLFlowEstimator(context: ctx, spec: spec, package: base.appendingPathExtension("mtlpackage"))
            Issue.record("Missing Metal package succeeded")
        } catch VaelisError.modelLoadFailed(let url, _) { #expect(url.pathExtension == "mtlpackage") }
        do {
            _ = try await CoreMLFlowEstimator(context: ctx, spec: spec, package: base.appendingPathExtension("mlpackage"),
                                              computeUnits: .cpuAndNeuralEngine)
            Issue.record("Missing Core ML package succeeded")
        } catch VaelisError.modelLoadFailed(let url, _) { #expect(url.pathExtension == "mlpackage") }
    }

    @Test(arguments: [FlowBackend.metal4ML, .coreMLANE(.cpuAndNeuralEngine), .coreMLANE(.cpuAndGPU), .coreMLANE(.all)])
    func installedQuarterScalePackages(backend: FlowBackend) async throws {
        let ext = backend == .metal4ML ? "mtlpackage" : "mlpackage"
        let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let package = root.appending(path: "models/weights/rife_v426_scale025.\(ext)")
        guard FileManager.default.fileExists(atPath: package.path) else {
            print("Skipping optional installed-model smoke: \(package.lastPathComponent) absent")
            return
        }
        let f = try FlowFixture()
        let estimator: any FlowEstimator
        switch backend {
        case .metal4ML:
            estimator = try Metal4MLFlowEstimator(context: f.context, spec: f.spec, package: package)
        case .coreMLANE(let units):
            estimator = try await CoreMLFlowEstimator(context: f.context, spec: f.spec, package: package, computeUnits: units)
        case .identitySynthetic, .passthrough, .aneHybrid:
            Issue.record("Real-model smoke requires an ML backend")
            return
        }
        let a = try await f.frame(shift: .zero, index: 1)
        let b = try await f.frame(shift: [16,8], index: 2)
        let w = try Metal4FrameWarper(context: f.context)
        let estimate = try await estimator.estimate(previous: a, current: b)
        let offsets = try await f.pixel(estimate.flow, x: 19, y: 29)
        let weight = try await f.pixel(estimate.mask, x: 19, y: 29)
        #expect((0..<4).allSatisfy { offsets[$0].isFinite })
        #expect((0...1).contains(weight.x))
        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: w)
        var measured: [FrameTimings] = []
        for i in 0..<12 {
            let (frame, times) = try await pipeline.midpoint(previous: a, current: b)
            if i == 0 {
                let pixel = try await f.pixel(frame.textures[0], x: 76, y: 116)
                #expect(abs(pixel.x + pixel.y - 1) < 0.002 && pixel.w == 1)
            }
            if i >= 2 { measured.append(times) }
        }
        func median(_ key: KeyPath<FrameTimings,Double>) -> Double {
            let sorted = measured.map { $0[keyPath: key] }.sorted()
            return (sorted[4] + sorted[5]) / 2
        }
        #expect(measured.allSatisfy { $0.flowMs > 0 && $0.warpMs > 0 && $0.totalMs > 0 })
        print(String(format: "%@ quarter 4K RIFE (10 warm samples, median ms): flow %.3f, warp %.3f, wall %.3f, sample mask %.3f",
                     String(describing: backend), median(\.flowMs), median(\.warpMs), median(\.totalMs), weight.x))
    }
}

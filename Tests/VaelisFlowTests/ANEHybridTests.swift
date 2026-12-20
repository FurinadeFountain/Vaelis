import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    private var weights: URL {
        URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appending(path: "models/weights")
    }

    // Test-only readback, after estimate completion. Check every channel of
    // every texel, including the padded border the learned model operated on.
    private func samples(_ texture: any MTLTexture, channels: Int) throws -> [Float16] {
        let row = texture.width * channels * 2
        let bytes = row * texture.height
        let buffer = try #require(texture.device.makeBuffer(length: bytes, options: .storageModeShared))
        let command = try #require(texture.device.makeCommandQueue()?.makeCommandBuffer())
        let encoder = try #require(command.makeBlitCommandEncoder())
        encoder.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
                     sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                     to: buffer, destinationOffset: 0, destinationBytesPerRow: row, destinationBytesPerImage: bytes)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float16.self), count: bytes/2))
    }

    @Test func hybridRejectsMismatchedManifest() async throws {
        let spec = try FlowModelSpec(width: 3840, height: 2160, scale: .threeEighths)
        let bundle = weights.appending(path: "rife_v426_scale033_ane_split")
        do {
            _ = try await ANEHybridFlowEstimator(context: Metal4Context(), spec: spec, package: bundle)
            Issue.record("Mismatched hybrid manifest was accepted")
        } catch VaelisError.modelLoadFailed(let url, let reason) {
            #expect(url.lastPathComponent == "manifest.json")
            if FileManager.default.fileExists(atPath: url.path) { #expect(reason.contains("0.375")) }
        }
    }

    private static let scene = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void scene(texture2d<float,access::write> dst [[texture(0)]], constant uint& time [[buffer(0)]],
                      uint2 p [[thread_position_in_grid]]) {
        float2 q = float2(p) - float2(32,16)*time;
        float3 rgb = 0.5f + float3(0.35f*sin(q.x/78+q.y/234), 0.32f*cos(q.y/46+q.x*q.x/2.8e6f),
                                   0.26f*sin((q.x+q.y)/14));
        if (q.x>960 && q.x<1920 && q.y>720) rgb = ((int(q.x)/6+int(q.y)/6)%2) ? 0.16f : 0.84f;
        if (p.x+32*time>1612 && p.x+32*time<2150 && p.y>972 && p.y<1576) rgb=float3(.84,.12,.27);
        int2 d=abs(int2(p)-int2(1920,1080));
        if ((d.x<=2 && d.y<50) || (d.y<=2 && d.x<50)) rgb=1;
        dst.write(float4(rgb,1),p);
    }
    """

    private func sceneGenerator(_ f: FlowFixture, spec: FlowModelSpec) throws -> @MainActor (UInt64) async throws -> CapturedFrame {
        let seed = try Kernels(f.context, source: Self.scene, name: "HybridParity").pipeline("scene")
        func frame(_ i: UInt64) async throws -> CapturedFrame {
            let texture = try makeTexture(f.context.device, .bgra8Unorm, spec.width, spec.height)
            f.slot.begin()
            f.slot.bind(texture, table: 0, index: 0)
            try f.slot.constant(UInt32(i-1), table: 0, index: 0)
            try f.slot.dispatch(seed, table: 0, width: spec.width, height: spec.height)
            let point = try await f.slot.finish(waits: []).0
            return try CapturedFrame(texture: texture, presentationTimeNs: i*1000, captureHostTimeNs: i*900,
                                     frameIndex: i, readyPoint: point)
        }
        return frame
    }

    @Test(arguments: [FlowScale.third, .threeEighths, .half])
    func hybridFusedBatchMatchesStandalone(scale: FlowScale) async throws {
        let tag = scale == .third ? "033" : scale == .threeEighths ? "0375" : "05"
        let bundle = weights.appending(path: "rife_v426_scale" + tag + "_ane_split")
        guard FileManager.default.fileExists(atPath: bundle.path) else {
            print("Skipping installed-model parity: missing " + bundle.lastPathComponent)
            return
        }
        let f = try FlowFixture()
        let spec = try FlowModelSpec(width: 3840, height: 2160, scale: scale)
        let frame = try sceneGenerator(f, spec: spec)
        let a = try await frame(1), b = try await frame(2)
        // Pin the only public output slot. Neither a second estimate nor an
        // unfused pipeline could run until this lease is released.
        let estimator = try await ANEHybridFlowEstimator(context: f.context, spec: spec, package: bundle, slotCount: 1)
        let warper = try Metal4FrameWarper(context: f.context)
        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: warper)
        let field = try await estimator.estimate(previous: a, current: b)
        for multiplier in InterpolationMultiplier.allCases {
            let fused = try await pipeline.frames(previous: a, current: b, multiplier: multiplier)
            #expect(fused.timings.warpMs > 0 && fused.timings.flowMs > 0)
            #expect(fused.timings.totalMs >= fused.timings.flowMs + fused.timings.warpMs)
            let reference = try await warper.measuredFrames(previous: a, current: b, estimate: field, timesteps: multiplier.timesteps)
            try #require(fused.frames.count == multiplier.generatedFramesPerInterval)
            #expect(fused.timings.flowHealth == reference.health)
            let point = try #require(fused.frames[0].readyPoint)
            var differences: UInt32 = 0
            for (out, expected) in zip(fused.frames, reference.frames) {
                #expect(out.readyPoint?.event === point.event)
                #expect(out.readyPoint?.value == point.value)
                #expect(out.presentationTimeNs == expected.presentationTimeNs)
                differences += try await f.mismatches(out, comparedTo: expected)
            }
            print("Hybrid \(scale.label) x\(multiplier.rawValue) fused RGBA: \(differences) differing pixels")
            #expect(differences == 0)
        }
    }

    @Test func hybridBlock4MatchesSeparateFP16Intermediate() async throws {
        let context = try Metal4Context(), device = context.device
        let kernels = try Kernels(context, source: ANEHybridShaders.source, name: "Block4Parity")
        let update = try kernels.pipeline("accumulateFlow", constant: 2)
        let prepare = try kernels.pipeline("prepareBlock", constant: 1)
        let fused = try kernels.pipeline("prepareBlock4")
        let width = 64, height = 64, pitch = 128
        let bytes = 28 * pitch * height * 2
        // Non-integral signed motion, distinct features and logits, including
        // edge-clamped taps. Compare all 28 input planes and nextFlow bits.
        func input(_ seed: Int, raw: Bool = false) throws -> any MTLTexture {
            let w = raw ? width/2 : width, h = raw ? 13*height/2 : height
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: raw ? .r16Float : .rgba16Float,
                                                                width: w, height: h, mipmapped: false)
            desc.storageMode = .shared
            let texture = try #require(device.makeTexture(descriptor: desc))
            let row = w * (raw ? 1 : 4)
            let values = (0..<(row*h)).map { Float16(sin(Double($0 * seed) / 17.0) * 2.3) }
            values.withUnsafeBytes {
                texture.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: row*2)
            }
            return texture
        }
        let inputs = try (1...4).map { try input($0) }
        let previous = try input(5), raw = try input(6, raw: true)
        let flows = try (0..<2).map { _ in try makeTexture(device, .rgba16Float, width, height) }
        let outputs = try (0..<2).map { _ in try #require(device.makeBuffer(length: bytes, options: .storageModeShared)) }
        let slot = try FlowSlot(device, tables: 3)
        let next = slot.nextPoint
        slot.begin()
        slot.bind(raw, table: 0, index: 0)
        slot.bind(previous, table: 0, index: 1)
        slot.bind(flows[0], table: 0, index: 2)
        try slot.dispatch(update, table: 0, width: width, height: height)
        for i in 0...1 {
            let table = i + 1
            for (j, texture) in inputs.enumerated() { slot.bind(texture, table: table, index: j) }
            slot.bind(i == 0 ? flows[0] : previous, table: table, index: 4)
            slot.bind(raw, table: table, index: 5)
            if i == 1 { slot.bind(flows[1], table: table, index: 6) }
            slot.bind(outputs[i], table: table, index: 0)
            try slot.constant(UInt32(pitch), table: table, index: 1)
            try slot.dispatch(i == 0 ? prepare : fused, table: table, width: width, height: height, after: .dispatch)
        }
        let (point, _) = try await slot.finish(waits: [], publishReadyPoint: false)
        #expect(point == nil)
        #expect(slot.nextPoint.value == next.value)
        let reference = try samples(flows[0], channels: 4).map(\.bitPattern)
        let actual = try samples(flows[1], channels: 4).map(\.bitPattern)
        #expect(reference == actual)
        #expect(memcmp(outputs[0].contents(), outputs[1].contents(), bytes) == 0)
    }

    @Test func hybridConcurrentPairsShareEncoding() async throws {
        let bundle = weights.appending(path: "rife_v426_scale0375_ane_split")
        guard FileManager.default.fileExists(atPath: bundle.path) else {
            print("Skipping concurrent hybrid test: missing " + bundle.lastPathComponent)
            return
        }
        let f = try FlowFixture()
        let spec = try FlowModelSpec(width: 3840, height: 2160, scale: .threeEighths)
        let frame = try sceneGenerator(f, spec: spec)
        let a = try await frame(1), b = try await frame(2), c = try await frame(3)
        let estimator = try await ANEHybridFlowEstimator(context: f.context, spec: spec, package: bundle)
        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: Metal4FrameWarper(context: f.context))
        async let ab = pipeline.midpoint(previous: a, current: b)
        async let bc = pipeline.midpoint(previous: b, current: c)
        let (first, second) = try await (ab, bc)
        #expect(await estimator.encodedFrameCount == 3)
        let refAB = try await pipeline.midpoint(previous: a, current: b)
        let refBC = try await pipeline.midpoint(previous: b, current: c)
        #expect(try await f.mismatches(first.frame, comparedTo: refAB.frame) == 0)
        #expect(try await f.mismatches(second.frame, comparedTo: refBC.frame) == 0)
        #expect(await estimator.encodedFrameCount == 3)
    }

    @Test(arguments: [FlowScale.third, .threeEighths])
    func hybridPredictionAndWarp(scale: FlowScale) async throws {
        let tag = scale == .third ? "033" : "0375"
        let bundle = weights.appending(path: "rife_v426_scale" + tag + "_ane_split")
        guard FileManager.default.fileExists(atPath: bundle.path) else {
            print("Skipping installed-model execution: missing " + bundle.lastPathComponent)
            return
        }
        let f = try FlowFixture()
        let spec = try FlowModelSpec(width: 3840, height: 2160, scale: scale)
        let estimator = try await ANEHybridFlowEstimator(context: f.context, spec: spec, package: bundle)
        // Translation, texture at several frequencies, a counter-moving
        // occluder and a fixed crosshair (the export parity fixture's scene).
        let frame = try sceneGenerator(f, spec: spec)
        let a = try await frame(1), b = try await frame(2), c = try await frame(3)
        let (field, ms) = try await estimator.timedEstimate(previous: a, current: b)
        #expect(ms > 0 && ms.isFinite)
        let flow = try samples(field.flow, channels: 4)
        let mask = try samples(field.mask, channels: 1)
        #expect(flow.allSatisfy { $0.isFinite })
        #expect(mask.allSatisfy { (0...1).contains($0) })
        #expect(await estimator.encodedFrameCount == 2)

        let control = weights.appending(path: "rife_v426_scale" + tag + "_compact_batch.mlpackage")
        // The distributed monolithic control exists only at 1/3. An optional
        // same-geometry 3/8 control can be supplied for a second parity run.
        let extra = ProcessInfo.processInfo.environment["VAELIS_0375_CONTROL"].map { URL(filePath: $0) }
        if let reference = scale == .third ? control : extra {
            let baseline = try await CoreMLFlowEstimator(context: f.context, spec: spec, package: reference, computeUnits: .cpuAndGPU)
            let expected = try await baseline.estimate(previous: a, current: b)
            func mae(_ a: [Float16], _ b: [Float16]) -> Double {
                zip(a, b).reduce(0) { $0 + abs(Double($1.0) - Double($1.1)) } / Double(a.count)
            }
            let flowMAE = try mae(flow, samples(expected.flow, channels: 4))
            let maskMAE = try mae(mask, samples(expected.mask, channels: 1))
            print("Hybrid \(scale.label) flow MAE \(flowMAE) grid px; mask MAE \(maskMAE)")
            #expect(flowMAE < 0.05)
            #expect(maskMAE < 0.02)
        }

        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: Metal4FrameWarper(context: f.context))
        let (double, _) = try await pipeline.frames(previous: b, current: c, multiplier: .x2)
        #expect(double.map(\.presentationTimeNs) == [2500])
        #expect(await estimator.encodedFrameCount == 3)
        // Same texture, timestamps and index; distinct capture lease must miss.
        let reused = try CapturedFrame(texture: c.textures[0], presentationTimeNs: c.presentationTimeNs,
                                       captureHostTimeNs: c.captureHostTimeNs, frameIndex: c.frameIndex)
        let d = try await frame(4)
        let (quad, _) = try await pipeline.frames(previous: reused, current: d, multiplier: .x4)
        #expect(quad.map(\.presentationTimeNs) == [3250, 3500, 3750])
        #expect(await estimator.encodedFrameCount == 5)
        let secondLease = try await estimator.estimate(previous: c, current: d)
        await #expect(throws: FlowCapacityError.self) {
            _ = try await estimator.estimate(previous: a, current: b)
        }
        withExtendedLifetime(secondLease) {}
        #expect(try samples(field.flow, channels: 4) == flow)
        #expect(try samples(field.mask, channels: 1) == mask)
    }
}

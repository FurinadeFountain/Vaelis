import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    @Test func compactBatchLiveFormatAt4K() async throws {
        let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let model = root.appending(path: "models/weights/rife_v426_scale025_compact_batch.mlpackage")
        guard FileManager.default.fileExists(atPath: model.path) else {
            print("Skipping optional compact-batch benchmark: model is not installed")
            return
        }
        let fixture = try FlowFixture()
        let previous = try await fixture.frame(shift: .zero, index: 1, format: .rgba16Float)
        let current = try await fixture.frame(shift: [16,8], index: 2, format: .rgba16Float)
        let estimator = try await CoreMLFlowEstimator(context: fixture.context, spec: fixture.spec,
                                                       package: model, computeUnits: .cpuAndGPU)
        let warper = try Metal4FrameWarper(context: fixture.context)
        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: warper)
        // Adjacent pairs share a capture lease, not a mutable GPU output.
        // Fresh wrappers mirror real admissions; two immutable textures keep the
        // fixture bounded while alternating motion direction and frame identity.
        let inputs = try (0...40).map { index in
            let source = index.isMultiple(of: 2) ? previous : current
            return try CapturedFrame(texture: source.textures[0], presentationTimeNs: UInt64(index) * 16_666_667,
                                     captureHostTimeNs: UInt64(index) * 16_666_667, frameIndex: UInt64(index),
                                     readyPoint: source.readyPoint)
        }
        var samples: [FrameTimings] = []
        for i in 0..<40 {
            let (_, timing) = try await pipeline.midpoint(previous: inputs[i], current: inputs[i+1])
            if i >= 10 { samples.append(timing) }
        }
        report(samples, mode: "serial")

        // Launch two adjacent pairs together, with the same frame participating
        // as an input to both. Distinct scratch objects must not alias their
        // mutable IOSurfaces; compare both directions against standalone results.
        let reference = try Metal4FrameWarper(context: fixture.context)
        var expected: [CapturedFrame] = []
        for i in 0..<2 {
            let field = try await estimator.estimate(previous: inputs[i], current: inputs[i+1])
            expected.append(try await reference.midpoint(previous: inputs[i], current: inputs[i+1], estimate: field))
        }
        samples.removeAll(keepingCapacity: true)
        for i in stride(from: 0, to: 40, by: 2) {
            async let first = pipeline.midpoint(previous: inputs[i], current: inputs[i+1])
            async let second = pipeline.midpoint(previous: inputs[i+1], current: inputs[i+2])
            let (a, b) = try await (first, second)
            if i == 0 {
                #expect(try await fixture.mismatches(a.frame, comparedTo: expected[0]) == 0)
                #expect(try await fixture.mismatches(b.frame, comparedTo: expected[1]) == 0)
            }
            if i >= 10 { samples.append(contentsOf: [a.timings, b.timings]) }
        }
        report(samples, mode: "two in flight")
    }

    private func report(_ samples: [FrameTimings], mode: String) {
        for (label, key) in [("flow", \FrameTimings.flowMs), ("warp", \.warpMs), ("wall", \.totalMs)] {
            let sorted = samples.map { $0[keyPath: key] }.sorted()
            #expect(sorted.first! > 0)
            print(String(format: "compact-batch FP16 4K %@ %@ 30 warm p50 %.4f p95 %.4f max %.4f ms",
                         mode, label, (sorted[14]+sorted[15])/2, sorted[28], sorted[29]))
        }
    }
}

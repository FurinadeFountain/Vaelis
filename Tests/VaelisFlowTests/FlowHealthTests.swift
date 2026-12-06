import Foundation
import Metal
import Testing
import VaelisCapture
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    @Test func syntheticFlowHealth() async throws {
        let f = try FlowFixture(width: 320, height: 180)
        let first = try await f.frame(shift: .zero, index: 0)
        let second = try await f.frame(shift: [2, 1], index: 1)
        let warper = try Metal4FrameWarper(context: f.context)
        let cases: [(SIMD4<Float>, Float, Float)] = [
            ([-1, 0, 1, 0], 0, 0), ([-16, 0, 16, 0], 1, 0), ([5, 0, 5, 0], 0, 1)
        ]
        for (offsets, extreme, collapse) in cases {
            let estimator = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: offsets)
            let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: warper)
            for multiplier in [InterpolationMultiplier.x2, .x3] {
                let result = try await pipeline.frames(previous: first, current: second, multiplier: multiplier)
                let health = try #require(result.timings.flowHealth)
                #expect(health == FlowHealthMetrics(extremeMotionFraction: extreme, collapseFraction: collapse))
                var controller = FastMotionFallbackController()
                #expect(controller.shouldFallback(metrics: health) == (extreme + collapse > 0))
            }
        }
    }

    @Test func fallbackHysteresis() {
        var c = FastMotionFallbackController()
        func decision(_ extreme: Float, _ collapse: Float) -> Bool {
            c.shouldFallback(metrics: FlowHealthMetrics(extremeMotionFraction: extreme, collapseFraction: collapse))
        }
        #expect(!decision(0.25, 0.10))
        #expect(decision(0.35, 0))
        #expect(decision(0, 0))
        #expect(decision(0, 0.10))
        #expect(decision(0.24, 0))
        #expect(!decision(0.22, 0.08))
        #expect(decision(0, 0.15))
        c.reset()
        #expect(!decision(0, 0))
    }

    /// Opt-in replay: inspect every consecutive decoded pair (including duplicates and cuts).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VAELIS_FLOW_HEALTH_CLIP"] != nil))
    func replayFlowHealth() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["VAELIS_FLOW_HEALTH_CLIP"])
        let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let context = try Metal4Context()
        let source = try RawClipFrameSource(context: context, url: URL(filePath: path), restoration: .auto, realtimePacing: false)
        let spec = try FlowModelSpec(width: source.header.width, height: source.header.height, scale: .third)
        let estimator = try await CoreMLFlowEstimator(context: context, spec: spec,
            package: root.appending(path: "models/weights/rife_v426_scale033_compact_batch.mlpackage"), computeUnits: .cpuAndGPU)
        let pipeline = try AsyncFlowPipeline(estimator: estimator, warper: Metal4FrameWarper(context: context))
        var controller = FastMotionFallbackController()
        var previous: CapturedFrame?
        try await source.start()
        var pairs = 0
        var panSeed: CapturedFrame?
        while let current = try await source.nextFrame() {
            if panSeed == nil { panSeed = current }
            if let previous {
                let result = try await pipeline.midpoint(previous: previous, current: current)
                let h = try #require(result.timings.flowHealth)
                print("healthPair,\(pairs),\(h.extremeMotionFraction),\(h.collapseFraction),\(controller.shouldFallback(metrics: h)),\(result.timings.warpMs)")
                pairs += 1
            }
            previous = current
        }
        await source.stop()
        #expect(pairs > 0)

        // End-to-end positive control: pan a decoded scene by known native-pixel
        // displacements. These intervals do not enter the normal clip distribution.
        let seed = try #require(panSeed)
        let queue = try #require(context.device.makeCommandQueue())
        var last = seed
        var shift = 0
        controller.reset()
        for (index, step) in [128, 160, 192, 0, 0].enumerated() {
            shift += step
            let dst = try makeTexture(context.device, .rgba16Float, spec.width, spec.height)
            let cmd = try #require(queue.makeCommandBuffer())
            let blit = try #require(cmd.makeBlitCommandEncoder())
            for (sourceX, destX, width) in [(0, shift, spec.width - shift), (spec.width - shift, 0, shift)] {
                blit.copy(from: seed.textures[0], sourceSlice: 0, sourceLevel: 0,
                          sourceOrigin: .init(x: sourceX, y: 0, z: 0),
                          sourceSize: .init(width: width, height: spec.height, depth: 1),
                          to: dst, destinationSlice: 0, destinationLevel: 0, destinationOrigin: .init(x: destX, y: 0, z: 0))
            }
            blit.endEncoding()
            await withCheckedContinuation { done in
                cmd.addCompletedHandler { _ in done.resume() }
                cmd.commit()
            }
            if let error = cmd.error { throw error }
            let next = try CapturedFrame(texture: dst, presentationTimeNs: last.presentationTimeNs + 16_666_667,
                                         captureHostTimeNs: last.captureHostTimeNs + 16_666_667,
                                         frameIndex: last.frameIndex + 1)
            let timing = try await pipeline.midpoint(previous: last, current: next).timings
            let health = try #require(timing.flowHealth)
            let fallback = controller.shouldFallback(metrics: health)
            print("inducedPan,\(index),\(step),\(health.extremeMotionFraction),\(health.collapseFraction),\(fallback)")
            #expect(fallback == (index < 4))
            last = next
        }
    }
}

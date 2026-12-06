import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

private actor CountingEstimator: FlowEstimator {
    let spec: FlowModelSpec
    let backend: FlowBackend = .identitySynthetic
    let estimator: IdentityFlowEstimator
    private(set) var calls = 0

    init(context: Metal4Context, spec: FlowModelSpec, offsets: SIMD4<Float>) throws {
        estimator = try IdentityFlowEstimator(context: context, spec: spec, offsets: offsets)
        self.spec = spec
    }

    func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        calls += 1
        return try await estimator.estimate(previous: previous, current: current)
    }
}

private extension FlowFixture {
    func edgeFrame(edge: UInt32, pts: UInt64) async throws -> CapturedFrame {
        let texture = try makeTexture(context.device, .rgba16Float, spec.width, spec.height)
        slot.begin()
        slot.bind(texture, table: 0, index: 0)
        try slot.constant(edge, table: 0, index: 0)
        try slot.dispatch(seedEdge, table: 0, width: spec.width, height: spec.height)
        let (point, _) = try await slot.finish(waits: [])
        return try CapturedFrame(texture: texture, presentationTimeNs: pts, captureHostTimeNs: pts,
                                 frameIndex: pts, readyPoint: point)
    }
}

extension FlowTests {
    @Test func multiTimestep4KWarpProducesOrderedPhasesAndPTS() async throws {
        let f = try FlowFixture()
        let a = try await f.edgeFrame(edge: 1000, pts: 1000)
        let b = try await f.edgeFrame(edge: 1016, pts: 2001)
        let flow = try CountingEstimator(context: f.context, spec: f.spec, offsets: [-2,0,2,0])
        let pipeline = try AsyncFlowPipeline(estimator: flow, warper: Metal4FrameWarper(context: f.context))
        let low = Float(Float16(0.1)), high = Float(Float16(0.9))
        let cases: [(InterpolationMultiplier, [UInt64], [Float])] = [
            (.x4, [1250, 1501, 1751], [1004, 1008, 1012]),
            (.x3, [1334, 1667], [1005 + 1/3, 1010 + 2/3])
        ]
        for (multiplier, pts, edges) in cases {
            let before = await flow.calls
            let (frames, timings) = try await pipeline.frames(previous: a, current: b, multiplier: multiplier)
            #expect(await flow.calls == before + 1)
            #expect(frames.map(\.presentationTimeNs) == pts)
            #expect(timings.warpMs > 0)
            for (frame, edge) in zip(frames, edges) {
                #expect(frame.width == 3840 && frame.height == 2160)
                // With sampled texel centers the first partly bright pixel is
                // floor(edge); its bright fraction is 1 - fract(edge).
                let x = UInt32(edge)
                let left = try await f.pixel(frame.textures[0], x: x-1, y: 1080).x
                let center = try await f.pixel(frame.textures[0], x: x, y: 1080).x
                let right = try await f.pixel(frame.textures[0], x: x+1, y: 1080).x
                #expect(left == low && right == high)
                #expect(abs(center - (high - (high-low) * (edge - Float(x)))) < 0.004)
            }
            var warpMs: [Double] = []
            for i in 0..<36 {
                let (_, times) = try await pipeline.frames(previous: a, current: b, multiplier: multiplier)
                if i >= 6 { warpMs.append(times.warpMs) }
            }
            warpMs.sort()
            print(String(format: "4K x%d GPU warp sum (%d phases, 30 warm): p50 %.4f p95 %.4f ms",
                         multiplier.rawValue, edges.count, (warpMs[14]+warpMs[15])/2, warpMs[28]))
        }
    }

    @Test func multiPhaseValidationAndOutputLeases() async throws {
        let f = try FlowFixture(width: 128, height: 64)
        let a = try await f.edgeFrame(edge: 32, pts: 100)
        let b = try await f.edgeFrame(edge: 48, pts: 200)
        let c = try await f.edgeFrame(edge: 64, pts: 300)
        let flow = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [-2,0,2,0])
        let estimate = try await flow.estimate(previous: a, current: b)
        let w = try Metal4FrameWarper(context: f.context)
        for steps: [Float] in [[0], [1], [.nan], [0.5, 0.5], [0.75, 0.25]] {
            await #expect(throws: VaelisError.self) {
                _ = try await w.timedFrames(previous: a, current: b, estimate: estimate, timesteps: steps)
            }
        }
        let pipeline = try AsyncFlowPipeline(estimator: flow, warper: w)
        async let first = pipeline.frames(previous: a, current: b, multiplier: .x4)
        async let second = pipeline.frames(previous: b, current: c, multiplier: .x4)
        let (one, two) = try await (first, second)
        let outputs = one.frames + two.frames
        #expect(outputs.map(\.presentationTimeNs) == [125,150,175,225,250,275])
        #expect(Set(outputs.map { ObjectIdentifier($0.textures[0]) }).count == 6)
        await #expect(throws: FlowCapacityError.busy) {
            _ = try await w.midpoint(previous: a, current: b, estimate: estimate)
        }
        withExtendedLifetime(outputs) {}
    }

    @Test func disocclusionGuardSuppressesAmbiguousGhostingWithoutTouchingRigidMotion() async throws {
        let f = try FlowFixture(width: 128, height: 64)
        let a = try await f.edgeFrame(edge: 0, pts: 100)
        let b = try await f.edgeFrame(edge: 128, pts: 200)
        let warper = try Metal4FrameWarper(context: f.context)
        let older = Float(Float16(0.9)), newer = Float(Float16(0.1))
        func sample(_ offsets: SIMD4<Float>, mask: Float = 0.5, t: Float = 0.5) async throws -> Float {
            let id = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: offsets, mask: mask)
            let field = try await id.estimate(previous: a, current: b)
            let (out, _) = try await warper.timedFrame(previous: a, current: b, estimate: field, timestep: t)
            return try await f.pixel(out.textures[0], x: 64, y: 32).x
        }
        // Model-grid units are 1/4 of native. Rigid ±4: exact unguarded FP16 result.
        let rigid = try await sample([-1,0,1,0])
        #expect(rigid.bitPattern == Float(Float16((newer + older)/2)).bitPattern)
        let tie = try await sample([3,0,3,0])
        let shorterOld = try await sample([1,0,3,0])
        let shorterNew = try await sample([3,0,1,0])
        #expect(tie >= newer && tie < 0.3)
        #expect(shorterOld == older && shorterNew == newer)
        for t: Float in [0.25, 0.75] {
            #expect(try await sample([3,0,3,0], mask: 1, t: t) == older)
            #expect(try await sample([3,0,3,0], mask: 0, t: t) == newer)
            let value = try await sample([-1,0,1,0], mask: 0.25, t: t)
            let w = 0.25*(1-t) / (0.25*(1-t) + 0.75*t)
            #expect(value == Float(Float16(newer + (older-newer)*w)))
        }
    }
}

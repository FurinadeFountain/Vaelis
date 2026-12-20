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

    func motionScene(_ source: String) async throws -> (CapturedFrame, CapturedFrame, FlowEstimate) {
        let seed = try Kernels(context, source: """
        #include <metal_stdlib>
        using namespace metal;
        using Out = texture2d<half,access::write>;
        \(source)
        """, name: "MotionFixture").pipeline("scene")
        let width = spec.width, height = spec.height
        let older = try makeTexture(context.device, .rgba16Float, width, height)
        let newer = try makeTexture(context.device, .rgba16Float, width, height)
        slot.begin()
        let output = try EstimateOutput(spec, slot: slot, table: 0)
        slot.bind(older, table: 0, index: 2)
        slot.bind(newer, table: 0, index: 3)
        try slot.dispatch(seed, table: 0, width: width, height: height)
        let (point, _) = try await slot.finish(waits: [])
        let a = try CapturedFrame(texture: older, presentationTimeNs: 100, captureHostTimeNs: 100, frameIndex: 1, readyPoint: point)
        let b = try CapturedFrame(texture: newer, presentationTimeNs: 200, captureHostTimeNs: 200, frameIndex: 2, readyPoint: point)
        return try (a, b, output.estimate(point))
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

    @Test func affineTransportConvergesAndRejectsWorseCorrespondence() async throws {
        let f = try FlowFixture(width: 160, height: 64)
        // v(m) = m - 48. The upper ramps invert x0 = m - v/2 and
        // x1 = m + v/2, so both transported samples encode m / 128.
        let (a, b, field) = try await f.motionScene("""
        kernel void scene(Out flow [[texture(0)]], Out mask [[texture(1)]], Out a [[texture(2)]],
                          Out b [[texture(3)]], uint2 p [[thread_position_in_grid]]) {
            float x = float(p.x) + 0.5f;
            float old = p.y < 32 ? 2*x - 48 : x + 4.125f;
            float cur = p.y < 32 ? (2*x + 48)/3 : x - 12.375f;
            a.write(half4(half(old/128)),p);
            b.write(half4(half(cur/128)),p);
            if (p.x >= flow.get_width() || p.y >= flow.get_height()) return;
            half d = half((4.0f*p.x + 2 - 48)/8);
            flow.write(half4(-d,0,d,0),p);
            mask.write(half4(0.5h),p);
        }
        """)
        let warper = try Metal4FrameWarper(context: f.context)
        for t: Float in [0.25, 0.75] {
            let (frame, _) = try await warper.timedFrame(previous: a, current: b, estimate: field, timestep: t)
            let m = try await f.pixel(frame.textures[0], x: 64, y: 16).x * 128
            let exact = 48 + 16.5 / (0.5 + t)
            // Two iterations contract the initial error by 1/16 (at most
            // 0.344 px here); allow another 0.06 px for FP16 quantization.
            #expect(abs(m - exact) < 0.41)
            if t == 0.25 {
                // The lower ramps agree exactly at the original scaled taps
                // but not at the converged root. Keep the former.
                let retained = try await f.pixel(frame.textures[0], x: 64, y: 48).x * 128
                #expect(retained == 64.5)
            }
        }
    }

    @Test func transportedSilhouetteTracksBothEdges() async throws {
        let f = try FlowFixture(width: 160, height: 64)
        let (a, b, field) = try await f.motionScene("""
        bool block(uint2 p, uint left) {
            return p.y >= 16 && p.y < 48 && p.x >= left && p.x < left + 64;
        }
        kernel void scene(Out flow [[texture(0)]], Out mask [[texture(1)]], Out a [[texture(2)]],
                          Out b [[texture(3)]], uint2 p [[thread_position_in_grid]]) {
            half bg = half(1 + (p.x * 7 + p.y * 3) % 5) / 32;
            half old = block(p,32) ? 0.875h : bg, cur = block(p,64) ? 0.875h : bg;
            a.write(half4(old,old,old,1),p);
            b.write(half4(cur,cur,cur,1),p);
            if (p.x >= flow.get_width() || p.y >= flow.get_height()) return;
            uint2 mid = 4*p + 2;
            flow.write(block(mid,48) ? half4(-4,0,4,0) : half4(0),p);
            // Background visible in only one endpoint must use that endpoint.
            half w = block(mid,48) ? 0.5h : block(mid,32) ? 0.0h : block(mid,64) ? 1.0h : 0.5h;
            mask.write(half4(w),p);
        }
        """)
        let warper = try Metal4FrameWarper(context: f.context)
        let midpoint = try await warper.midpoint(previous: a, current: b, estimate: field)
        for multiplier in [InterpolationMultiplier.x4, .x3] {
            let steps = multiplier.timesteps
            let batch = try await warper.measuredFrames(previous: a, current: b, estimate: field, timesteps: steps)
            for (frame, t) in zip(batch.frames, steps) {
                if t == 0.5 { #expect(try await f.mismatches(frame, comparedTo: midpoint) == 0) }
                // Include both swept bands, not just the expected crossings: an
                // extra ghost edge or a hole in the strip must also fail.
                var transitions: [Int] = []
                for edge in [48,112] {
                    var bright = edge == 112
                    for x in (edge-16)..<(edge+16) {
                        let value = try await f.pixel(frame.textures[0], x: UInt32(x), y: 32).x
                        if (value > 0.5) != bright { transitions.append(x); bright.toggle() }
                    }
                }
                let left = 32 + 32*t
                print("32px block t=\(t): edges \(transitions), expected [\(left), \(left + 64)]")
                try #require(transitions.count == 2)
                #expect(abs(Float(transitions[0]) - left) <= 1)
                #expect(abs(Float(transitions[1]) - (left + 64)) <= 1)
            }
        }
    }

    @Test func batchPreparesOneMaskAndMatchesIndependentWarps() async throws {
        let f = try FlowFixture(width: 512, height: 256)
        let a = try await f.frame(shift: .zero, index: 1)
        let b = try await f.frame(shift: [16,8], index: 2)
        let field = try await f.poisonedField()
        let w = try Metal4FrameWarper(context: f.context, slotCount: 3)
        let single = try Metal4FrameWarper(context: f.context, slotCount: 1)
        let steps = InterpolationMultiplier.x4.timesteps
        let batch = try await w.measuredFrames(previous: a, current: b, estimate: field, timesteps: steps)
        try #require(batch.frames.count == steps.count)
        #expect(await w.standaloneMaskPasses == 1)
        let point = try #require(batch.frames[0].readyPoint)
        for (frame, t) in zip(batch.frames, steps) {
            #expect(frame.readyPoint?.event === point.event)
            #expect(frame.readyPoint?.value == point.value)
            let reference = try await single.measuredFrame(previous: a, current: b, estimate: field, timestep: t)
            #expect(reference.health == batch.health)
            #expect(try await f.mismatches(frame, comparedTo: reference.frame) == 0)
        }
    }

    @Test func partialBatchReservationRollsBackBeforeEncoding() async throws {
        let f = try FlowFixture(width: 128, height: 64)
        let a = try await f.edgeFrame(edge: 32, pts: 100)
        let b = try await f.edgeFrame(edge: 48, pts: 200)
        let field = try await f.poisonedField()
        let w = try Metal4FrameWarper(context: f.context, slotCount: 3)
        let held = try await w.midpoint(previous: a, current: b, estimate: field)
        await #expect(throws: FlowCapacityError.busy) {
            _ = try await w.timedFrames(previous: a, current: b, estimate: field, timesteps: InterpolationMultiplier.x4.timesteps)
        }
        #expect(await w.standaloneMaskPasses == 1)
        let pair = try await w.timedFrames(previous: a, current: b, estimate: field, timesteps: InterpolationMultiplier.x3.timesteps)
        #expect(pair.frames.count == 2)
        withExtendedLifetime(held) {}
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

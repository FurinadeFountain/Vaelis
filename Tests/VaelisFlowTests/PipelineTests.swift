import Testing
import VaelisCore
@testable import VaelisFlow

private actor Signal {
    private var opened = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    func wait() async {
        if !opened { await withCheckedContinuation { waiters.append($0) } }
    }
    func open() {
        opened = true
        for waiter in waiters { waiter.resume() }
        waiters.removeAll()
    }
}

private struct GatedEstimator: FlowEstimator {
    let spec: FlowModelSpec
    let backend: FlowBackend = .identitySynthetic
    let estimate: FlowEstimate
    let entered, resume: Signal
    func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate {
        if current.frameIndex == 3 {
            await entered.open()
            await resume.wait()
        }
        return estimate
    }
}

private struct GatedWarper: FrameWarper {
    let warp: Metal4FrameWarper
    let entered, resume: Signal
    func midpoint(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate) async throws -> CapturedFrame {
        if current.frameIndex == 2 {
            await entered.open()
            await resume.wait()
        }
        return try await warp.midpoint(previous: previous, current: current, estimate: estimate)
    }
}

extension FlowTests {
    @Test func twoPairsOverlapAndThirdDrops() async throws {
        let f = try FlowFixture(width: 256, height: 128)
        let a = try await f.frame(shift: .zero, index: 1)
        let b = try await f.frame(shift: [16,8], index: 2)
        let c = try await f.frame(shift: [32,16], index: 3)
        let field = try await f.poisonedField()
        let flow = GatedEstimator(spec: f.spec, estimate: field, entered: Signal(), resume: Signal())
        let warp = try GatedWarper(warp: Metal4FrameWarper(context: f.context), entered: Signal(), resume: Signal())
        let pipe = try AsyncFlowPipeline(estimator: flow, warper: warp)
        async let first = pipe.midpoint(previous: a, current: b)
        await warp.entered.wait()
        async let second = pipe.midpoint(previous: b, current: c)
        await flow.entered.wait()  // prior warp still in flight
        await #expect(throws: FlowCapacityError.busy) {
            _ = try await pipe.midpoint(previous: a, current: c)
        }
        await warp.resume.open()
        await flow.resume.open()
        let (one,two) = try await (first,second)
        #expect(one.frame.presentationTimeNs == 1500 && two.frame.presentationTimeNs == 2500)
        #expect(one.timings.totalMs >= one.timings.warpMs)
    }
}

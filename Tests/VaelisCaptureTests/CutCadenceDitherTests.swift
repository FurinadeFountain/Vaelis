import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisCapture

extension VaelisCaptureTests {
    @Test func cutSuppressesOnlyCrossCutPair() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        var previous: CapturedFrame?
        // Moderate full-field changes lock native cadence. The first cut needs
        // both reduction metrics; the second is a flash above the MAD override.
        for (i, code) in [40, 48, 56, 64, 122, 130, 235, 225].enumerated() {
            let current = try yuvFrame(context: context, packed: false, y0: UInt8(code), y1: UInt8(code), index: UInt64(i))
            let decision = try await detector.evaluate(previous: previous, current: current)
            #expect(decision.isSceneCut == (i == 4 || i == 6))
            #expect(!decision.isDuplicateOfPrevious)
            #expect(decision.shouldInterpolate == (i != 0 && i != 4 && i != 6))
            if i >= 3 { #expect(decision.mode == .fps60Native) }
            previous = current
        }
    }

    @Test func flashOverridesConfiguredSceneThresholds() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context, sceneCutThreshold: 0.9, sceneCutChangedRatio: 1)
        let dark = try yuvFrame(context: context, packed: false, y0: 24, y1: 24)
        let flash = try yuvFrame(context: context, packed: false, y0: 124, y1: 124, index: 1)
        _ = try await detector.evaluate(previous: nil, current: dark)
        let decision = try await detector.evaluate(previous: dark, current: flash)
        #expect((0.35..<0.9).contains(decision.lumaMeanAbsDiff))
        #expect(decision.isSceneCut && !decision.isDuplicateOfPrevious && !decision.shouldInterpolate)
    }

    @Test func panAndLocalizedContrastAreNotCuts() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        var previous: CapturedFrame?
        for i in 0...2 {
            let current = try yuvFrame(context: context, packed: false, y0: 0, y1: 0, index: UInt64(i)) { x, _ in
                if i == 2 && x < 20 { return 230 }
                return (x + min(i, 1) * 4) % 16 < 8 ? 36 : 64
            }
            let decision = try await detector.evaluate(previous: previous, current: current)
            if i != 0 {
                #expect(!decision.isSceneCut && decision.shouldInterpolate)
                if i == 1 { #expect(decision.lumaMeanAbsDiff < 0.20) }
                // Above the MAD threshold, but less than 45% of the image changed.
                if i == 2 { #expect((0.22..<0.35).contains(decision.lumaMeanAbsDiff)) }
            }
            previous = current
        }
    }

    @Test func tripletsLockAndLongStillHoldsUntilNewPattern() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let ids = [0,0,0,1,1,1,2,2,2,3,3,3,3,3,3,3,4,4,5,5,6,6]
        var previous: CapturedFrame?
        for (i, id) in ids.enumerated() {
            let code = UInt8(64 + id * 8)
            let current = try yuvFrame(context: context, packed: false, y0: code, y1: code,
                                       index: UInt64(i), slotNs: 8_333_333)
            let decision = try await detector.evaluate(previous: previous, current: current)
            #expect(decision.isDuplicateOfPrevious == (i > 0 && ids[i - 1] == id))
            if (6...16).contains(i) { #expect(decision.mode == .fps40In120) }
            if i >= 19 { #expect(decision.mode == .fps30In60) }
            previous = current
        }
    }

    @Test func bayerRemovalIsOptInAndPreservesTextEdges() async throws {
        let context = try Metal4Context()
        let ring = try UVCIngestRing(context: context, width: 96, height: 16, count: 3, outputFormat: .rgba16Float)
        func base(_ x: Int) -> Int { 38 + x / 4 }
        func code(_ x: Int, _ y: Int) -> UInt8 {
            if x >= 64 { return x % 4 == 2 ? 220 : 32 } // one-pixel strokes
            return UInt8(base(x) + ((x + y).isMultiple(of: 2) ? 3 : -3))
        }
        let raw = try yuvFrame(context: context, packed: false, y0: 0, y1: 0,
                               width: 96, height: 16, planarLuma: code)
        let baseline = try #require(await ring.ingest(raw))
        await ring.setDitherRemoval(true)
        let filtered = try #require(await ring.ingest(raw))
        await ring.setDitherRemoval(false)
        let off = try #require(await ring.ingest(raw))
        var before = 0.0, after = 0.0, edgeRetention = 1.0
        for y in 0..<16 {
            let reference = try await readRow(baseline, context: context, x: 0, y: y, width: 96)
            let enabled = try await readRow(filtered, context: context, x: 0, y: y, width: 96)
            let disabled = try await readRow(off, context: context, x: 0, y: y, width: 96)
            #expect(reference == disabled)
            for x in 0..<96 {
                // Oracle: unfiltered neutral-chroma BT.709 video-range decode rounded to FP16.
                let original = Float(Float16(Float(Int(code(x,y)) - 16) / 219))
                #expect(disabled[x] == SIMD4(original, original, original, 1))
                if x < 64 {
                    let target = Double(base(x) - 16) / 219
                    before += pow(Double(reference[x].x) - target, 2)
                    after += pow(Double(enabled[x].x) - target, 2)
                } else if x % 4 == 2 {
                    let oldContrast = reference[x].x - reference[x-1].x
                    let newContrast = enabled[x].x - enabled[x-1].x
                    edgeRetention = min(edgeRetention, Double(newContrast / oldContrast))
                }
            }
        }
        let reduction = 1 - sqrt(after / before)
        print(String(format: "4:2:0 FP16 Bayer gradient: RMS reduction %.2f%%, stroke contrast retained %.2f%%",
                     100 * reduction, 100 * edgeRetention))
        #expect(reduction >= 0.60)
        #expect(edgeRetention >= 0.98)
    }
}

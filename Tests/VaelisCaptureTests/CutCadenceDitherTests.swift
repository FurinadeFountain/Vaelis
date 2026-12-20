import CoreVideo
import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisCapture

extension VaelisCaptureTests {
    @Test func cadenceSamplesBothCheckerboardParitiesAt4K() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let base = try yuvFrame(context: context, packed: false, y0: 100, y1: 100, width: 3840, height: 2160)
        for parity in 0...1 {
            let changed = try yuvFrame(context: context, packed: false, y0: 100, y1: 100,
                                       index: 1, width: 3840, height: 2160) { x, y in
                (x + y) % 2 == parity ? 124 : 100
            }
            _ = try await detector.evaluate(previous: nil, current: base)
            let decision = try await detector.evaluate(previous: base, current: changed)
            #expect(!decision.isDuplicateOfPrevious, "parity \(parity)")
            // Each half-field change must recover half the full-field MAD.
            #expect(abs(decision.lumaMeanAbsDiff - 12.0 / 219) < 1e-5, "parity \(parity)")
        }
    }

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

    @Test(arguments: [UInt64(16_666_667), 8_333_333])
    func tripletsRequireFastTransport(slotNs: UInt64) async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        var previous: CapturedFrame?
        for i in 0...12 {
            let code = UInt8(64 + (i / 3) * 8)
            let current = try yuvFrame(context: context, packed: false, y0: code, y1: code,
                                       index: UInt64(i), slotNs: slotNs)
            let decision = try await detector.evaluate(previous: previous, current: current)
            #expect((decision.mode == .fps40In120) == (slotNs == 8_333_333 && i >= 6))
            previous = current
        }
    }

    @Test func isolatedLossKeepsLockAndClockButDiscontinuitiesReset() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let slot: UInt64 = 16_000_000
        func frame(_ index: UInt64, _ pts: UInt64, _ code: UInt8) throws -> CapturedFrame {
            let raw = try yuvFrame(context: context, packed: false, y0: code, y1: code, index: index)
            return try CapturedFrame(pixelBuffer: #require(raw.pixelBuffer), planeViews: raw.planeViews,
                                     presentationTimeNs: pts, captureHostTimeNs: pts, frameIndex: index)
        }
        let cases: [(UInt64, UInt64, CadenceMode)] = [
            (2, slot * 2, .fps60Native), (4, slot * 4, .fps60Native),
            (1, slot * 2, .fps60Native), (1, slot / 2, .fps60Native), (1, slot * 9 / 2, .fps60Native),
            (5, slot, .unknown), (1, slot * 9 / 2 + 1, .unknown), (1, slot / 2 - 1, .unknown)
        ]
        for (delta, duration, expected) in cases {
            var previous: CapturedFrame?
            for i in 0...3 {
                let current = try frame(UInt64(i), UInt64(i) * slot, UInt8(64 + i * 8))
                let decision = try await detector.evaluate(previous: previous, current: current)
                if i == 3 { #expect(decision.mode == .fps60Native) }
                previous = current
            }
            let pts = 3 * slot + duration
            let gap = try frame(3 + delta, pts, 200)
            let skipped = try await detector.evaluate(previous: previous, current: gap)
            #expect(skipped.mode == expected && skipped.lumaMeanAbsDiff == 0)
            #expect(!skipped.isDuplicateOfPrevious && !skipped.shouldInterpolate && !skipped.isSceneCut)
            let next = try frame(4 + delta, pts + slot, 208)
            let recovered = try await detector.evaluate(previous: gap, current: next)
            #expect(recovered.mode == expected && recovered.lumaMeanAbsDiff > 0)
            #expect(recovered.shouldInterpolate && !recovered.isDuplicateOfPrevious)
        }
    }

    @Test func dropClearsCompetingEvidenceWithoutLosingThirtyLock() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        var previous: CapturedFrame?
        // Two distinct pairs before the drop must not combine with the first
        // recovered pair to trigger a native-60 lock.
        for (i, code) in [64, 64, 72, 72, 80, 88, 96, 104, 112, 120, 128].enumerated() where i != 6 {
            let current = try yuvFrame(context: context, packed: false, y0: UInt8(code), y1: UInt8(code), index: UInt64(i))
            let decision = try await detector.evaluate(previous: previous, current: current)
            if (3...9).contains(i) { #expect(decision.mode == .fps30In60) }
            if i == 7 { #expect(!decision.shouldInterpolate && !decision.isDuplicateOfPrevious) }
            if i == 8 { #expect(decision.shouldInterpolate) }
            if i == 10 { #expect(decision.mode == .fps60Native) }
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

    @Test(arguments: 1...4)
    func mjpegBayerRemovalStaysInsideCheckerboardEnvelope(span: Int) async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        // At this height the stochastic cross includes (2,1) taps of opposite parity.
        let width = 32, height = 160
        let raw = try yuvFrame(context: context, packed: false, y0: 100, y1: 100,
                               width: width, height: height) { x, y in
            (x + y).isMultiple(of: 2) ? 100 : UInt8(100 + span)
        }
        let output = try await converter.convert(raw, restoration: .mjpeg, isMJPEG: true, ditherRemoval: true)
        // Compare in the actual FP16 storage domain, including all border pixels.
        let low = Float(Float16(84.0 / 219)), high = Float(Float16(Float(84 + span) / 219))
        let midpoint = (low + high) / 2
        var overshoots = 0, squaredError: Float = 0
        for y in 0..<height {
            let row = try await readRow(output, context: context, x: 0, y: y, width: width)
            for pixel in row {
                if !(low...high).contains(pixel.x) { overshoots += 1 }
                let error = pixel.x - midpoint
                squaredError += error * error
            }
        }
        #expect(overshoots == 0)
        let rms = sqrt(squaredError / Float(width * height))
        #expect(rms < 0.5 * ((high - low) / 2))
    }

    @Test func mjpegDebandsOneCodeRampWithoutErasingLumaSeamCorrection() async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        // A two-code vertical DCT seam intersects a non-block-aligned one-code ramp.
        // At 32p both cross axes have unit components, so the ramp adds half a code.
        let raw = try yuvFrame(context: context, packed: false, y0: 100, y1: 100, width: 32, height: 32) { x, y in
            UInt8(100 + (x < 8 ? 0 : 2) + (y + 5) / 16)
        }
        let output = try await converter.convert(raw, restoration: .mjpeg, isMJPEG: true)
        let top = try await readRow(output, context: context, x: 0, y: 10, width: 16).map { $0.x * 219 + 16 }
        let bottom = try await readRow(output, context: context, x: 0, y: 11, width: 16).map { $0.x * 219 + 16 }
        // These taps see the ramp but do not cross x=8. The outer seam weights
        // must survive alongside the ramp correction (plus IGN and FP16 rounding).
        #expect(abs(top[6] - (100.5 + 0.18 * 2)) < 0.13)
        #expect(abs(top[9] - (102.5 - 0.18 * 2)) < 0.13)
        // At the intersection, correcting the same two-code step twice would
        // reverse it. Both sides should instead reach the joint midpoint.
        for x in 7...8 {
            #expect(abs(top[x] - 101.5) < 0.13)
            #expect(abs(bottom[x] - 101.5) < 0.13)
        }
        #expect(abs(top[3] - 100.5) < 0.13)
        #expect(abs(bottom[3] - 100.5) < 0.13)
    }

    @Test func mjpegRetainsGuidedChromaAndDebandsDuringBayerRemoval() async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        var storage: CVPixelBuffer?
        let attributes: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true]
        try #require(CVPixelBufferCreate(nil, 32, 32, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                         attributes as CFDictionary, &storage) == kCVReturnSuccess)
        let buffer = try #require(storage)
        try #require(CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess)
        do {
            defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
            let luma = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 0)).assumingMemoryBound(to: UInt8.self)
            let uv = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 1)).assumingMemoryBound(to: UInt8.self)
            for y in 0..<32 {
                let row = y * CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
                for x in 0..<32 { luma[row + x] = (x + y).isMultiple(of: 2) ? 100 : 102 }
            }
            for y in 0..<16 {
                let row = y * CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
                for x in 0..<16 {
                    uv[row + 2 * x] = x < 5 ? (y < 5 ? 128 : 127) : (y < 5 ? 127 : 130)
                    uv[row + 2 * x + 1] = x < 5 ? 128 : 130
                }
            }
        }
        let bridge = try UVCTextureBridge(device: context.device)
        let raw = try CapturedFrame(pixelBuffer: buffer, planeViews: bridge.views(for: buffer),
                                    presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 0)
        let output = try await converter.convert(raw, restoration: .mjpeg, isMJPEG: true, ditherRemoval: true)
        // At (9,9) the four Cb tap deltas sum to zero but their guided weights
        // (9,3,3,1)/16 give -0.25 code. Cr still debands to the step midpoint.
        let pixel = try await readPixel(output, context: context, x: 9, y: 9)
        let y: Float = (101 - 16) / 219.0
        #expect(abs(pixel.x - (y + 1.5748 / 224)) < 0.0003)
        #expect(abs(pixel.z - (y - 1.8556 * 0.25 / 224)) < 0.0003)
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

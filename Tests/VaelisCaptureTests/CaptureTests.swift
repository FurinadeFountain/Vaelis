import AVFoundation
import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisCapture

@Suite(.serialized, .timeLimit(.minutes(1))) struct VaelisCaptureTests {
    @Test(arguments: [false, true])
    func bt709RangesAndRGBPassthrough(packed: Bool) async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        let frame = try yuvFrame(context: context, packed: packed, y0: 16, y1: 235)
        try #require(frame.pixelBuffer != nil && !frame.planeViews.isEmpty)
        let video = try await converter.convert(frame)
        #expect(video.frameIndex == frame.frameIndex && video.captureHostTimeNs == frame.captureHostTimeNs)
        #expect(video.presentationTimeNs == frame.presentationTimeNs && video.readyPoint != nil)
        expectRGB(try await readPixel(video, context: context), .zero)
        expectRGB(try await readPixel(video, context: context, x: 1), .one)
        let full = try await converter.convert(frame, colorRange: .fullRange)
        expectRGB(try await readPixel(full, context: context), .init(repeating: 16 / 255.0))
        expectRGB(try await readPixel(full, context: context, x: 1), .init(repeating: 235 / 255.0))
        let colored = try yuvFrame(context: context, packed: packed, y0: 98, y1: 98, cb: 166, cr: 145)
        let converted = try await converter.convert(colored, outputFormat: .bgra8Unorm)
        let yy: Float = 82 / 219.0, cb: Float = 38 / 224.0, cr: Float = 17 / 224.0
        let expected = SIMD3(yy + 1.5748 * cr, yy - 0.187324 * cb - 0.468124 * cr, yy + 1.8556 * cb)
        expectRGB(try await readPixel(converted, context: context), expected, tolerance: 0.003)
        let same = try await converter.convert(converted, outputFormat: .bgra8Unorm, colorRange: .videoRange)
        #expect(same === converted)
        let floatRGB = try await converter.convert(converted, colorRange: .videoRange)
        expectRGB(try await readPixel(floatRGB, context: context), expected, tolerance: 0.003)
    }

    @Test(arguments: [false, true])
    func fullFrameLumaAndDiscontinuity(packed: Bool) async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        func frame(_ index: UInt64, _ a: UInt8, _ b: UInt8, cb: UInt8 = 128) throws -> CapturedFrame {
            try yuvFrame(context: context, packed: packed, y0: a, y1: b, cb: cb, index: index)
        }
        let a = try frame(0, 16, 16), b = try frame(1, 16, 235), c = try frame(2, 16, 235, cb: 170)
        let first = try await detector.evaluate(previous: nil, current: a)
        #expect(first.mode == .unknown && first.lumaMeanAbsDiff == 0 && !first.isDuplicateOfPrevious && !first.shouldInterpolate)
        let partial = try await detector.evaluate(previous: a, current: b)
        #expect(abs(partial.lumaMeanAbsDiff - 0.5) < 0.0001)
        let chromaOnly = try await detector.evaluate(previous: b, current: c)
        #expect(chromaOnly.lumaMeanAbsDiff == 0 && chromaOnly.isDuplicateOfPrevious && !chromaOnly.shouldInterpolate)
        let afterGap = try frame(4, 235, 16)
        let gap = try await detector.evaluate(previous: c, current: afterGap)
        #expect(gap.mode == .unknown && gap.lumaMeanAbsDiff == 0 && !gap.isDuplicateOfPrevious && !gap.shouldInterpolate)
        await detector.reset()
        let reset = try await detector.evaluate(previous: afterGap, current: frame(5, 16, 235))
        #expect(reset.mode == .unknown && reset.lumaMeanAbsDiff == 0 && !reset.shouldInterpolate)
    }

    @Test func cadenceRelocksAfterPatternChangeAndMediaTimeJump() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let values: [UInt8] = [16, 50, 90, 130, 130, 170, 170, 200, 215, 235, 16]
        let expected: [CadenceMode] = [.unknown, .unknown, .unknown, .fps60Native, .fps60Native, .fps60Native,
                                       .fps30In60, .fps30In60, .fps30In60, .fps60Native, .unknown]
        var previous: CapturedFrame?
        for (i, value) in values.enumerated() {
            let fixture = try yuvFrame(context: context, packed: false, y0: value, y1: value, index: UInt64(i))
            let current = try CapturedFrame(pixelBuffer: #require(fixture.pixelBuffer), planeViews: fixture.planeViews,
                presentationTimeNs: fixture.presentationTimeNs + (i == 10 ? 100_000_000 : 0),
                captureHostTimeNs: fixture.captureHostTimeNs, frameIndex: fixture.frameIndex)
            let decision = try await detector.evaluate(previous: previous, current: current)
            #expect(decision.mode == expected[i])
            if i == 10 { #expect(decision.lumaMeanAbsDiff == 0 && !decision.isDuplicateOfPrevious && !decision.shouldInterpolate) }
            previous = current
        }
    }

    @Test(arguments: [CadenceMode.fps30In60, .fps60Native])
    func syntheticCadence(mode: CadenceMode) async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let source = try Synthetic4KFrameSource(context: context, cadence: mode, width: 321, height: 181)
        let converter = try YCbCrConverter(context: context)
        await source.start()
        defer { Task { await source.stop() } }
        var previous: CapturedFrame?
        var lockedDuplicate = false, lockedDistinct = false
        // Real-time sources can legitimately report a gap if the test host is busy.
        // Require a lock and actual interpolation decisions on contiguous slots.
        for _ in 0..<60 {
            let next = try #require(try await source.nextFrame())
            let current = mode == .fps60Native ? try await converter.convert(next) : next
            let decision = try await detector.evaluate(previous: previous, current: current)
            if let previous, current.frameIndex == previous.frameIndex + 1 {
                let duplicate = mode == .fps30In60 && current.frameIndex % 2 == 1
                #expect(decision.isDuplicateOfPrevious == duplicate)
                if duplicate {
                    #expect(decision.lumaMeanAbsDiff == 0 && !decision.shouldInterpolate)
                } else {
                    #expect(decision.lumaMeanAbsDiff > 0.01 && decision.shouldInterpolate)
                }
                if decision.mode == mode {
                    #expect(decision.shouldInterpolate == !duplicate)
                    if duplicate { lockedDuplicate = true } else { lockedDistinct = true }
                }
            }
            previous = current
            if lockedDistinct && (lockedDuplicate || mode == .fps60Native) { break }
        }
        #expect(lockedDistinct && (mode == .fps60Native || lockedDuplicate))
        await source.stop()
    }

    @Test(arguments: [false, true])
    func ingestDoesNotPublishDriverSurfacesOrOverwriteReaders(packed: Bool) async throws {
        let context = try Metal4Context()
        let ring = try UVCIngestRing(context: context, width: 64, height: 8, count: 1)
        let raw = try yuvFrame(context: context, packed: packed, y0: 16, y1: 235, range: .fullRange)
        do {
            let rgb = try #require(await ring.ingest(raw))
            #expect(rgb.pixelBuffer == nil && rgb.planeViews.isEmpty)
            #expect(rgb.pixelFormat == .bgra8Unorm && rgb.colorRange == .fullRange)
            #expect(rgb.textures[0].storageMode == .private && rgb.readyPoint != nil)
            #expect(try await ring.ingest(raw) == nil)
            expectRGB(try await readPixel(rgb, context: context), .init(repeating: 16 / 255.0))
        }
        #expect(try await ring.ingest(raw) != nil)
    }

    @Test(arguments: [false, true])
    func fusedIngestMatchesStandaloneDifference(packed: Bool) async throws {
        let context = try Metal4Context()
        let ring = try UVCIngestRing(context: context, width: 64, height: 8, count: 2,
                                     outputFormat: packed ? .rgba16Float : .bgra8Unorm)
        let fused = try GPUCadenceDetector(context: context)
        let standalone = try GPUCadenceDetector(context: context)
        var previous: CapturedFrame?
        // Uniform fields give identical SIMD-group subtotals, so atomic add
        // order cannot change the reference MAD even by a single bit.
        for (i, code) in [48, 48, 56, 56, 64, 72, 80, 144, 144, 152].enumerated() {
            let raw = try yuvFrame(context: context, packed: packed, y0: UInt8(code), y1: UInt8(code),
                                   index: UInt64(i), range: packed ? .fullRange : .videoRange)
            let current = try #require(await ring.ingest(raw))
            let actual = try await fused.evaluate(previous: previous, current: current)
            // The first detector consumes the entry; the second dispatches the
            // same kernel on exactly the same two private textures.
            let reference = try await standalone.evaluate(previous: previous, current: current)
            #expect(await fused.cacheHits == UInt64(i))
            #expect(await standalone.cacheHits == 0)
            #expect(actual.lumaMeanAbsDiff == reference.lumaMeanAbsDiff)
            #expect(actual.isDuplicateOfPrevious == reference.isDuplicateOfPrevious)
            #expect(actual.isSceneCut == reference.isSceneCut)
            #expect(actual.isSceneCut == (i == 7))
            #expect(actual.mode == reference.mode && actual.shouldInterpolate == reference.shouldInterpolate)
            previous = current
        }
    }

    @Test func evictedDifferenceRecomputesWithoutConsumingAnotherPair() async throws {
        let context = try Metal4Context()
        let ring = try UVCIngestRing(context: context, width: 64, height: 8, count: 10)
        let detector = try GPUCadenceDetector(context: context)
        var frames = [CapturedFrame]()
        // Nine reductions overflow the eight-entry handoff. Only the oldest
        // pair is a cut; the entry replacing it is a duplicate.
        for i in 0..<10 {
            let code: UInt8 = i == 0 ? 48 : 200
            let raw = try yuvFrame(context: context, packed: false, y0: code, y1: code, index: UInt64(i))
            frames.append(try #require(await ring.ingest(raw)))
        }
        _ = try await detector.evaluate(previous: nil, current: frames[0])
        let oldest = try await detector.evaluate(previous: frames[0], current: frames[1])
        #expect(await detector.cacheHits == 0)
        #expect(oldest.isSceneCut && oldest.lumaMeanAbsDiff > 0.6)
        _ = try await detector.evaluate(previous: nil, current: frames[8])
        let newest = try await detector.evaluate(previous: frames[8], current: frames[9])
        #expect(await detector.cacheHits == 1)
        #expect(newest.isDuplicateOfPrevious && newest.lumaMeanAbsDiff == 0)
    }

    @Test func staleReductionCannotPinOrMatchRecycledLease() async throws {
        let context = try Metal4Context()
        let ring = try UVCIngestRing(context: context, width: 64, height: 8, count: 2)
        let detector = try GPUCadenceDetector(context: context)
        let raw = try yuvFrame(context: context, packed: false, y0: 48, y1: 48)
        var first = try await ring.ingest(raw)
        weak var weakSecond: CapturedFrame?
        let recycledID: ObjectIdentifier
        do {
            let duplicate = try yuvFrame(context: context, packed: false, y0: 48, y1: 48, index: 1)
            let second = try #require(await ring.ingest(duplicate))
            weakSecond = second
            recycledID = ObjectIdentifier(second.textures[0])
        }
        // Leave the fused duplicate unconsumed. Reuse the exact texture,
        // index and PTS with new content but no live predecessor to fuse.
        #expect(weakSecond == nil)
        let changed = try yuvFrame(context: context, packed: false, y0: 200, y1: 200, index: 1)
        let replacement = try #require(await ring.ingest(changed))
        #expect(ObjectIdentifier(replacement.textures[0]) == recycledID)
        _ = try await detector.evaluate(previous: nil, current: #require(first))
        let fresh = try await detector.evaluate(previous: first, current: replacement)
        #expect(await detector.cacheHits == 0)
        #expect(fresh.isSceneCut && fresh.lumaMeanAbsDiff > 0.6 && !fresh.isDuplicateOfPrevious)
        first = nil
        // The other slot must also be reclaimable with replacement still held.
        let afterGap = try yuvFrame(context: context, packed: false, y0: 208, y1: 208, index: 3)
        let skipped = try #require(await ring.ingest(afterGap))
        let gap = try await detector.evaluate(previous: replacement, current: skipped)
        #expect(gap.lumaMeanAbsDiff == 0 && !gap.shouldInterpolate && !gap.isDuplicateOfPrevious)
        #expect(await detector.cacheHits == 0)
    }

    @Test func mjpegRestorationAttenuatesDCTSeamInFP16() async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        // Construct a 64x16 420v frame with a small 8x8 DCT luma seam at x=8 (codes 120 -> 125).
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(nil, 64, 16, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                         [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &buffer)
        let pb = try #require(status == kCVReturnSuccess ? buffer : nil)
        CVPixelBufferLockBaseAddress(pb, [])
        let yBase = try #require(CVPixelBufferGetBaseAddressOfPlane(pb, 0)).assumingMemoryBound(to: UInt8.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for y in 0..<16 {
            for x in 0..<64 {
                yBase[y * yStride + x] = x < 8 ? 120 : (x < 32 ? 125 : 205)
            }
        }
        let uvBase = try #require(CVPixelBufferGetBaseAddressOfPlane(pb, 1)).assumingMemoryBound(to: UInt8.self)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for y in 0..<8 {
            for x in 0..<32 {
                uvBase[y * uvStride + x * 2] = 128
                uvBase[y * uvStride + x * 2 + 1] = 128
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        let bridge = try UVCTextureBridge(device: context.device)
        let frame = try CapturedFrame(pixelBuffer: pb, planeViews: bridge.views(for: pb),
                                      presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 1, colorRange: .videoRange)
        let rawRGB = try await converter.convert(frame, outputFormat: .rgba16Float, restoration: .off, isMJPEG: true)
        let restoredRGB = try await converter.convert(frame, outputFormat: .rgba16Float, restoration: .mjpeg, isMJPEG: true)
        #expect(restoredRGB.pixelFormat == .rgba16Float)
        let rawL = try await readPixel(rawRGB, context: context, x: 7, y: 8).x
        let rawR = try await readPixel(rawRGB, context: context, x: 8, y: 8).x
        let resL = try await readPixel(restoredRGB, context: context, x: 7, y: 8).x
        let resR = try await readPixel(restoredRGB, context: context, x: 8, y: 8).x
        // Deblocking must strictly soften the small 8x8 DCT boundary jump
        #expect(abs(resR - resL) <= 0.20 * abs(rawR - rawL))

        for x in [31, 32] {
            let raw = try await readPixel(rawRGB, context: context, x: x, y: 8)
            #expect(try await readPixel(restoredRGB, context: context, x: x, y: 8) == raw)
        }
        print(String(format: "DCT seam %.6f -> %.6f (%.3f%% attenuation)", abs(rawR - rawL), abs(resR - resL),
                     100 * (1 - abs(resR - resL) / abs(rawR - rawL))))
    }

    @Test func mjpegPreservesLowContrast4KMicrotexture() async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        // Two- and three-pixel stripes, ±3 legal luma codes. The 5px period
        // walks through every phase of both the DCT grid and the old 16px fill.
        let frame = try yuvFrame(context: context, packed: false, y0: 120, y1: 120,
                                 width: 3840, height: 2160) { x, _ in x % 5 < 2 ? 117 : 123 }
        func contrast(_ mode: CaptureRestorationMode) async throws -> Double {
            let rgb = try await converter.convert(frame, outputFormat: .rgba16Float, restoration: mode, isMJPEG: true)
            let row = try await readRow(rgb, context: context, x: 80, y: 1080, width: 3680)
            let mean = row.reduce(0.0) { $0 + Double($1.x) } / Double(row.count)
            return sqrt(row.reduce(0.0) { $0 + pow(Double($1.x) - mean, 2) } / Double(row.count))
        }
        let raw = try await contrast(.off)
        let restored = try await contrast(.mjpeg)
        print(String(format: "4K microtexture RMS %.6f -> %.6f (%.3f%% retained)", raw, restored, 100 * restored / raw))
        #expect(raw > 0.01)
        #expect(restored >= 0.90 * raw)
    }

    @Test(arguments: [false, true])
    func thirtyWarm4KFP16MJPEGFrames(ditherRemoval: Bool) async throws {
        let context = try Metal4Context()
        let bridge = try UVCTextureBridge(device: context.device)
        var pb4K: CVPixelBuffer?
        let st4K = CVPixelBufferCreate(nil, 3840, 2160, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                       [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &pb4K)
        let buf4K = try #require(st4K == kCVReturnSuccess ? pb4K : nil)
        // Mix a slow banded gradient with detailed, high-contrast regions.
        try #require(CVPixelBufferLockBaseAddress(buf4K, []) == kCVReturnSuccess)
        for plane in 0...1 {
            let base = CVPixelBufferGetBaseAddressOfPlane(buf4K, plane)!.assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buf4K, plane)
            for row in 0..<CVPixelBufferGetHeightOfPlane(buf4K, plane) {
                for x in 0..<3840 {
                    let band = (row / 32 + x / 64) % 64
                    base[row * stride + x] = UInt8(plane == 1 ? 100 + band : (x < 1920 ? 96 + band : 24 + (x ^ row) % 208))
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(buf4K, [])
        let frame4K = try CapturedFrame(pixelBuffer: buf4K, planeViews: bridge.views(for: buf4K),
                                        presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 2, colorRange: .videoRange)
        let ring = try UVCIngestRing(context: context, width: 3840, height: 2160, count: 2,
                                     outputFormat: .rgba16Float, restoration: .mjpeg, isMJPEG: true,
                                     ditherRemoval: ditherRemoval)
        var samples = [Double]()
        for i in 0..<38 {
            let start = DispatchTime.now().uptimeNanoseconds
            let frame = try await ring.ingest(frame4K)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            #expect(frame?.pixelFormat == .rgba16Float && frame?.width == 3840 && frame?.height == 2160)
            if i >= 8 { samples.append(ms) }
        }
        samples.sort()
        print(String(format: "4K MJPEG -> FP16 (%@, Bayer %@, 8 warmup + 30): wall p50 %.3f p95 %.3f mean %.3f ms",
                     context.device.name, ditherRemoval ? "on" : "off", (samples[14] + samples[15]) / 2, samples[28], samples.reduce(0, +) / 30))

    }

    @Test(arguments: [0, 6], [256, 2160])
    func wideBandBlueSkyGradientIsSmoothedWithoutBlurringSharpEdge(offset: Int, height: Int) async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        // 420v sky ramp with 32px-wide 8-bit plateaus (Y steps by 2, Cb steps by 2 every 32 rows)
        // plus a crisp dark silhouette (Y=20) on x < 40 to confirm edge preservation.
        let width = height == 2160 ? 3840 : 256
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                         [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary, &buffer)
        let pb = try #require(status == kCVReturnSuccess ? buffer : nil)
        CVPixelBufferLockBaseAddress(pb, [])
        let yBase = try #require(CVPixelBufferGetBaseAddressOfPlane(pb, 0)).assumingMemoryBound(to: UInt8.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for y in 0..<height {
            let band = (y + offset) / 32
            for x in 0..<width {
                yBase[y * yStride + x] = x < 40 ? 20 : UInt8(110 + band * 2)
            }
        }
        let uvBase = try #require(CVPixelBufferGetBaseAddressOfPlane(pb, 1)).assumingMemoryBound(to: UInt8.self)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for y in 0..<(height / 2) {
            let band = (y + offset / 2) / 16
            for x in 0..<(width / 2) {
                uvBase[y * uvStride + x * 2] = x < 20 ? 128 : UInt8(168 - band * 2)
                uvBase[y * uvStride + x * 2 + 1] = 122
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        let bridge = try UVCTextureBridge(device: context.device)
        let frame = try CapturedFrame(pixelBuffer: pb, planeViews: bridge.views(for: pb),
                                      presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 7, colorRange: .videoRange)
        let rawRGB = try await converter.convert(frame, outputFormat: .rgba16Float, restoration: .off, isMJPEG: true)
        let smoothRGB = try await converter.convert(frame, outputFormat: .rgba16Float, restoration: .mjpeg, isMJPEG: true)
        // Measure both block-aligned and non-DCT-aligned 32px bands.
        let boundary = 128 - offset
        let rawTop = try await readPixel(rawRGB, context: context, x: 150, y: boundary - 1).z
        let rawBot = try await readPixel(rawRGB, context: context, x: 150, y: boundary).z
        let smTop = try await readPixel(smoothRGB, context: context, x: 150, y: boundary - 1).z
        let smBot = try await readPixel(smoothRGB, context: context, x: 150, y: boundary).z
        let rawJump = abs(rawBot - rawTop)
        let smoothJump = abs(smBot - smTop)
        // Verify dark silhouette edge x=39 -> x=40 stays razor sharp
        let edgeDark = try await readPixel(smoothRGB, context: context, x: 39, y: boundary).z
        let edgeSky = try await readPixel(smoothRGB, context: context, x: 40, y: boundary).z
        // A stochastic cross may land differently at each column. Check the
        // mean absolute jump as well, without cancellation across the edge.
        func meanJump(_ rgb: CapturedFrame) async throws -> Double {
            let samples = width - 112
            let top = try await readRow(rgb, context: context, x: 80, y: boundary - 1, width: samples)
            let bottom = try await readRow(rgb, context: context, x: 80, y: boundary, width: samples)
            return zip(top, bottom).reduce(0.0) { $0 + Double(abs($1.0.z - $1.1.z)) } / Double(top.count)
        }
        let rawMean = try await meanJump(rawRGB)
        let restoredMean = try await meanJump(smoothRGB)
        print(String(format: "Sky mean absolute jump (%dp, offset %d) %.6f -> %.6f (%.3f%% attenuation)",
                     height, offset, rawMean, restoredMean, 100 * (1 - restoredMean / rawMean)))
        #expect(restoredMean <= rawMean * 0.25)
        print(String(format: "Wide-band sky deband (offset %d) | band jump %.6f -> %.6f | silhouette edge %.3f -> %.3f",
                     offset, rawJump, smoothJump, edgeDark, edgeSky))
        #expect(smoothJump <= rawJump * 0.15)
        #expect(edgeSky - edgeDark > 0.45)
    }

    @Test func restoredUniformFieldsMatchBT709InBothRanges() async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        let raw = try yuvFrame(context: context, packed: false, y0: 98, y1: 98, cb: 166, cr: 145)
        for range in [ColorRangeMode.videoRange, .fullRange] {
            let y: Float = range == .videoRange ? 82 / 219.0 : 98 / 255.0
            let uvScale: Float = range == .videoRange ? 224 : 255
            let cb = 38 / uvScale, cr = 17 / uvScale
            let expected = SIMD3(y + 1.5748 * cr, y - 0.187324 * cb - 0.468124 * cr, y + 1.8556 * cb)
            let decoded = try await converter.convert(raw, colorRange: range, restoration: .off)
            let reference = try await readPixel(decoded, context: context)
            for channel in 0..<3 {
                #expect(reference[channel] == Float(Float16(expected[channel])))
            }
            for mode in [CaptureRestorationMode.chromaOnly, .mjpeg] {
                let restored = try await converter.convert(raw, colorRange: range, restoration: mode, isMJPEG: true)
                for x in [0, 7, 8, 31, 63] {
                    #expect(try await readPixel(restored, context: context, x: x, y: 7) == reference)
                }
            }
        }
    }

    @Test func noisyDuplicateCadenceAndFaintNativeMotion() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let strict = try GPUCadenceDetector(context: context, duplicateThreshold: 0.001)
        let converter = try YCbCrConverter(context: context)
        var previous: CapturedFrame?
        for i in 0..<48 {
            // 30-in-60 with alternating +/-1 code, spatially coherent in 8px
            // JPEG blocks. Then switch to a native 60 Hz one-code/frame fade,
            // and finally a tiny moving bright feature with similarly low MAD.
            let raw = try yuvFrame(context: context, packed: false, y0: 0, y1: 0, index: UInt64(i)) { x, y in
                if i < 24 {
                    let noise: Int
                    if i < 12 {
                        noise = (x/8 + i) % 2 == 0 ? 1 : -1
                    } else {
                        // Independent deterministic pixel jitter across recompressions.
                        var hash = UInt32(i * 512 + y * 64 + x)
                        hash = (hash ^ (hash >> 16)) &* 0x45d9f3b
                        hash = (hash ^ (hash >> 16)) &* 0x45d9f3b
                        noise = Int((hash ^ (hash >> 16)) % 3) - 1
                    }
                    return UInt8(70 + (i/2 % 3)*20 + noise)
                }
                if i < 36 { return UInt8(100 + i) }
                return x == (i % 64) && y < 4 ? 180 : 120
            }
            let current = try await converter.convert(raw, restoration: .mjpeg, isMJPEG: true)
            let decision = try await detector.evaluate(previous: previous, current: current)
            let exact = try await strict.evaluate(previous: previous, current: current)
            if i < 24 && i % 2 == 1 {
                #expect(decision.lumaMeanAbsDiff > 0.001 && decision.isDuplicateOfPrevious)
                #expect(!exact.isDuplicateOfPrevious)
            }
            if (4..<24).contains(i) { #expect(decision.mode == .fps30In60) }
            if i >= 26 { #expect(decision.mode == .fps60Native && !decision.isDuplicateOfPrevious) }
            previous = current
        }
    }

    @Test func burstEvictsOnlyUnobservedRingLease() async throws {
        let context = try Metal4Context()
        let ring = try UVCIngestRing(context: context, width: 64, height: 8, count: 2)
        let mailbox = FrameMailbox(capacity: 8)
        let raw = try yuvFrame(context: context, packed: false, y0: 16, y1: 235)
        let held = try #require(await ring.ingest(raw))
        for i in 1...5 {
            let indexed = try CapturedFrame(pixelBuffer: #require(raw.pixelBuffer), planeViews: raw.planeViews,
                                            presentationTimeNs: UInt64(i) * 16_666_667, captureHostTimeNs: 0,
                                            frameIndex: UInt64(i))
            mailbox.publish(try #require(await ring.ingest(indexed, reclaimingFrom: mailbox)))
        }
        #expect(mailbox.dropped == 4)
        let latest = try #require(try await mailbox.next())
        #expect(latest.frameIndex == 5 && latest.textures[0] !== held.textures[0])
        #expect(try await ring.ingest(raw, reclaimingFrom: mailbox) == nil)
        withExtendedLifetime((held, latest)) {}
    }

    @Test func concurrentConversionsKeepConstantsAndBindingsIndependent() async throws {
        let context = try Metal4Context()
        let converter = try YCbCrConverter(context: context)
        try await withThrowingTaskGroup(of: Void.self) { group in
            for i in 0..<12 {
                group.addTask {
                    let code = UInt8(48 + i * 9)
                    let frame = try yuvFrame(context: context, packed: false, y0: code, y1: code)
                    let range: ColorRangeMode = i.isMultiple(of: 2) ? .fullRange : .videoRange
                    let output = try await converter.convert(frame, colorRange: range)
                    let expected = range == .fullRange ? Float(code) / 255 : Float(code - 16) / 219
                    expectRGB(try await readPixel(output, context: context), .init(repeating: expected))
                }
            }
            try await group.waitForAll()
        }
    }

    @Test func native4KLeaseAndStop() async throws {
        let context = try Metal4Context()
        let source = try Synthetic4KFrameSource(context: context, cadence: .fps60Native, ringSize: 2)
        await source.start()
        defer { Task { await source.stop() } }
        let a = try #require(try await source.nextFrame())
        let b = try #require(try await source.nextFrame())
        #expect(a.pixelBuffer == nil && a.width == 3840 && a.height == 2160 && a.colorRange == .fullRange)
        #expect(a.textures[0].storageMode == .private && a.textures[0] !== b.textures[0])
        let point = try #require(a.readyPoint)
        let p = try await readPixel(a, context: context, x: 1920, y: 1080)
        expectRGB(p, .one)
        #expect(point.event.signaledValue >= point.value)
        let waiting = Task { try await source.nextFrame() }
        try await Task.sleep(for: .milliseconds(80))
        #expect(await source.droppedFrames > 0)
        #expect(try await readPixel(a, context: context, x: 1920, y: 1080) == p)
        withExtendedLifetime((a, b)) {}
        await source.stop()
        #expect(try await waiting.value == nil)
        #expect(try await source.nextFrame() == nil)
        print("4K GPU: \(context.device.name), \(a.width)x\(a.height) private BGRA8, event \(point.value), no CV/CPU backing")
    }

    @Test func native4KCadenceUnderLivePacing() async throws {
        let context = try Metal4Context()
        let detector = try GPUCadenceDetector(context: context)
        let source = try Synthetic4KFrameSource(context: context)
        await source.start()
        defer { Task { await source.stop() } }
        var previous: CapturedFrame?
        var firstHost: UInt64 = 0, lastHost: UInt64 = 0, gaps: UInt64 = 0
        var sawLockedMidpoint = false
        for _ in 0..<31 {
            let current = try #require(try await source.nextFrame())
            let decision = try await detector.evaluate(previous: previous, current: current)
            if let previous {
                gaps += current.frameIndex - previous.frameIndex - 1
            } else { firstHost = current.captureHostTimeNs }
            lastHost = current.captureHostTimeNs
            if decision.mode == .fps30In60 && decision.shouldInterpolate { sawLockedMidpoint = true }
            previous = current
        }
        await source.stop()
        #expect(sawLockedMidpoint)
        let rate = 30e9 / Double(lastHost - firstHost)
        print(String(format: "4K synthetic + sampled luma: 31 captured, %.2f slots/s, %llu missing between delivered frames", rate, gaps))
    }

    @Test func boundedMailboxDropsOldestAndPropagatesFailures() async throws {
        let context = try Metal4Context()
        let mailbox = FrameMailbox(capacity: 1)
        let a = try yuvFrame(context: context, packed: false, y0: 16, y1: 235)
        let b = try yuvFrame(context: context, packed: false, y0: 16, y1: 235, index: 1)
        mailbox.publish(a)
        mailbox.publish(b)
        #expect(mailbox.dropped == 1)
        #expect(try await mailbox.next() === b)
        let waiting = Task { try await mailbox.next() }
        mailbox.finish(.captureFormatUnavailable("unplugged"))
        await #expect(throws: VaelisError.self) { try await waiting.value }
        mailbox.publish(a)
        await #expect(throws: VaelisError.self) { try await mailbox.next() }
    }

    @Test func nominalUVC60HzDoesNotSelect5994Hz() {
        let nominal = UVCCaptureFormat(width: 3840, height: 2160, pixelFormat: .nv12VideoRange420v,
                                       minimumFPS: 60.000240000960005, maximumFPS: 60.000240000960005, transport: .raw)
        let ntsc = UVCCaptureFormat(width: 3840, height: 2160, pixelFormat: .nv12VideoRange420v,
                                    minimumFPS: 59.940179700658746, maximumFPS: 59.940179700658746, transport: .raw)
        #expect(nominal.supports(fps: 60) && !nominal.supports(fps: 59.94))
        #expect(ntsc.supports(fps: 59.94) && !ntsc.supports(fps: 60))
    }

    @Test func hardwareDiscoveryDiagnostic() async throws {
        let devices = UVCFrameSource.discoverDevices()
        print("AVFoundation video authorization: \(AVCaptureDevice.authorizationStatus(for: .video).rawValue)")
        let cards = devices.filter { $0.name.localizedCaseInsensitiveContains("Live Gamer") || $0.name.localizedCaseInsensitiveContains("GC553G2") }
        for device in cards {
            let groups = Dictionary(grouping: device.formats) { "\($0.width)x\($0.height) \($0.pixelFormat.rawValue)" }
            let summary = groups.keys.sorted().map { key in
                let rates = Set(groups[key]!.map { String(format: "%.2f–%.2f", $0.minimumFPS, $0.maximumFPS) }).sorted()
                return "\(key) [\(rates.joined(separator: ", "))]"
            }
            print("UVC \(device.name) \(device.uniqueID): \(summary.joined(separator: "; "))")
        }
        if cards.isEmpty { print("No GC553G2 exposed to this process; hardware probe is diagnostic only.") }
        if let card = cards.first {
            let context = try Metal4Context()
            for selector in ["GC553G2", "Live Gamer Ultra 2.1", card.name, card.uniqueID] {
                // Preflight an unsupported format to verify selection without
                // opening the camera, acquiring the device, or prompting for TCC.
                let unsupported = UVCFrameSource(context: context, deviceNameOrUID: selector, width: 333, height: 111)
                do {
                    try await unsupported.start()
                    Issue.record("Unexpectedly accepted 333x111")
                    await unsupported.stop()
                } catch VaelisError.captureFormatUnavailable(let detail) {
                    #expect(detail.contains(card.name) && detail.contains("333x111"))
                }
            }
        }
        let source = try UVCFrameSource(context: Metal4Context(), deviceNameOrUID: "Vaelis definitely unavailable test UID")
        await #expect(throws: VaelisError.self) { try await source.start() }
        #expect(try await source.nextFrame() == nil)
    }
}


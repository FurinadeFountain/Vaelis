import CoreVideo
import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisCapture

private func clipURL() -> URL {
    FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".vaelisclip")
}

// Independent reference serialization, ignoring stride bytes.
private func activeBytes(_ image: CVPixelBuffer) throws -> Data {
    try #require(CVPixelBufferLockBaseAddress(image, .readOnly) == kCVReturnSuccess)
    defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
    var bytes = Data()
    let planes = CVPixelBufferGetPlaneCount(image)
    for p in 0..<max(1, planes) {
        let base = planes == 0 ? CVPixelBufferGetBaseAddress(image) : CVPixelBufferGetBaseAddressOfPlane(image, p)
        let stride = planes == 0 ? CVPixelBufferGetBytesPerRow(image) : CVPixelBufferGetBytesPerRowOfPlane(image, p)
        let height = planes == 0 ? CVPixelBufferGetHeight(image) : CVPixelBufferGetHeightOfPlane(image, p)
        let width = CVPixelBufferGetWidth(image) * (planes == 0 ? 2 : 1)
        let start = try #require(base).assumingMemoryBound(to: UInt8.self)
        for row in 0..<height { bytes.append(start + row * stride, count: width) }
    }
    return bytes
}

private func packetSize(_ url: URL) throws -> Int {
    let data = try Data(contentsOf: url)
    let jsonSize = data.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self)) }
    return data.count - 12 - Int(jsonSize)
}

extension VaelisCaptureTests {
    @Test(arguments: [false, true])
    func rawClipRoundTrip(packed: Bool) async throws {
        let url = clipURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let context = try Metal4Context()
        let reference = try YCbCrConverter(context: context)
        // Deliberately require padded rows, non-neutral chroma and nonconsecutive frame indices.
        let inputs = try [1, 4].map { i in
            try yuvFrame(context: context, packed: packed, y0: UInt8(35 + i), y1: 196,
                         cb: 83, cr: 164, index: UInt64(i), range: .fullRange, width: 34, height: 16,
                         planarLuma: { x, y in UInt8(70 + (x / 8) * 12 + y + i) })
        }
        let header = RawClipHeader(width: 34, height: 16, pixelFormat: inputs[0].pixelFormat, colorRange: .fullRange,
                                   transport: .mjpeg, nominalFPS: 60)
        let recorder = try RawClipRecorder(to: url, header: header)
        for input in inputs {
            let buffer = try #require(input.pixelBuffer)
            #expect((packed ? CVPixelBufferGetBytesPerRow(buffer) : CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
                    > header.width * (packed ? 2 : 1))
            #expect(recorder.record(buffer, frameIndex: input.frameIndex, ptsNs: input.presentationTimeNs,
                                    captureHostNs: input.captureHostTimeNs))
        }
        let final = await recorder.stop()
        try #require(final.framesWritten == inputs.count && final.lastError == nil && !final.isRecording)
        let reader = try RawClipReader(url: url)
        #expect(reader.header == header)
        for input in inputs {
            let raw = try #require(try reader.nextFrame())
            #expect(try activeBytes(raw.pixelBuffer) == activeBytes(input.pixelBuffer!))
        }
        #expect(try reader.nextFrame() == nil)
        for (mode, precision) in [(CaptureRestorationMode.off, CapturePrecision.standard8Bit),
                                  (.off, .highPrecisionFP16), (.mjpeg, .highPrecisionFP16), (.auto, .highPrecisionFP16)] {
            let replay = try RawClipFrameSource(context: context, url: url, restoration: mode, precision: precision)
            try await replay.start()
            for input in inputs {
                let frame = try #require(try await replay.nextFrame())
                #expect(frame.frameIndex == input.frameIndex && frame.presentationTimeNs == input.presentationTimeNs)
                #expect(frame.captureHostTimeNs == input.captureHostTimeNs && frame.colorRange == .fullRange)
                let expectedFormat: MTLPixelFormat = precision == .standard8Bit ? .bgra8Unorm : .rgba16Float
                #expect(frame.textures[0].pixelFormat == expectedFormat)
                let live = try await reference.convert(input, outputFormat: expectedFormat,
                                                       restoration: mode == .auto ? .mjpeg : mode, isMJPEG: true)
                for y in 0..<header.height {
                    let actual = try await readRow(frame, context: context, x: 0, y: y, width: header.width)
                    let expected = try await readRow(live, context: context, x: 0, y: y, width: header.width)
                    #expect(actual.withUnsafeBytes { Data($0) } == expected.withUnsafeBytes { Data($0) })
                }
            }
            #expect(try await replay.nextFrame() == nil)
            await replay.stop()
        }
    }

    @Test func rawClipCapPreservesLastWholePacket() async throws {
        let baseline = clipURL(), capped = clipURL()
        defer { for u in [baseline, capped] { try? FileManager.default.removeItem(at: u) } }
        let input = try yuvFrame(context: Metal4Context(), packed: false, y0: 99, y1: 120)
        let header = RawClipHeader(width: input.width, height: input.height, pixelFormat: input.pixelFormat,
                                   colorRange: .videoRange, transport: .raw, nominalFPS: 60)
        let image = try #require(input.pixelBuffer)
        let first = try RawClipRecorder(to: baseline, header: header)
        first.record(image, frameIndex: 0, ptsNs: 1, captureHostNs: 2)
        let one = await first.stop()
        // A single byte remains after packet #1: not even the second packet header fits.
        let second = try RawClipRecorder(to: capped, header: header, maxBytes: one.bytesWritten + 1)
        for i: UInt64 in 0..<3 { second.record(image, frameIndex: i, ptsNs: i+1, captureHostNs: i+2) }
        let deadline = ContinuousClock.now + .seconds(2)
        while second.progress.isRecording && ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        #expect(!second.progress.isRecording)
        let final = await second.stop()
        #expect(final.lastError == nil && final.framesWritten == 1 && final.bytesWritten == one.bytesWritten)
        #expect(try Data(contentsOf: capped).count == Int(final.bytesWritten))
        let reader = try RawClipReader(url: capped)
        #expect(try reader.nextFrame()?.frameIndex == 0)
        #expect(try reader.nextFrame() == nil)

        let file = try FileHandle(forWritingTo: capped)
        try file.truncate(atOffset: final.bytesWritten - 1)
        try file.close()
        let truncated = try RawClipReader(url: capped)
        #expect(throws: (any Error).self) { try truncated.nextFrame() }
    }

    @Test func rawClipDurationExpiresEvenWithoutSamples() async throws {
        let url = clipURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let header = RawClipHeader(width: 64, height: 8, pixelFormat: .nv12VideoRange420v,
                                   colorRange: .videoRange, transport: .raw, nominalFPS: 60)
        let recorder = try RawClipRecorder(to: url, header: header, durationSeconds: 0.1)
        try await Task.sleep(for: .milliseconds(1200))
        let final = recorder.progress
        #expect(!final.isRecording && final.targetSeconds == 1 && final.elapsedSeconds == 1 && final.lastError == nil)
        #expect(try RawClipReader(url: url).nextFrame() == nil)
    }

    @Test func rawClipStalledWriterDropsOnlyOverflow() async throws {
        let url = clipURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let input = try yuvFrame(context: Metal4Context(), packed: false, y0: 91, y1: 152)
        let header = RawClipHeader(width: input.width, height: input.height, pixelFormat: input.pixelFormat,
                                   colorRange: .videoRange, transport: .raw, nominalFPS: 60)
        let image = try #require(input.pixelBuffer)
        let writer = DispatchQueue(label: "test.rawClip.slowDisk", qos: .utility)
        let gate = DispatchSemaphore(value: 0)
        // Explicit stall: the producer must finish all eight calls before the writer can run.
        let recorder = try RawClipRecorder(to: url, header: header, durationSeconds: 5,
                                           maxBytes: 10_000_000, writer: writer)
        writer.async { gate.wait() }
        for i: UInt64 in 0..<8 {
            #expect(recorder.record(image, frameIndex: i, ptsNs: i, captureHostNs: i) == (i < 6))
        }
        #expect(recorder.progress.framesWritten == 0 && recorder.progress.droppedFrames == 2)
        gate.signal()
        let final = await recorder.stop()
        #expect(final.framesWritten == 6 && final.droppedFrames == 2 && final.lastError == nil)
        let reader = try RawClipReader(url: url)
        for i: UInt64 in 0..<6 { #expect(try reader.nextFrame()?.frameIndex == i) }
        #expect(try reader.nextFrame() == nil)
    }

    @Test func rawClip4KThroughput() async throws {
        let url = clipURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let width = 3840, height = 2160
        let frame = try yuvFrame(context: Metal4Context(), packed: false, y0: 87, y1: 89, cb: 124, cr: 143,
                                 width: width, height: height)
        let image = try #require(frame.pixelBuffer)
        // Synthetic mixed detail: a seeded noise patch covering 1/4 of every luma row;
        // the rest is a periodic field. No assumption about actual gameplay entropy.
        try #require(CVPixelBufferLockBaseAddress(image, []) == kCVReturnSuccess)
        let base = CVPixelBufferGetBaseAddressOfPlane(image, 0)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
        var seed: UInt32 = 42
        for y in 0..<height {
            for x in 0..<(width / 4) {
                seed = seed &* 1664525 &+ 1013904223
                base[y * stride + x] = UInt8(truncatingIfNeeded: seed >> 24)
            }
        }
        CVPixelBufferUnlockBaseAddress(image, [])
        let header = RawClipHeader(width: width, height: height, pixelFormat: frame.pixelFormat,
                                   colorRange: .videoRange, transport: .raw, nominalFPS: 60)
        let recorder = try RawClipRecorder(to: url, header: header)
        let frameCount = 6 // one full staging pool, no producer sleeps; includes final fsync
        let start = DispatchTime.now().uptimeNanoseconds
        for i in 0..<frameCount {
            #expect(recorder.record(image, frameIndex: UInt64(i), ptsNs: UInt64(i) * 16_666_667,
                                    captureHostNs: UInt64(i) * 16_666_667))
        }
        let final = await recorder.stop()
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        try #require(final.framesWritten == frameCount && final.droppedFrames == 0 && final.lastError == nil)
        let packets = try packetSize(url)
        let rawBytes = width * height * 3 / 2 * frameCount
        let ratio = Double(rawBytes) / Double(packets - frameCount * 32)
        let projected = Int(final.bytesWritten) - packets + packets * 300 / frameCount
        print(String(format: "RawClip mixed-detail 4K420v: frames=%d file=%llu bytes, %.3fx LZ4, %.1f raw MB/s, %.1f file MB/s (incl. sync), projected 5s@60=%d bytes",
                     frameCount, final.bytesWritten, ratio, Double(rawBytes) / seconds / 1e6,
                     Double(final.bytesWritten) / seconds / 1e6, projected))
    }
}

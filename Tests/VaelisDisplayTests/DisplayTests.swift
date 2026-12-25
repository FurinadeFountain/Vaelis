import AppKit
import ImageIO
import CoreVideo
import Foundation
import Metal
import QuartzCore
import Testing
import VaelisCore
@testable import VaelisDisplay

@Test func physicalDrawableDimensions() {
    #expect(DrawableSizing.pixels(bounds: CGSize(width: 2560, height: 1440), backingScaleFactor: 2)
            == CGSize(width: 5120, height: 2880))
    #expect(DrawableSizing.pixels(bounds: CGSize(width: 511.75, height: 287.6), backingScaleFactor: 2)
            == CGSize(width: 1024, height: 575))
}

@Test func pacingEvictsCompletePairsWithoutReplacingInFlightWork() {
    var slots = PresentationSlots<Int>()
    slots.enqueue(0)
    #expect(slots.begin() == 0)
    slots.enqueuePair(midpoint: 1, original: 2)
    slots.enqueuePair(midpoint: 3, original: 4)
    #expect(slots.depth == 5 && slots.droppedFrames == 0)
    #expect(slots.begin() == nil)
    slots.enqueuePair(midpoint: 5, original: 6)
    #expect(slots.depth == 5 && slots.droppedFrames == 2)
    // Only one slot needed: still evict BOTH 3 and 4, not just midpoint 3.
    slots.enqueue(7)
    #expect(slots.depth == 4 && slots.droppedFrames == 4)
    // Again only one slot needed, this time for an arriving pair.
    slots.enqueuePair(midpoint: 8, original: 9)
    #expect(slots.depth == 4 && slots.droppedFrames == 6)
    for expected in 7...9 {
        slots.finish()
        #expect(slots.begin() == expected)
    }
    slots.finish()
    #expect(slots.begin() == nil)
}

@Test func overflowAfterMidpointSubmissionEvictsOnlyTheLoneOriginal() {
    var slots = PresentationSlots<Int>()
    slots.enqueuePair(midpoint: 1, original: 2)
    #expect(slots.begin() == 1)
    slots.enqueuePair(midpoint: 3, original: 4)
    slots.enqueuePair(midpoint: 5, original: 6)
    #expect(slots.depth == 5 && slots.droppedFrames == 1)
    for expected in 3...6 {
        slots.finish()
        #expect(slots.begin() == expected)
    }
}

@Test func sixtyTo120HzPreservesFrameOrderAcrossClockBeatAndFlowJitter() {
    // Ticks of 1/3 µs: 59.94 Hz input (60000/1001), 120 Hz display.
    var slots = PresentationSlots<Int>()
    var nextPair = 0
    var displayed = [Int]()
    for vsync in 0..<7500 {
        let now = vsync * 25000
        slots.finish() // GPU retires before the next VSync
        while nextPair < 3600 {
            let ready = nextPair * 50050 + (nextPair.isMultiple(of: 2) ? 27000 : 30000)
            guard ready <= now else { break }
            slots.enqueuePair(midpoint: 2 * nextPair, original: 2 * nextPair + 1)
            nextPair += 1
        }
        if let frame = slots.begin() { displayed.append(frame) }
    }
    #expect(displayed == Array(0..<7200))
    #expect(slots.droppedFrames == 0)
}

@Test func staleGroupsRecoverWithoutCapacityPressure() {
    var pairs = PresentationSlots<Int>()
    pairs.enqueueGroup(generated: [1], original: 2, enqueuedAt: 0)
    pairs.enqueueGroup(generated: [3], original: 4, enqueuedAt: 0.033)
    #expect(pairs.expireStale(now: 0.050, maxAge: 0.045) == 2)
    #expect(pairs.depth == 2 && pairs.expiredFrames == 2 && pairs.droppedFrames == 0)
    #expect(pairs.begin() == 3)
    pairs.finish()
    // Another stall with only the source left must not blank the display.
    #expect(pairs.expireStale(now: 0.150, maxAge: 0.045) == 0)
    #expect(pairs.begin() == 4)

    var quads = PresentationSlots<Int>()
    quads.enqueueGroup(generated: [1, 2, 3], original: 4, enqueuedAt: 0)
    quads.enqueueGroup(generated: [5, 6, 7], original: 8, enqueuedAt: 0.033)
    #expect(quads.expireStale(now: 0.080, maxAge: 0.028) == 7)
    #expect(quads.depth == 1 && quads.expiredFrames == 7 && quads.droppedFrames == 0)
    quads.enqueueGroup(generated: [9, 10, 11], original: 12, enqueuedAt: 0.081)
    for expected in 8...12 {
        #expect(quads.begin() == expected)
        quads.finish()
    }
}

@Test func staleGeneratedSuffixRetainsOriginalAndValidEvictionBoundary() {
    var slots = PresentationSlots<Int>()
    slots.enqueueGroup(generated: [1, 2, 3], original: 4, enqueuedAt: 0)
    #expect(slots.begin() == 1)
    #expect(slots.expireStale(now: 0.028, maxAge: 0.028) == 0)
    #expect(slots.expireStale(now: 0.050, maxAge: 0.028) == 2)
    #expect(slots.inFlight && slots.depth == 2)
    slots.finish()
    slots.enqueuePair(midpoint: 5, original: 6)
    slots.enqueuePair(midpoint: 7, original: 8)
    #expect(slots.droppedFrames == 1)
    for expected in 5...8 {
        #expect(slots.begin() == expected)
        slots.finish()
    }
}

@Test func healthyBuffered120HzPairsAndQuadsNeverSelfExpire() {
    // 60 -> 120 Hz with an initial 2-pair cushion (raw queue ages up to ~33 ms)
    // plus +/-3.5 ms flow jitter: the old 28 ms threshold self-evicted healthy frames.
    var pairs = PresentationSlots<Int>()
    let period120 = DisplayRate.hz120.framePeriod
    let maxAge120 = DisplayRate.hz120.maxStaleAge
    pairs.enqueuePair(midpoint: 0, original: 1, enqueuedAt: 0.0)
    pairs.enqueuePair(midpoint: 2, original: 3, enqueuedAt: 0.016)
    var nextPair = 2
    var displayed = [Int]()
    for vsync in 0..<2500 {
        let now = 0.020 + Double(vsync) * period120
        pairs.finish()
        while nextPair < 1200 {
            let jitter = (nextPair % 3 == 0 ? 0.0035 : (nextPair % 3 == 1 ? -0.0025 : 0.001))
            let ready = Double(nextPair) * (1.0 / 60.0) + jitter
            guard ready <= now else { break }
            pairs.enqueuePair(midpoint: 2 * nextPair, original: 2 * nextPair + 1, enqueuedAt: ready)
            nextPair += 1
        }
        pairs.expireStale(now: now, maxAge: maxAge120, framePeriod: period120)
        if let frame = pairs.begin() { displayed.append(frame) }
    }
    #expect(displayed == Array(0..<2400))
    #expect(pairs.expiredFrames == 0 && pairs.droppedFrames == 0)

    // 30 -> 120 Hz (4x) with 2 buffered quads (maxPending = 8): a group's own
    // playout spans 25 ms before any buffering delay.
    var quads = PresentationSlots<Int>()
    quads.enqueueGroup(generated: [0, 1, 2], original: 3, enqueuedAt: 0.0)
    quads.enqueueGroup(generated: [4, 5, 6], original: 7, enqueuedAt: 0.033)
    var nextQuad = 2
    var quadOut = [Int]()
    for vsync in 0..<900 {
        let now = 0.036 + Double(vsync) * period120
        quads.finish()
        while nextQuad < 200 {
            let jitter = nextQuad.isMultiple(of: 2) ? 0.003 : -0.002
            let ready = Double(nextQuad) * (1.0 / 30.0) + jitter
            guard ready <= now else { break }
            let base = 4 * nextQuad
            quads.enqueueGroup(generated: [base, base + 1, base + 2], original: base + 3, enqueuedAt: ready)
            nextQuad += 1
        }
        quads.expireStale(now: now, maxAge: maxAge120, framePeriod: period120)
        if let frame = quads.begin() { quadOut.append(frame) }
    }
    #expect(quadOut == Array(0..<800))
    #expect(quads.expiredFrames == 0 && quads.droppedFrames == 0)
}

@Test func partialPrefixExpiryPreservesGroupRemainingCountsOnCapacityEviction() {
    let period120 = DisplayRate.hz120.framePeriod
    let maxAge120 = DisplayRate.hz120.maxStaleAge
    var quads = PresentationSlots<Int>()
    quads.enqueueGroup(generated: [1, 2, 3], original: 4, enqueuedAt: 0.0)
    quads.enqueueGroup(generated: [5, 6, 7], original: 8, enqueuedAt: 0.040)
    // At t = 0.055 s: slot 0 (excess 55 ms > 50 ms) expires, while slot 1..3
    // (excess 46.7 / 38.3 / 30.0 ms) remain intact with valid suffix counts 3, 2, 1.
    #expect(quads.expireStale(now: 0.055, maxAge: maxAge120, framePeriod: period120) == 1)
    #expect(quads.depth == 7 && quads.expiredFrames == 1 && quads.droppedFrames == 0)
    // Enqueuing a third quad must evict exactly the 3 surviving slots of group 1
    // (leaving group 2 and group 3 intact).
    quads.enqueueGroup(generated: [9, 10, 11], original: 12, enqueuedAt: 0.056)
    #expect(quads.droppedFrames == 3)
    var out = [Int]()
    while let frame = quads.begin() {
        out.append(frame)
        quads.finish()
    }
    #expect(out == Array(5...12))

    // A genuine 100 ms stall at 60 Hz expires the stale pair and keeps the newer pair.
    var pairs60 = PresentationSlots<Int>()
    pairs60.enqueuePair(midpoint: 1, original: 2, enqueuedAt: 0.0)
    pairs60.enqueuePair(midpoint: 3, original: 4, enqueuedAt: 0.080)
    #expect(pairs60.expireStale(now: 0.105, maxAge: DisplayRate.hz60.maxStaleAge,
                                framePeriod: DisplayRate.hz60.framePeriod) == 2)
    #expect(pairs60.begin() == 3)
}

@Test func captureAndPresentationUseSameUptimeEpoch() {
    let before = CACurrentMediaTime()
    let host = Double(DispatchTime.now().uptimeNanoseconds) / 1e9
    let after = CACurrentMediaTime()
    #expect(host >= before - 0.005 && host <= after + 0.005)
}

private func splitFrame(_ context: Metal4Context, width: Int, height: Int,
                        left: UInt32 = 0xff00ff00, right: UInt32 = 0xffff0000) throws -> CapturedFrame {
    let row = Array(repeating: left, count: width / 2)
            + Array(repeating: right, count: width - width / 2)
    return try repeatedRowFrame(context, row: row, height: height)
}

private func repeatedRowFrame(_ context: Metal4Context, row: [UInt32], height: Int) throws -> CapturedFrame {
    let width = row.count
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width,
                                                              height: height, mipmapped: false)
    descriptor.usage = .shaderRead
    descriptor.storageMode = .shared
    let texture = try #require(context.device.makeTexture(descriptor: descriptor))
    row.withUnsafeBytes { bytes in
        for y in 0..<height {
            texture.replace(region: MTLRegionMake2D(0, y, width, 1), mipmapLevel: 0,
                            withBytes: bytes.baseAddress!, bytesPerRow: width * 4)
        }
    }
    return try CapturedFrame(texture: texture, presentationTimeNs: 7, captureHostTimeNs: 5, frameIndex: 2)
}

/// Private MetalFX output is never CPU-accessed in the product. Copy only the
/// requested test texels to CPU-visible storage after the isolated render finishes.
private func sample(_ image: CapturedFrame, xs: [Int], context: Metal4Context) async throws -> [UInt32] {
    try await readback(image, xs: xs, context: context, type: UInt32.self)
}

private func readback<T: BitwiseCopyable & Sendable>(_ image: CapturedFrame, xs: [Int], context: Metal4Context,
                                                      type: T.Type, y: Int? = nil) async throws -> [T] {
    let texture = image.textures[0]
    let pixels = try #require(context.device.makeBuffer(length: xs.count * 256, options: .storageModeShared))
    let allocator = try #require(context.device.makeCommandAllocator())
    let command = try #require(context.device.makeCommandBuffer())
    let set = try context.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    set.addAllocation(texture)
    set.addAllocation(pixels)
    set.commit()
    command.beginCommandBuffer(allocator: allocator)
    command.useResidencySet(set)
    let encoder = try #require(command.makeComputeCommandEncoder())
    for (index, x) in xs.enumerated() {
        encoder.copy(sourceTexture: texture, sourceSlice: 0, sourceLevel: 0,
                     sourceOrigin: MTLOrigin(x: x, y: y ?? texture.height / 2, z: 0),
                     sourceSize: MTLSize(width: 1, height: 1, depth: 1),
                     destinationBuffer: pixels, destinationOffset: index * 256,
                     destinationBytesPerRow: 256, destinationBytesPerImage: 256)
    }
    encoder.endEncoding()
    command.endCommandBuffer()
    let _: Void = try await withCheckedThrowingContinuation { continuation in
        let options = MTL4CommitOptions()
        options.addFeedbackHandler { result in
            if let error = result.error { continuation.resume(throwing: error) }
            else { continuation.resume() }
        }
        context.commandQueue.commit([command], options: options)
    }
    defer { withExtendedLifetime((allocator, command, set, image)) {} }
    return xs.indices.map { pixels.contents().load(fromByteOffset: $0 * 256, as: T.self) }
}

@Test func headless4KTo5KPreservesSplitAndTimesRealGPU() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 3840, height: 2160)
    for pass in 1...3 {
        let display = try await renderer.renderOffscreen(frame, width: 5120, height: 2880)
        let m = display.measurement
        #expect(display.frame.width == 5120 && display.frame.height == 2880)
        #expect(display.frame.presentationTimeNs == 7 && display.frame.frameIndex == 2)
        #expect(m.scalerPath == "MTL4FXSpatialScaler(3840x2160->5120x2880)")
        #expect(m.gpuMs > 0 && m.metalFXMs > 0)
        let pixels = try await sample(display.frame, xs: [16, 2556, 2564, 5104], context: context)
        for pixel in pixels.prefix(2) {
            #expect((pixel >> 8) & 255 >= 250)
            #expect((pixel >> 16) & 255 <= 5)
        }
        for pixel in pixels.suffix(2) {
            #expect((pixel >> 16) & 255 >= 250)
            #expect((pixel >> 8) & 255 <= 5)
        }
        print(String(format: "%@ | %@ | pass %d | GPU %.3f ms | MetalFX %.3f ms",
                     context.device.name, m.scalerPath, pass, m.gpuMs, m.metalFXMs))
    }
    #expect(await renderer.scalerBuildCount == 1)
}

@Test func resizeRebuildsAndOneToOneBlitsExactly() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 128, height: 72)
    _ = try await renderer.renderOffscreen(frame, width: 192, height: 108)
    _ = try await renderer.renderOffscreen(frame, width: 256, height: 144)
    #expect(await renderer.scalerBuildCount == 2)
    let smaller = try splitFrame(context, width: 96, height: 54)
    _ = try await renderer.renderOffscreen(smaller, width: 256, height: 144)
    #expect(await renderer.scalerBuildCount == 3)
    let direct = try await renderer.renderOffscreen(frame, width: 128, height: 72)
    #expect(direct.measurement.scalerPath == "Direct1:1")
    #expect(direct.measurement.metalFXMs == 0)
    #expect(try await sample(direct.frame, xs: [63, 64], context: context) == [0xff00ff00, 0xffff0000])
}

@Test func displayDecodesVideoRangeAndWaitsForProducer() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let w = 128, h = 72
    let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                  kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]]
    var buffer: CVPixelBuffer?
    let created = CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                      attrs as CFDictionary, &buffer)
    try #require(created == kCVReturnSuccess)
    let pixelBuffer = try #require(buffer)
    try #require(CVPixelBufferLockBaseAddress(pixelBuffer, []) == kCVReturnSuccess)
    for y in 0..<h {
        let row = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0)! + y * CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        memset(row, 16, w / 2)
        memset(row + w / 2, 235, w / 2)
    }
    memset(CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 1)!, 128, CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 1) * h / 2)
    CVPixelBufferUnlockBaseAddress(pixelBuffer, [])

    var textureCache: CVMetalTextureCache?
    try #require(CVMetalTextureCacheCreate(nil, nil, context.device, nil, &textureCache) == kCVReturnSuccess)
    let cache = try #require(textureCache)
    var views: [CVMetalTexture] = []
    for (plane, format) in [MTLPixelFormat.r8Unorm, .rg8Unorm].enumerated() {
        var view: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixelBuffer, nil, format,
                        CVPixelBufferGetWidthOfPlane(pixelBuffer, plane), CVPixelBufferGetHeightOfPlane(pixelBuffer, plane),
                        plane, &view)
        try #require(status == kCVReturnSuccess)
        views.append(try #require(view))
    }
    let gate = try #require(context.device.makeSharedEvent())
    let ready = try #require(context.device.makeSharedEvent())
    context.commandQueue.waitForEvent(gate, value: 1)
    context.commandQueue.signalEvent(ready, value: 1)
    let frame = try CapturedFrame(pixelBuffer: pixelBuffer, planeViews: views, presentationTimeNs: 0,
                                  captureHostTimeNs: 0, frameIndex: 0, readyPoint: GPUReadyPoint(event: ready, value: 1))
    DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(100)) { gate.signaledValue = 1 }
    let display = try await renderer.renderOffscreen(frame, width: w, height: h)
    #expect(ready.signaledValue == 1)
    #expect(try await sample(display.frame, xs: [16, 112], context: context) == [0xff000000, 0xffffffff])
    let scaled = try await renderer.renderOffscreen(frame, width: 256, height: 144)
    #expect(try await sample(scaled.frame, xs: [16, 224], context: context) == [0xff000000, 0xffffffff])
    let full = try CapturedFrame(pixelBuffer: pixelBuffer, planeViews: views, presentationTimeNs: 0,
                                 captureHostTimeNs: 0, frameIndex: 0, colorRange: .fullRange)
    let fullOutput = try await renderer.renderOffscreen(full, width: w, height: h)
    #expect(try await sample(fullOutput.frame, xs: [16, 112], context: context) == [0xff101010, 0xffebebeb])
}

@Test func windowSmallerThanSourceUsesExactDrawableSize() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 384, height: 216)
    let output = try await renderer.renderOffscreen(frame, width: 256, height: 144)
    #expect(output.measurement.scalerPath == "MTL4FXSpatialScaler(384x216->256x144)")
    #expect(try await sample(output.frame, xs: [32, 224], context: context) == [0xff00ff00, 0xffff0000])
}

@MainActor
private final class DisplayLinkProbe: NSObject, @preconcurrency CAMetalDisplayLinkDelegate {
    var result: Result<DisplayMeasurement, any Error>?
    var submit: (@MainActor (any CAMetalDrawable) -> Void)?

    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        guard let submit else { return }
        self.submit = nil
        link.isPaused = true
        submit(update.drawable)
    }
}

@MainActor @Test func displayLinkOwnedDrawablePresentsWithPrivateMetalFXOutput() async throws {
    try await exerciseDrawable(edr: false)
}

@MainActor @Test func edrSplitCompositePresentsToRealFP16Drawable() async throws {
    try await exerciseDrawable(edr: true, split: true)
}

@MainActor @Test func lanczosTargetsNonPrivateDrawableWithoutBlit() async throws {
    try await exerciseDrawable(edr: false, mode: .lanczos3AR)
}

@MainActor @Test func lanczosFusedEDRPresentsToRealFP16Drawable() async throws {
    try await exerciseDrawable(edr: true, mode: .lanczos3AR)
}

@MainActor private func exerciseDrawable(edr: Bool, mode: DisplayScalerMode = .metalFX, split: Bool = false) async throws {
    let context = try Metal4Context()
    let renderer = try DisplayRenderSlot(context: context)
    let frame = try splitFrame(context, width: 320, height: 180)
    // No visible window: exercise real Core Animation storage, drawable fences
    // and presentation, not a second private texture masquerading as a drawable.
    let layer = CAMetalLayer()
    layer.device = context.device
    layer.pixelFormat = edr ? .rgba16Float : .bgra8Unorm
    layer.wantsExtendedDynamicRangeContent = edr
    layer.colorspace = CGColorSpace(name: edr ? CGColorSpace.extendedLinearDisplayP3 : CGColorSpace.itur_709)
    layer.framebufferOnly = false
    layer.drawableSize = CGSize(width: 640, height: 360)
    let probe = DisplayLinkProbe()
    let link = CAMetalDisplayLink(metalLayer: layer)
    let options = CompositeOptions(color: .init(edr: .init(isEnabled: edr), scalerMode: mode),
                                   split: .init(isEnabled: split), screenHeadroom: 2)
    var storage: MTLStorageMode?
    probe.submit = { drawable in
        #expect(drawable.texture.pixelFormat == options.color.pixelFormat)
        storage = drawable.texture.storageMode
        do {
            try renderer.submit(frame, originalReference: frame, options: options, output: drawable.texture,
                                slot: DrawableSlot(drawable: drawable, residency: layer.residencySet)) { result in
                Task { @MainActor in probe.result = result }
            }
        } catch {
            probe.result = .failure(error)
        }
    }
    link.delegate = probe
    link.add(to: .main, forMode: .common)
    defer { link.invalidate(); probe.submit = nil }
    let deadline = ContinuousClock.now + .seconds(4)
    while probe.result == nil && ContinuousClock.now < deadline {
        try await Task.sleep(for: .milliseconds(10))
    }
    let result = try #require(probe.result, "Expected GPU feedback for a fresh display-link drawable").get()
    let storageMode = try #require(storage)
    #expect(result.width == 640 && result.height == 360)
    #expect(result.metalFXMs > 0)
    let path = mode == .metalFX ? "MTL4FXSpatialScaler" : "Lanczos3-AR"
    #expect(result.scalerPath.hasPrefix("\(path)(320x180->640x360)"))
    if edr && mode == .lanczos3AR && !split {
        #expect(result.scalerPath == "Lanczos3-AR(320x180->640x360)+FusedComposite")
    } else if edr {
        #expect(result.scalerPath.hasSuffix("+DisplayComposite"))
    } else if mode == .lanczos3AR {
        #expect(result.scalerPath == "Lanczos3-AR(320x180->640x360)")
    } else if storageMode != .private {
        #expect(result.scalerPath.hasSuffix("+DrawableBlit"))
    }
    print("CAMetalLayer storage=\(storageMode.rawValue) path=\(result.scalerPath)")
}

@Test func alternatingWarpAndOriginalReusePerFormatScalers() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let original = try splitFrame(context, width: 320, height: 180)
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 320, height: 180,
                                                        mipmapped: false)
    desc.usage = .shaderRead
    desc.storageMode = .shared
    let texture = try #require(context.device.makeTexture(descriptor: desc))
    let line = Array(repeating: SIMD4<Float16>(1, 0, 0, 1), count: 320)
    line.withUnsafeBytes { pixels in
        for y in 0..<180 {
            texture.replace(region: MTLRegionMake2D(0, y, 320, 1), mipmapLevel: 0,
                            withBytes: pixels.baseAddress!, bytesPerRow: 320 * 8)
        }
    }
    let warped = try CapturedFrame(texture: texture, presentationTimeNs: 8, captureHostTimeNs: 5, frameIndex: 2)
    for frame in [original, warped, original, warped] {
        _ = try await renderer.measureOffscreen(frame, width: 640, height: 360)
    }
    #expect(await renderer.scalerBuildCount == 2)
    let scaled = try await renderer.renderOffscreen(warped, width: 640, height: 360)
    #expect(try await sample(scaled.frame, xs: [320], context: context) == [0xffff0000])
    let direct = try await renderer.renderOffscreen(warped, width: 320, height: 180)
    #expect(try await sample(direct.frame, xs: [160], context: context) == [0xffff0000])
}

@Test func packedYUVSUsesBothLumaSamplesAndRec709Chroma() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                  kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]]
    var buffer: CVPixelBuffer?
    let created = CVPixelBufferCreate(nil, 128, 72, kCVPixelFormatType_422YpCbCr8_yuvs,
                                      attrs as CFDictionary, &buffer)
    try #require(created == kCVReturnSuccess)
    let pb = try #require(buffer)
    try #require(CVPixelBufferLockBaseAddress(pb, []) == kCVReturnSuccess)
    for y in 0..<72 {
        let row = CVPixelBufferGetBaseAddress(pb)! + y * CVPixelBufferGetBytesPerRow(pb)
        for pair in 0..<64 {
            // Distinct lumas share blue-biased chroma, Y0 Cb Y1 Cr.
            row.storeBytes(of: SIMD4<UInt8>(64, 170, 128, 90), toByteOffset: pair * 4, as: SIMD4<UInt8>.self)
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, [])
    var cache: CVMetalTextureCache?
    try #require(CVMetalTextureCacheCreate(nil, nil, context.device, nil, &cache) == kCVReturnSuccess)
    var view: CVMetalTexture?
    try #require(CVMetalTextureCacheCreateTextureFromImage(nil, try #require(cache), pb, nil, .gbgr422,
                                                          128, 72, 0, &view) == kCVReturnSuccess)
    let frame = try CapturedFrame(pixelBuffer: pb, planeViews: [try #require(view)], presentationTimeNs: 0,
                                  captureHostTimeNs: 0, frameIndex: 0)
    let direct = try await renderer.renderOffscreen(frame, width: 128, height: 72)
    let pixels = try await sample(direct.frame, xs: [64, 65], context: context)
    for (pixel, yCode) in zip(pixels, [64.0, 128.0]) {
        let y = (yCode - 16) / 219, cb = (170.0 - 128) / 224, cr = (90.0 - 128) / 224
        let expected = [y + 1.8556 * cb, y - 0.187324 * cb - 0.468124 * cr, y + 1.5748 * cr]
        for (channel, value) in expected.enumerated() {
            let actual = Int(pixel >> (8 * channel) & 255)
            #expect(abs(actual - Int((max(0, min(1, value)) * 255).rounded())) <= 1)
        }
    }
}

@Test func edrLiftsHighlightsButPreservesColorManagedMidtones() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 64, height: 32, left: 0xff666666, right: 0xfff2f2f2)
    let settings = DisplayColorSettings(edr: .init(isEnabled: true, maxHeadroomOverride: 2))
    let output = try await renderer.renderOffscreen(frame, width: 128, height: 64, colorSettings: settings)
    #expect(output.frame.pixelFormat == .rgba16Float)
    #expect(output.measurement.scalerPath == "MTL4FXSpatialScaler(64x32->128x64)+DisplayComposite")
    let pixels = try await readback(output.frame, xs: Array(0..<128), context: context, type: SIMD4<Float16>.self)
    for pixel in pixels {
        for channel in 0..<4 { #expect(pixel[channel].isFinite && pixel[channel] >= 0 && pixel[channel] <= 2) }
    }
    // Relative to the same color in the baseline layer's actual macOS profile.
    let source = try #require(CGColorSpace(name: CGColorSpace.itur_709))
    let destination = try #require(CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3))
    let gray = try #require(CGColor(colorSpace: source, components: [0.4, 0.4, 0.4, 1]))
    let reference = try #require(gray.converted(to: destination, intent: .relativeColorimetric, options: nil)?.components)
    #expect(abs(Float(pixels[24].x) - Float(reference[0])) < 0.002)
    #expect(pixels[100].x > 1 && pixels[100].x <= 2)
    print(String(format: "EDR 2.0x | 0.40 -> %.4f linear (ColorSync %.4f) | 0.95 -> %.4f linear",
                 Float(pixels[24].x), reference[0], Float(pixels[100].x)))
}

@Test func splitSamplesRawAndEnhancedWithTwoPhysicalDividerPixels() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let raw = try splitFrame(context, width: 64, height: 32, left: 0xff9900cc, right: 0xff9900cc)
    let enhanced = try splitFrame(context, width: 64, height: 32, left: 0xff008833, right: 0xff008833)
    let output = try await renderer.renderOffscreen(enhanced, width: 128, height: 64, originalReference: raw,
                                                    splitCompare: .init(isEnabled: true))
    let pixels = try await sample(output.frame, xs: [0, 62, 63, 64, 65, 127], context: context)
    #expect(pixels == [0xff9900cc, 0xff9900cc, 0xffffffff, 0xffffffff, 0xff008833, 0xff008833])
    let white = try splitFrame(context, width: 64, height: 32, left: 0xffffffff, right: 0xffffffff)
    let edr = try await renderer.renderOffscreen(white, width: 64, height: 32, originalReference: white,
                          colorSettings: .init(edr: .init(isEnabled: true, maxHeadroomOverride: 2)),
                          splitCompare: .init(isEnabled: true, dividerPosition: 0.25))
    let linear = try await readback(edr.frame, xs: [2, 15, 16, 17], context: context, type: SIMD4<Float16>.self)
    #expect(linear[0].x == 1 && linear[1].x == 1 && linear[2].x == 1 && linear[3].x > 1)
}

@Test func rec709RedConvertsIntoTaggedDisplayP3() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let input = try splitFrame(context, width: 32, height: 16, left: 0xffff0000, right: 0xffff0000)
    let output = try await renderer.renderOffscreen(input, width: 32, height: 16, colorSettings: .init(colorSpace: .displayP3))
    let packed = try await sample(output.frame, xs: [0], context: context)[0]
    let source = try #require(CGColorSpace(name: CGColorSpace.itur_709))
    let destination = try #require(CGColorSpace(name: CGColorSpace.displayP3))
    let red = try #require(CGColor(colorSpace: source, components: [1, 0, 0, 1]))
    let reference = try #require(red.converted(to: destination, intent: .relativeColorimetric, options: nil)?.components)
    for i in 0..<3 {
        let channel = Double(packed >> (8 * (2-i)) & 255)
        #expect(abs(channel - reference[i] * 255) < 2)
    }
}

@Test func lumaStatisticsAreAdvisoryAndLimitedByDefault() {
    #expect(VideoRangeAnalyzer.hint(minLuma: 17, maxLuma: 234) == .videoRange)
    #expect(VideoRangeAnalyzer.hint(minLuma: 16, maxLuma: 235) == .videoRange)
    #expect(VideoRangeAnalyzer.hint(minLuma: 7, maxLuma: 246) == .fullRange)
    #expect(VideoRangeAnalyzer.hint(minLuma: 0, maxLuma: 170) == .fullRange)
}

@MainActor @Test func hiddenWindowCommandsUpdateLayerWithoutWritingPersistence() throws {
    let before = UserDefaults.standard.string(forKey: "Vaelis.MainWindowFrame")
    let presenter = try Metal4DisplayPresenter(context: Metal4Context(), persistsWindowFrame: true, showsWindow: false)
    defer { presenter.close() }
    let viewport = try #require(presenter.window.contentView?.subviews.compactMap { $0 as? MetalViewport }.first)
    #expect(!presenter.window.isVisible)
    #expect(presenter.window.styleMask.contains(.fullSizeContentView))
    #expect(presenter.window.contentAspectRatio == CGSize(width: 16, height: 9))
    var commands: [DisplayCommand] = []
    presenter.onCommand = { commands.append($0) }
    func press(_ key: String, command: Bool = false) throws {
        let event = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: command ? .command : [],
                            timestamp: 0, windowNumber: presenter.window.windowNumber, context: nil,
                            characters: key, charactersIgnoringModifiers: key, isARepeat: false, keyCode: 0))
        if command {
            #expect(presenter.window.performKeyEquivalent(with: event))
        } else {
            viewport.keyDown(with: event)
        }
    }
    try press("h")
    try press("/")
    try press("]")
    try press("e")
    #expect(!presenter.showsHUD)
    #expect(presenter.splitCompare == .init(isEnabled: true, dividerPosition: 0.51))
    #expect(viewport.metal.pixelFormat == .rgba16Float && viewport.metal.wantsExtendedDynamicRangeContent)
    #expect(viewport.metal.colorspace?.name == CGColorSpace.extendedLinearDisplayP3)
    try press("e")
    try press("c")
    #expect(viewport.metal.pixelFormat == .bgra8Unorm && !viewport.metal.wantsExtendedDynamicRangeContent)
    #expect(viewport.metal.colorspace?.name == CGColorSpace.sRGB)
    for key in ["r", "m", "a"] { try press(key) }
    try press(",", command: true)
    #expect(commands == [.toggleHUD, .toggleSplitCompare, .moveDividerRight, .toggleEDR, .toggleEDR,
                         .cycleColorSpace, .toggleColorRange, .toggleHUDProtection, .toggleAudioMute, .showSettings])
    presenter.windowDidResize(Notification(name: NSWindow.didResizeNotification))
    #expect(UserDefaults.standard.string(forKey: "Vaelis.MainWindowFrame") == before)
}

@MainActor @Test func dividerDragDoesNotMoveWindowAndControlsHideAtIdle() async throws {
    let presenter = try Metal4DisplayPresenter(context: Metal4Context(), showsWindow: false)
    defer { presenter.close() }
    let viewport = try #require(presenter.window.contentView?.subviews.compactMap { $0 as? MetalViewport }.first)
    presenter.window.contentView?.layoutSubtreeIfNeeded()
    presenter.setSplitCompare(.init(isEnabled: true))
    func mouse(_ type: NSEvent.EventType, _ fraction: CGFloat) throws -> NSEvent {
        let point = viewport.convert(CGPoint(x: viewport.bounds.width * fraction, y: viewport.bounds.midY), to: nil)
        return try #require(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [], timestamp: 0,
                            windowNumber: presenter.window.windowNumber, context: nil, eventNumber: 1,
                            clickCount: 1, pressure: 0))
    }
    viewport.mouseDown(with: try mouse(.leftMouseDown, 0.5))
    #expect(!presenter.window.isMovableByWindowBackground)
    viewport.mouseDragged(with: try mouse(.leftMouseDragged, 0.73))
    #expect(abs(presenter.splitCompare.dividerPosition - 0.73) < 0.001)
    viewport.mouseUp(with: try mouse(.leftMouseUp, 0.73))
    #expect(presenter.window.isMovableByWindowBackground)
    let pill = try #require(viewport.subviews.compactMap { $0 as? NSVisualEffectView }.first {
        $0.identifier == NSUserInterfaceItemIdentifier("VaelisControlPill")
    })
    #expect(!pill.isHidden)
    let timeout = ContinuousClock.now + .seconds(4)
    while !pill.isHidden && ContinuousClock.now < timeout { try await Task.sleep(for: .milliseconds(50)) }
    #expect(pill.isHidden)
}

@Test func settingsClampOnDecodeAndMutation() throws {
    let defaults = EDRSettings()
    #expect(defaults.highlightBoost == 2.0 && defaults.gamutVibrance == 0.0)
    let legacy = #"{"isEnabled":true,"highlightBoost":2,"kneeStart":0.7}"#
    #expect(try JSONDecoder().decode(EDRSettings.self, from: Data(legacy.utf8)).gamutVibrance == 0.0)
    let saved = EDRSettings(gamutVibrance: 0.15)
    let encoded = try JSONEncoder().encode(saved)
    #expect(try JSONDecoder().decode(EDRSettings.self, from: encoded).gamutVibrance == 0.15)
    let json = #"{"isEnabled":true,"highlightBoost":5,"kneeStart":-1,"maxHeadroomOverride":0.2,"gamutVibrance":2.0}"#
    var color = try JSONDecoder().decode(EDRSettings.self, from: Data(json.utf8))
    #expect(color.highlightBoost == 4.0 && color.kneeStart == 0 && color.maxHeadroomOverride == 1 && color.gamutVibrance == 0.5)
    color.highlightBoost = 0
    #expect(color.highlightBoost == 1)
    color.gamutVibrance = -1
    #expect(color.gamutVibrance == 0)
    color.gamutVibrance = .nan
    #expect(color.gamutVibrance == 0)
    var split = SplitCompareState(isEnabled: true, dividerPosition: -1)
    #expect(split.dividerPosition == 0.05)
    split.dividerPosition = 1
    #expect(split.dividerPosition == 0.95)
}

@Test func xdrPresetsAdaptToAvailableHeadroom() {
    for headroom: Float in [1.0, 2.0, 3.0, 4.0, 5.0, 6.67] {
        let presets = XDRCalibrationRecommendation.presets(activeHeadroom: headroom)
        let expectedBoosts: [Float]
        switch headroom {
        case 1: expectedBoosts = [1, 1, 1]
        case 2: expectedBoosts = [1.5, 1.8, 1.9]
        default: expectedBoosts = [1.6, 2, 2.5]
        }
        #expect(presets.map(\.highlightBoost) == expectedBoosts)
        #expect(presets.map(\.gamutVibrance) == [0.0, 0.0, 0.12])
    }
}

@Test func native4KSplitAndEDRTo5KUsesOneScaledSurface() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 3840, height: 2160, left: 0xff666666, right: 0xfff2f2f2)
    let settings = DisplayColorSettings(edr: .init(isEnabled: true, maxHeadroomOverride: 2))
    for pass in 1...3 {
        let result = try await renderer.renderOffscreen(frame, width: 5120, height: 2880, originalReference: frame,
                                                        colorSettings: settings, splitCompare: .init(isEnabled: true))
        let measurement = result.measurement
        #expect(measurement.scalerPath == "MTL4FXSpatialScaler(3840x2160->5120x2880)+DisplayComposite")
        let pixels = try await readback(result.frame, xs: [640, 2559, 2560, 4480], context: context, type: SIMD4<Float16>.self)
        #expect(abs(Float(pixels[0].x) - 0.1109) < 0.002)
        #expect(pixels[1].x == 1 && pixels[2].x == 1 && pixels[3].x > 1)
        print(String(format: "4K -> 5K FP16 EDR + split | pass %d | GPU %.3f ms | MetalFX %.3f ms",
                     pass, measurement.gpuMs, measurement.metalFXMs))
    }
    #expect(await renderer.scalerBuildCount == 1)
}

@MainActor @Test func hudGraphTracksRollingWindowAndRendersCleanly() throws {
    let graph = HUDTelemetryGraphView(frame: NSRect(x: 0, y: 0, width: 380, height: 64))
    for idx in 0..<75 {
        let snap = PipelineTelemetrySnapshot(
            captureFPS: 60.0, detectedCadence: .fps60Native, presentationFPS: 119.5 - Double(idx % 5),
            timings: .init(flowMs: 5.5 + Double(idx % 3) * 0.4, warpMs: 0.35, metalFXMs: 1.2, totalMs: 12.0),
            droppedFrames: idx >= 70 ? 1 : 0,
            width: 3840, height: 2160, drawableWidth: 5120, drawableHeight: 2880,
            pixelFormat: .nv12VideoRange420v, colorRange: .videoRange, flowBackend: .coreMLANE(.cpuAndGPU),
            modelVersion: "rife_v426", flowScale: .quarter, scalerPath: "MTL4FXSpatialScaler",
            sourceContentFPS: 59.9, interpolatedFPS: 59.8, targetFPS: 120, queueDepth: 2
        )
        graph.append(snap)
    }
    #expect(graph.samples.count == 60)
    #expect(graph.samples.contains { $0.hadDropDelta })
    let rep = try #require(graph.bitmapImageRepForCachingDisplay(in: graph.bounds))
    graph.cacheDisplay(in: graph.bounds, to: rep)
    #expect(rep.pixelsWide > 0 && rep.pixelsHigh > 0)
}

@Test func xdrHybridKeyLiftsSaturatedNeonAndRespectsHeadroomWithCAS() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    // Pure saturated Rec.709 red (Y=0.2126, peak=1.0) on right; 40% gray on left.
    let frame = try splitFrame(context, width: 64, height: 32, left: 0xff666666, right: 0xffff0000)
    let settings = DisplayColorSettings(
        edr: .init(isEnabled: true, highlightBoost: 3.0, kneeStart: 0.70, maxHeadroomOverride: 3.0, gamutVibrance: 0.25),
        casStrength: 0.25
    )
    let output = try await renderer.renderOffscreen(frame, width: 128, height: 64, colorSettings: settings)
    let pixels = try await readback(output.frame, xs: [20, 100], context: context, type: SIMD4<Float16>.self)
    // Gray midtone remains untouched (< 0.12 linear)
    #expect(abs(Float(pixels[0].x) - 0.1109) < 0.003)
    // Saturated neon red lifts above 1.0 SDR ceiling (hybrid luma+peak key) and stays within [0, 3.0] P3 headroom!
    #expect(pixels[1].x > 1.0 && pixels[1].x <= 3.0)
    #expect(pixels[1].y >= 0 && pixels[1].z >= 0)
    print(String(format: "XDR Neon Red + P3 + CAS | gray=%.4f | red=(%.3f, %.3f, %.3f) | GPU %.3f ms",
                 Float(pixels[0].x), Float(pixels[1].x), Float(pixels[1].y), Float(pixels[1].z), output.measurement.gpuMs))
}

@Test func xdrGamutVibranceLeavesBelowKneeMidtonesUnchangedAndExpandsHighlights() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 64, height: 32, left: 0xffb28566, right: 0xffff5926)
    func sampleRGB(vibrance: Float) async throws -> [SIMD3<Float>] {
        let edr = EDRSettings(isEnabled: true, highlightBoost: 2, kneeStart: 0.70,
                              maxHeadroomOverride: 3, gamutVibrance: vibrance)
        let output = try await renderer.renderOffscreen(frame, width: 64, height: 32, colorSettings: .init(edr: edr))
        let pixels = try await readback(output.frame, xs: [16, 48], context: context, type: SIMD4<Float16>.self)
        return pixels.map { SIMD3(Float($0.x), Float($0.y), Float($0.z)) }
    }
    let reference = try await sampleRGB(vibrance: 0)
    let expanded = try await sampleRGB(vibrance: 0.25)
    #expect(reference[0] == expanded[0])
    let a = reference[1], b = expanded[1]
    #expect(b.max() - b.min() > a.max() - a.min())
    let p3Weights = SIMD3<Float>(0.228975, 0.691739, 0.079287)
    #expect(abs(((b - a) * p3Weights).sum()) < 0.01)
    for rgb in reference + expanded {
        #expect(rgb.min() >= 0 && rgb.max() <= 3)
    }
}

@Test func xdrVibrancePreservesP3LuminanceAtBothGamutLimits() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    // Saturated Rec.709 primaries and secondaries, then D65 gray and peak white.
    let pairs: [(UInt32, UInt32)] = [(0xffff0000, 0xff00ff00), (0xff0000ff, 0xff00ffff),
                                    (0xffff00ff, 0xffffff00), (0xffdddddd, 0xffffffff)]
    let weights = SIMD3<Float>(0.228975, 0.691739, 0.079287)
    for (left, right) in pairs {
        let frame = try splitFrame(context, width: 64, height: 32, left: left, right: right)
        for headroom: Float in [1, 2, 4] {
            func pixels(vibrance: Float) async throws -> [SIMD4<Float16>] {
                let edr = EDRSettings(isEnabled: true, highlightBoost: 4, kneeStart: 0.70,
                                      maxHeadroomOverride: headroom, gamutVibrance: vibrance)
                let output = try await renderer.renderOffscreen(frame, width: 64, height: 32, colorSettings: .init(edr: edr))
                return try await readback(output.frame, xs: [16, 48], context: context, type: SIMD4<Float16>.self)
            }
            let reference = try await pixels(vibrance: 0)
            let expanded = try await pixels(vibrance: 0.5)
            for (i, code) in [left, right].enumerated() {
                let label = "Rec.709 \(String(code, radix: 16)), headroom \(headroom)"
                let a = reference[i], b = expanded[i]
                let rgb = SIMD3(Float(b.x), Float(b.y), Float(b.z))
                let delta = rgb - SIMD3(Float(a.x), Float(a.y), Float(a.z))
                #expect(rgb.min() >= 0 && rgb.max() <= headroom + 1e-3, "\(label)")
                #expect(abs((delta * weights).sum()) < 2e-3, "\(label)")
                if code == 0xffdddddd || code == 0xffffffff { #expect(a == b, "\(label)") }
            }
        }
    }
}

@Test func xdrCalibrationChartLocksSDRWhiteAndLiftsHighlightBoxes() async throws {
    let recs = XDRCalibrationRecommendation.presets(activeHeadroom: 3.0)
    #expect(recs.count == 3)
    #expect(recs[0].highlightBoost < recs[1].highlightBoost && recs[1].highlightBoost < recs[2].highlightBoost)
    #expect(recs[2].highlightBoost <= 3.0)

    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let dummy = try splitFrame(context, width: 64, height: 36, left: 0xff222222, right: 0xff222222)
    let settings = DisplayColorSettings(edr: .init(isEnabled: true, highlightBoost: 2.8, kneeStart: 0.70, maxHeadroomOverride: 3.0, gamutVibrance: 0.15))
    let out = try await renderer.renderOffscreen(dummy, width: 320, height: 180, colorSettings: settings, calibrationPattern: true)
    // Top row y=36 (uv.y=0.20): x=40 is inside SDR 1.0x reference box; x=280 is inside 100% EDR box (outside diamond)
    let rowBuffer = try #require(context.device.makeBuffer(length: 320 * MemoryLayout<SIMD4<Float16>>.stride, options: .storageModeShared))
    guard let queue = context.device.makeMTL4CommandQueue(),
          let alloc = context.device.makeCommandAllocator(),
          let cmd = context.device.makeCommandBuffer() else { throw VaelisError.metal4SetupFailed("readback") }
    let res = try context.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    res.addAllocations([out.frame.textures[0], rowBuffer]); res.commit()
    cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(res)
    let enc = try #require(cmd.makeComputeCommandEncoder())
    enc.copy(sourceTexture: out.frame.textures[0], sourceSlice: 0, sourceLevel: 0,
             sourceOrigin: MTLOrigin(x: 0, y: 36, z: 0), sourceSize: MTLSize(width: 320, height: 1, depth: 1),
             destinationBuffer: rowBuffer, destinationOffset: 0, destinationBytesPerRow: 320 * MemoryLayout<SIMD4<Float16>>.stride, destinationBytesPerImage: 0)
    enc.endEncoding(); cmd.endCommandBuffer()
    try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, any Error>) in
        let opts = MTL4CommitOptions()
        opts.addFeedbackHandler { fb in
            if let err = fb.error { cont.resume(throwing: err) } else { cont.resume() }
        }
        queue.commit([cmd], options: opts)
    }
    let ptr = rowBuffer.contents().bindMemory(to: SIMD4<Float16>.self, capacity: 320)
    let sdrWhite = Float(ptr[40].x)
    let edrPeak = Float(ptr[295].x)
    #expect(abs(sdrWhite - 1.0) < 0.01)
    #expect(edrPeak > 2.0 && edrPeak <= 3.0)
    print(String(format: "XDR Calibration Chart | SDR ref=%.3f | EDR 100%%=%.3f", sdrWhite, edrPeak))
}

@Test func scalerSettingsDecodeOldAndNew() throws {
    let decoder = JSONDecoder()
    #expect(try decoder.decode(DisplayColorSettings.self, from: Data("{}".utf8)).scalerMode == .metalFX)
    let settings = DisplayColorSettings(casStrength: 0.4, scalerMode: .lanczos3AR)
    #expect(try decoder.decode(DisplayColorSettings.self, from: JSONEncoder().encode(settings)) == settings)
}

@Test func lanczosEdgeUsesOnlyLocalColorEnvelope() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    // Non-extreme colors expose negative-lobe excursions even in BGRA8 output.
    let a: UInt32 = 0xff3466c0, b: UInt32 = 0xffa14b80
    let frame = try splitFrame(context, width: 52, height: 31, left: a, right: b)
    let output = try await renderer.renderOffscreen(frame, width: 73, height: 43, colorSettings: .init(scalerMode: .lanczos3AR))
    #expect(output.measurement.scalerPath == "Lanczos3-AR(52x31->73x43)")
    let row = try await sample(output.frame, xs: Array(0..<73), context: context)
    for (x, pixel) in row.enumerated() {
        let sx = (Double(x) + 0.5) * 52/73 - 0.5
        if floor(sx) >= 26 { #expect(pixel == b) }
        if floor(sx) + 1 < 26 { #expect(pixel == a) }
        for shift in [0, 8, 16] {
            let ca = a >> shift & 255, cb = b >> shift & 255, actual = pixel >> shift & 255
            #expect((min(ca, cb)...max(ca, cb)).contains(actual))
            if x == 36 { #expect(abs(Double(actual) - Double(ca + cb)/2) <= 1) }
        }
    }
}

@Test func lanczosRetainsMoreTwoPixelStripeContrastThanBilinear() async throws {
    let context = try Metal4Context(), renderer = try Metal4FXUpscaler(context: context)
    let w = 32, outputWidth = 64
    let frame = try splitFrame(context, width: w, height: 1)
    let levels = (0..<w).map { $0 % 4 < 2 ? 64 : 192 }
    let row = levels.map { UInt32($0) * 0x010101 | 0xff000000 }
    row.withUnsafeBytes {
        frame.textures[0].replace(region: MTLRegionMake2D(0, 0, w, 1), mipmapLevel: 0,
                                  withBytes: $0.baseAddress!, bytesPerRow: w * 4)
    }
    let output = try await renderer.renderOffscreen(frame, width: outputWidth, height: 1,
                                                    colorSettings: .init(scalerMode: .lanczos3AR))
    // RMS contrast over complete stripe periods; exclude border extension.
    let xs = Array(8..<56)
    let pixels = try await sample(output.frame, xs: xs, context: context)
    var lanczosPower = 0.0, bilinearPower = 0.0
    for (x, pixel) in zip(xs, pixels) {
        let sx = (Double(x) + 0.5) / 2 - 0.5
        let i = Int(floor(sx)), t = sx - floor(sx)
        let linear = Double(levels[i]) * (1 - t) + Double(levels[i + 1]) * t
        bilinearPower += pow(linear - 128, 2)
        lanczosPower += pow(Double(pixel & 255) - 128, 2)
    }
    let rmsRatio = sqrt(lanczosPower / bilinearPower)
    print(String(format: "Two-pixel stripe RMS contrast / bilinear: %.4f", rmsRatio))
    // Ideal clamped six-tap reconstruction at these phases gives 1.01386.
    // Allow one 8-bit code of quantization, but reject bilinear (ratio 1).
    #expect(abs(rmsRatio - 1.01386) < 0.005)
}

@Test func sharpenLumaPreservesChromaAndProtectsSkyAndEdges() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let width = 128, height = 9
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
    descriptor.storageMode = .shared
    descriptor.usage = .shaderRead
    let texture = try #require(context.device.makeTexture(descriptor: descriptor))
    let row: [UInt32] = (0..<width).map { x in
        var level: Int
        switch x {
        case 0..<32: level = 84 + x / 3 // 1-code blue sky quantization bands
        case 32..<64: level = x < 48 ? 32 : 180 // hard edge, both sides have headroom
        case 64..<96: level = 105 + [0, 5, 27, 32][x % 4]
        default: level = 100
        }
        let chroma = x >= 96 ? x - 96 : 0
        return 0xff000000 | UInt32(level + chroma) << 16 | UInt32(level + 7) << 8 | UInt32(level + 35 - chroma)
    }
    row.withUnsafeBytes { bytes in
        for y in 0..<height {
            texture.replace(region: MTLRegionMake2D(0, y, width, 1), mipmapLevel: 0,
                            withBytes: bytes.baseAddress!, bytesPerRow: width * 4)
        }
    }
    let input = try CapturedFrame(texture: texture, presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 0)
    for strength: Float in [0, 0.20] {
        let output = try await renderer.renderOffscreen(input, width: width, height: height,
                                                        colorSettings: .init(casStrength: strength))
        let enhanced = try await sample(output.frame, xs: Array(0..<width), context: context)
        if strength == 0 { #expect(enhanced == row); continue }
        #expect(enhanced[1...30] == row[1...30])
        #expect(enhanced[33...62] == row[33...62])
        #expect(enhanced[97...127] == row[97...127])
        // Sample the same 5→27 interior transition on each repeated texture period.
        let contrast = Int(enhanced[66] & 255) - Int(enhanced[65] & 255)
        let gain = Double(contrast) / 22 - 1
        print(String(format: "20%% luma sharpen: local contrast gain %.2f%%", 100 * gain))
        #expect((0.15...0.20).contains(gain))
        for x in 1..<width-1 {
            let deltas = [0, 8, 16].map { Int(enhanced[x] >> $0 & 255) - Int(row[x] >> $0 & 255) }
            #expect(deltas[0] == deltas[1] && deltas[1] == deltas[2])
            let codes = row[(x-1)...(x+1)].map { $0 & 255 }
            if (65...94).contains(x) {
                #expect((codes.min()!...codes.max()!).contains(enhanced[x] & 255))
            }
        }
    }
}

/// Recreate the pre-fusion command on the GPU. No split divider, epsilon CAS
/// or extra submission: only the intermediate texture and composite differ.
private final class StagedLanczosReference {
    let context: Metal4Context
    let scaler: Lanczos3Scaler
    let composite: DisplayComposite
    var staging: (any MTLTexture)?

    init(_ context: Metal4Context) throws {
        self.context = context
        scaler = try Lanczos3Scaler(context: context)
        composite = try DisplayComposite(context: context)
    }

    func render(_ input: CapturedFrame, width: Int, height: Int,
                color: DisplayColorSettings) async throws -> (frame: CapturedFrame, gpuMs: Double) {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: color.pixelFormat, width: width,
                                                              height: height, mipmapped: false)
        desc.storageMode = .private
        desc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        if staging?.width != width || staging?.height != height || staging?.pixelFormat != color.pixelFormat {
            staging = context.device.makeTexture(descriptor: desc)
        }
        let intermediate = try #require(staging)
        let output = try #require(context.device.makeTexture(descriptor: desc))
        let allocator = try #require(context.device.makeCommandAllocator())
        let command = try #require(context.device.makeCommandBuffer())
        let set = try context.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        let pass = try scaler.prepare(input: input.textures[0], output: intermediate, composite: nil, residency: set)
        set.addAllocation(input.textures[0])
        set.addAllocation(intermediate)
        set.addAllocation(output)
        set.addAllocation(composite.parameters)
        set.commit()
        command.beginCommandBuffer(allocator: allocator)
        command.useResidencySet(set)
        try pass.encode(buffer: command)
        try composite.encode(enhanced: intermediate, raw: input, output: output, options: .init(color: color),
                             scalerStages: .dispatch, buffer: command)
        command.endCommandBuffer()
        let ms: Double = try await withCheckedThrowingContinuation { continuation in
            let options = MTL4CommitOptions()
            options.addFeedbackHandler { feedback in
                if let error = feedback.error { continuation.resume(throwing: error) }
                else { continuation.resume(returning: (feedback.gpuEndTime - feedback.gpuStartTime) * 1000) }
            }
            context.commandQueue.commit([command], options: options)
        }
        withExtendedLifetime((allocator, command, set, input, self)) {}
        return (try CapturedFrame(texture: output, presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 0), ms)
    }
}

@Test func lanczosFusedColorMatchesStagedComposite() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let staged = try StagedLanczosReference(context)
    let patches: [UInt32] = [0xff000000, 0xff0d0d0d, 0xff808080, 0xffdaab8f, 0xff00ffff,
                             0xffff0000, 0xff0000ff, 0xffffff00, 0xffffffff]
    let row = patches.flatMap { Array(repeating: $0, count: 16) }
    let frame = try repeatedRowFrame(context, row: row, height: 16)
    let weights = SIMD3<Float>(0.228975, 0.691739, 0.079287)
    var maxError: Float = 0, maxLumaDrift: Float = 0
    for (width, height) in [(192, 21), (96, 11)] {
        let xs = Array(0..<width)
        let path = "Lanczos3-AR(144x16->\(width)x\(height))" + (width < row.count ? "+Minify" : "") + "+FusedComposite"
        for space in [DisplayColorSpace.sRGB, .displayP3] {
            let color = DisplayColorSettings(colorSpace: space, scalerMode: .lanczos3AR)
            let actual = try await renderer.renderOffscreen(frame, width: width, height: height, colorSettings: color)
            let expected = try await staged.render(frame, width: width, height: height, color: color)
            #expect(actual.measurement.scalerPath == path)
            let a = try await sample(actual.frame, xs: xs, context: context)
            let b = try await sample(expected.frame, xs: xs, context: context)
            #expect(a == b)
        }
        for headroom: Float in [1, 2, 4] {
            var baseline = [SIMD3<Float>]()
            for vibrance: Float in [0, 0.5] {
                let edr = EDRSettings(isEnabled: true, highlightBoost: 4, maxHeadroomOverride: headroom, gamutVibrance: vibrance)
                let color = DisplayColorSettings(edr: edr, scalerMode: .lanczos3AR)
                let actual = try await renderer.renderOffscreen(frame, width: width, height: height, colorSettings: color)
                let expected = try await staged.render(frame, width: width, height: height, color: color)
                #expect(actual.measurement.scalerPath == path)
                let a = try await readback(actual.frame, xs: xs, context: context, type: SIMD4<Float16>.self)
                let b = try await readback(expected.frame, xs: xs, context: context, type: SIMD4<Float16>.self)
                for x in xs {
                    let rgb = SIMD3(Float(a[x].x), Float(a[x].y), Float(a[x].z))
                    #expect(a[x].w == 1 && rgb.min() >= 0 && rgb.max() <= headroom)
                    for channel in 0..<4 {
                        let delta = abs(Float(a[x][channel]) - Float(b[x][channel]))
                        #expect(delta.isFinite)
                        maxError = max(maxError, delta)
                    }
                    if vibrance == 0 { baseline.append(rgb) }
                    else {
                        let drift = abs(((rgb - baseline[x]) * weights).sum())
                        // Two independently rounded FP16 colors. Above 2.0 a single
                        // channel's ULP already exceeds 1e-3. Bound Y by the actual
                        // half-ULPs, plus FP32 math and rounded P3 coefficients.
                        var rounding: Float = 0
                        for c in 0..<3 {
                            rounding += weights[c] * 0.5 * (Float(a[x][c].ulp) + Float(Float16(baseline[x][c]).ulp))
                        }
                        #expect(drift <= rounding + 5e-6)
                        maxLumaDrift = max(maxLumaDrift, drift)
                    }
                }
            }
        }
    }
    print("Lanczos3-AR fused vs staged EDR max error \(maxError); FP16 P3 vibrance max |ΔY| \(maxLumaDrift)")
    #expect(maxError < 1e-3)
}

@Test func lanczosRequiresStagingForNonPointwiseOptions() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let input = try splitFrame(context, width: 64, height: 32)
    for (sharpen, split, chart) in [(true, false, false), (false, true, false), (false, false, true)] {
        let color = DisplayColorSettings(edr: .init(isEnabled: true), casStrength: sharpen ? 0.2 : 0, scalerMode: .lanczos3AR)
        let output = try await renderer.renderOffscreen(input, width: 96, height: 48, colorSettings: color,
                                                        splitCompare: .init(isEnabled: split), calibrationPattern: chart)
        #expect(output.measurement.scalerPath == "Lanczos3-AR(64x32->96x48)+DisplayComposite")
    }
}

@Test func benchmarkLanczosFusedEDR4KFP16To5KFP16() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let staged = try StagedLanczosReference(context)
    let input = try textured4KFrame(context)
    let color = DisplayColorSettings(edr: .init(isEnabled: true, maxHeadroomOverride: 2),
                                     casStrength: 0, scalerMode: .lanczos3AR)
    var before = [Double](), after = [Double]()
    // Alternate order across pairs to limit bias from GPU frequency changes.
    for i in 0..<26 {
        for fused in [i.isMultiple(of: 2), !i.isMultiple(of: 2)] {
            if fused {
                let result = try await renderer.renderOffscreen(input, width: 5120, height: 2880, colorSettings: color)
                #expect(result.measurement.scalerPath == "Lanczos3-AR(3840x2160->5120x2880)+FusedComposite")
                if i >= 5 { after.append(result.measurement.gpuMs) }
            } else {
                let result = try await staged.render(input, width: 5120, height: 2880, color: color)
                if i >= 5 { before.append(result.gpuMs) }
            }
        }
    }
    #expect((before + after).allSatisfy { $0.isFinite && $0 > 0 })
    let a = before.sorted()[10], b = after.sorted()[10]
    print(String(format: "%@ Lanczos3-AR FP16 4K→5K EDR CAS=0 (21 warm pairs) GPU p50 staged %.4f ms fused %.4f ms (%.2fx)",
                 context.device.name, a, b, a / b))
}

private func textured4KFrame(_ context: Metal4Context) throws -> CapturedFrame {
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 3840, height: 2160, mipmapped: false)
    desc.usage = .shaderRead
    desc.storageMode = .shared
    let texture = try #require(context.device.makeTexture(descriptor: desc))
    // Seed textured rows so the timing is not a zero-page/solid-color workload.
    var seed: UInt32 = 7511
    var rows = [SIMD4<Float16>]()
    for _ in 0..<(3840*32) {
        seed = seed &* 1664525 &+ 1013904223
        rows.append(SIMD4(Float16(seed & 255) / 255, Float16(seed >> 8 & 255) / 255,
                          Float16(seed >> 16 & 255) / 255, 1))
    }
    rows.withUnsafeBytes { pixels in
        for y in 0..<2160 {
            texture.replace(region: MTLRegionMake2D(0, y, 3840, 1), mipmapLevel: 0,
                            withBytes: pixels.baseAddress! + (y % 32) * 3840 * 8, bytesPerRow: 3840 * 8)
        }
    }
    return try CapturedFrame(texture: texture, presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 0)
}

@Test func benchmarkLanczos4KFP16To5KFP16() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let input = try textured4KFrame(context)
    for mode in DisplayScalerMode.allCases {
        let options = DisplayColorSettings(edr: .init(isEnabled: true, maxHeadroomOverride: 2),
                                           casStrength: 0.2, scalerMode: mode)
        let path = mode == .metalFX ? "MTL4FXSpatialScaler" : "Lanczos3-AR"
        var scaler = [Double](), total = [Double]()
        for i in 0..<15 {
            let result = try await renderer.renderOffscreen(input, width: 5120, height: 2880, colorSettings: options)
            #expect(result.measurement.scalerPath == "\(path)(3840x2160->5120x2880)+DisplayComposite")
            #expect(result.measurement.gpuMs > 0 && result.measurement.metalFXMs > 0)
            if i >= 4 { scaler.append(result.measurement.metalFXMs); total.append(result.measurement.gpuMs) }
        }
        print(String(format: "%@ FP16 4K→5K (11 warm samples) %@ GPU p50 %.3f ms max %.3f ms; including EDR + luma sharpen p50 %.3f ms",
                     context.device.name, path, scaler.sorted()[5], scaler.max()!, total.sorted()[5]))
    }
}

private func lanczosReference(_ position: Double, ratio: Double, _ at: (Int) -> Double) -> Double {
    let scale = ratio > 1.01 ? ratio : 1
    let radius = Int(ceil(3 * scale)), inner = Int(ceil(2 * scale))
    let i = Int(floor(position)), phase = position - floor(position)
    func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(.pi * x) / (.pi * x) }
    var sum = 0.0, normalization = 0.0
    for tap in (1-radius)...radius {
        let x = (Double(tap) - phase) / scale
        guard abs(x) < 3 else { continue }
        let weight = sinc(x) * sinc(x / 3)
        sum += weight * at(i + tap)
        normalization += weight
    }
    let envelope = ((1-inner)...inner).map { at(i + $0) }
    return min(envelope.max()!, max(envelope.min()!, sum / normalization))
}

@Test func lanczosMinificationRejectsNyquistStripes() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    // 3:2 exposes foldover; exact 2:1 would cancel alternating stripes
    // even with the old six taps because all sample centers are half-pixels.
    let row: [UInt32] = (0..<3840).map { $0.isMultiple(of: 2) ? 0xff000000 : 0xffffffff }
    let input = try repeatedRowFrame(context, row: row, height: 2160)
    let result = try await renderer.renderOffscreen(input, width: 2560, height: 1440,
                                                    colorSettings: .init(scalerMode: .lanczos3AR))
    #expect(result.measurement.scalerPath == "Lanczos3-AR(3840x2160->2560x1440)+Minify")
    let xs = Array(1024..<1280)
    let pixels = try await sample(result.frame, xs: xs, context: context)
    var fixedPower = 0.0, filteredPower = 0.0
    for (x, pixel) in zip(xs, pixels) {
        let sx = (Double(x) + 0.5) * 1.5 - 0.5
        let fixed = lanczosReference(sx, ratio: 1) { Double(row[$0] & 255) }
        fixedPower += pow(fixed - 127.5, 2)
        filteredPower += pow(Double(pixel & 255) - 127.5, 2)
    }
    let ratio = sqrt(filteredPower / fixedPower)
    print(String(format: "Lanczos3-AR 4K→1440p 1px stripes: low-pass / fixed alias RMS %.5f", ratio))
    #expect(ratio < 0.05)
}

@Test func lanczosMatchesDoublePrecisionReferenceAcrossTileEdges() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let w = 29, h = 23
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
    desc.storageMode = .shared
    desc.usage = .shaderRead
    let texture = try #require(context.device.makeTexture(descriptor: desc))
    func input(_ x: Int, _ y: Int) -> UInt32 {
        let i = min(w - 1, max(0, x)), j = min(h - 1, max(0, y))
        let b = (5*i + 7*j) % 142 + 40, g = (i*i + 3*j*j) % 127 + 54, r = (i + j) % 8 < 4 ? 45 : 185
        return 0xff000000 | UInt32(r << 16 | g << 8 | b)
    }
    for y in 0..<h {
        let row = (0..<w).map { input($0, y) }
        row.withUnsafeBytes { bytes in
            texture.replace(region: MTLRegionMake2D(0, y, w, 1), mipmapLevel: 0,
                            withBytes: bytes.baseAddress!, bytesPerRow: w * 4)
        }
    }
    let frame = try CapturedFrame(texture: texture, presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 0)
    for (width,height) in [(43,35), (11,7), (15,31), (39,9), (5,4)] {
        let output = try await renderer.renderOffscreen(frame, width: width, height: height,
                                                        colorSettings: .init(scalerMode: .lanczos3AR))
        for y in Set([0, height/3, height/2, height-1]) {
            let sy = (Double(y) + 0.5) * Double(h)/Double(height) - 0.5
            let pixels = try await readback(output.frame, xs: Array(0..<width), context: context, type: UInt32.self, y: y)
            for (x,pixel) in pixels.enumerated() {
                let sx = (Double(x) + 0.5) * Double(w)/Double(width) - 0.5
                for shift in [0, 8, 16] {
                    let reference = lanczosReference(sy, ratio: Double(h)/Double(height)) { j in
                        lanczosReference(sx, ratio: Double(w)/Double(width)) { i in Double(input(i,j) >> shift & 255) }
                    }
                    #expect(abs(Double(pixel >> shift & 255) - reference) < 1.1)
                }
            }
        }
    }
}

@Test func modeChangesReuseMetalFXInstancesAcrossSDRAndEDR() async throws {
    let context = try Metal4Context(), frame = try splitFrame(context, width: 32, height: 24)
    let renderer = try Metal4FXUpscaler(context: context)
    for _ in 0..<2 {
        for mode in DisplayScalerMode.allCases {
            for edr in [false, true] {
                let settings = DisplayColorSettings(edr: .init(isEnabled: edr), scalerMode: mode)
                _ = try await renderer.renderOffscreen(frame, width: 64, height: 48, colorSettings: settings)
            }
        }
    }
    #expect(await renderer.scalerBuildCount == 2)
}

@Test func sharpenUsesDiagonalLumaWithoutChangingChroma() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 3, height: 3, mipmapped: false)
    desc.storageMode = .shared
    desc.usage = .shaderRead
    let texture = try #require(context.device.makeTexture(descriptor: desc))
    let center: UInt32 = 0xff687490, dark = center - 0x202020, light = center + 0x202020
    let pixels = [light, center, dark, center, center, center, dark, center, dark]
    pixels.withUnsafeBytes { bytes in
        texture.replace(region: MTLRegionMake2D(0, 0, 3, 3), mipmapLevel: 0, withBytes: bytes.baseAddress!, bytesPerRow: 12)
    }
    let input = try CapturedFrame(texture: texture, presentationTimeNs: 0, captureHostTimeNs: 0, frameIndex: 0)
    let output = try await renderer.renderOffscreen(input, width: 3, height: 3, colorSettings: .init(casStrength: 0.6))
    let pixel = try await sample(output.frame, xs: [1], context: context)[0]
    let delta = (pixel & 255) - (center & 255)
    #expect(delta > 0 && delta < 32)
    #expect(pixel == center + 0x010101 * delta)
}

@MainActor @Test func pacerDiscardsPreTransitionPairAndResumesOnRealDrawables() async throws {
    let context = try Metal4Context(), renderer = try DisplayRenderSlot(context: context)
    let layer = CAMetalLayer()
    layer.device = context.device
    layer.framebufferOnly = false
    layer.drawableSize = CGSize(width: 96, height: 64)
    // Keep the pair fresh even if the first real drawable is delayed by parallel GPU tests.
    var now = 1.0
    let pacer = DisplayLinkPacer(layer: layer, renderer: renderer, rate: .hz120, queueClock: { now })
    defer { pacer.stop() }
    pacer.compositeOptions = { .init(color: .init(scalerMode: .lanczos3AR)) }
    let frame = try splitFrame(context, width: 48, height: 32)
    let snapshot = PipelineTelemetrySnapshot(captureFPS: 60, detectedCadence: .fps60Native, presentationFPS: 0,
        timings: .init(flowMs: 0, warpMs: 0, metalFXMs: 0, totalMs: 0), droppedFrames: 7,
        width: frame.width, height: frame.height, drawableWidth: 0, drawableHeight: 0, pixelFormat: frame.pixelFormat,
        colorRange: frame.colorRange, flowBackend: .identitySynthetic, modelVersion: "test", flowScale: .quarter,
        scalerPath: "pending", targetFPS: 120)
    var results = [PipelineTelemetrySnapshot]()
    var failure: (any Error)?
    pacer.didFail = { failure = $0 }
    pacer.didRender = { results.append($0); now += 0.008 }
    try pacer.enqueue(frame, midpoint: frame, telemetry: snapshot)
    pacer.setVisible(false)
    #expect(pacer.counters.pendingDiscarded == 0)
    try pacer.enqueue(frame, midpoint: frame, telemetry: snapshot)
    pacer.setVisible(true)
    try pacer.enqueue(frame, midpoint: frame, telemetry: snapshot)
    pacer.setRate(.hz60)
    pacer.setRate(.hz120)
    #expect(pacer.counters.deferredSubmissions == 0)
    try pacer.enqueue(frame, midpoint: frame, telemetry: snapshot)
    now += 0.004
    let deadline = ContinuousClock.now + .seconds(4)
    while results.count < 2 && failure == nil && ContinuousClock.now < deadline {
        try await Task.sleep(for: .milliseconds(10))
    }
    if let failure { throw failure }
    #expect(results.count == 2)
    #expect(abs(pacer.latestQueueAgeMs - 12) < 0.001 && pacer.counters.expiredFrames == 0)
    // Telemetry observes the queue after the completed render releases its slot.
    #expect(results.map(\.queueDepth) == [1, 0])
    #expect(results.allSatisfy { $0.droppedFrames >= 7 && $0.scalerPath == "Lanczos3-AR(48x32->96x64)" })
    #expect(pacer.counters.pendingDiscarded == 0)

    try pacer.enqueue(frame, generated: [frame, frame, frame], telemetry: snapshot)
    now += 0.080
    let recoveryDeadline = ContinuousClock.now + .seconds(4)
    while results.count < 3 && failure == nil && ContinuousClock.now < recoveryDeadline {
        try await Task.sleep(for: .milliseconds(10))
    }
    if let failure { throw failure }
    #expect(results.count == 3 && results.last?.queueDepth == 0)
    #expect(pacer.counters.expiredFrames == 3 && pacer.counters.pendingDiscarded == 0)
    #expect(pacer.droppedFrames == 3 + pacer.counters.notPresented)
    #expect((results.last?.droppedFrames ?? 0) >= 10)
    #expect(abs(pacer.latestQueueAgeMs - 80) < 0.001)
}

@Test func groupAtomicPacingHandles3xAnd4xWithoutHalfGroupTearing() {
    var slots = PresentationSlots<Int>()
    slots.enqueueGroup(generated: [1, 2], original: 3)
    slots.enqueueGroup(generated: [4, 5, 6], original: 7)
    #expect(slots.begin() == 1)
    slots.enqueueGroup(generated: [8, 9, 10], original: 11)
    #expect(slots.droppedFrames == 2 && slots.depth == 9)
    slots.finish()
    for expected in 4...11 {
        #expect(slots.begin() == expected)
        slots.finish()
    }
    slots.enqueueGroup(generated: [12, 13, 14], original: 15)
    slots.enqueueGroup(generated: [16, 17], original: 18)
    slots.enqueuePair(midpoint: 19, original: 20)
    #expect(slots.droppedFrames == 9)
    for expected in 19...20 {
        #expect(slots.begin() == expected)
        slots.finish()
    }
    #expect(slots.depth == 0)
}

@Test(arguments: [2, 3, 4]) func queueHoldsTwoCompleteGroups(size: Int) {
    var slots = PresentationSlots<Int>()
    for start in stride(from: 0, to: 3 * size, by: size) {
        slots.enqueueGroup(generated: Array(start..<(start + size - 1)), original: start + size - 1)
    }
    #expect(slots.depth == 2 * size && slots.droppedFrames == UInt64(size))
    for expected in size..<(3 * size) {
        #expect(slots.begin() == expected)
        slots.finish()
    }
}

@Test func adaptiveSyncFrameRateRangeMatchesXDRWindow() throws {
    for target in [DisplayRate.hz60, .hz120] {
        let hz = Float(target.rawValue)
        let fixed = DisplayLinkPacer.frameRateRange(target: target, mode: .fixed)
        #expect(fixed.minimum == hz && fixed.maximum == hz && fixed.preferred == hz)
        let range = DisplayLinkPacer.frameRateRange(target: target, mode: .adaptiveSync)
        #expect(range.minimum == 48 && range.maximum == hz && range.preferred == hz)
    }
    #expect(DisplayColorSettings().pacingMode == .fixed)
    #expect(try JSONDecoder().decode(DisplayColorSettings.self, from: Data("{}".utf8)).pacingMode == .fixed)
    let adaptive = DisplayColorSettings(pacingMode: .adaptiveSync)
    #expect(try JSONDecoder().decode(DisplayColorSettings.self, from: JSONEncoder().encode(adaptive)) == adaptive)
}

@Test func hudMaskCoordinateRoundTripClampsCleanly() {
    let bounds = CGRect(x: 20, y: 12, width: 400, height: 200)
    let input = CGRect(x: 70, y: 162, width: 100, height: 25)
    let mask = MetalViewport.normalizedRect(from: input, in: bounds)
    #expect(mask == HUDMaskRect(x: 0.125, y: 0.125, width: 0.25, height: 0.125))
    #expect(MetalViewport.viewRect(from: mask, in: bounds) == input)
    let clipped = MetalViewport.normalizedRect(from: CGRect(x: -80, y: 162, width: 200, height: 100), in: bounds)
    #expect(clipped == .init(x: 0, y: 0, width: 0.25, height: 0.25))
}

@MainActor @Test func confirmedDrawableFreezesSnapshotAndReportsOnlyOriginalLatency() async throws {
    let context = try Metal4Context()
    let presenter = try Metal4DisplayPresenter(context: context, showsWindow: false)
    defer { presenter.close() }
    let source = try splitFrame(context, width: 96, height: 64, left: 0xffffffff, right: 0xff000000)
    let frame = try CapturedFrame(texture: source.textures[0], presentationTimeNs: 0,
                                  captureHostTimeNs: 10_000_000_000, frameIndex: 1)
    presenter.colorSettings = .init(colorSpace: .displayP3)
    let state = SnapshotState(frame: frame, reference: source, options: presenter.pacer.compositeOptions(),
                              width: 96, height: 64)
    var ages = [Double]()
    presenter.onConfirmedPresentationLatency = { ages.append($0) }
    // Drive the actual presentation callback without relying on WindowServer visibility.
    presenter.pacer.didPresent(state, isGenerated: false, at: 0)
    presenter.pacer.didPresent(state, isGenerated: false, at: 9)
    presenter.pacer.didPresent(state, isGenerated: true, at: 10.010)
    #expect(ages.isEmpty && presenter.latestConfirmedPresentationLatencyMs == nil)
    presenter.pacer.didPresent(state, isGenerated: false, at: 10.025)
    presenter.pacer.didPresent(state, isGenerated: false, at: 10.020)
    presenter.pacer.didPresent(state, isGenerated: false, at: 15)
    #expect(ages.count == 1 && abs(ages[0] - 25) < 0.001)
    #expect(presenter.latestConfirmedPresentationLatencyMs == ages.first)
    #expect(presenter.pacingCounters.notPresented == 1)

    presenter.colorSettings = .init(edr: .init(isEnabled: true, maxHeadroomOverride: 2))
    presenter.window.setContentSize(CGSize(width: 640, height: 360))
    let url = URL(filePath: "/tmp/vaelis-confirmed-\(UUID().uuidString).png")
    defer { try? FileManager.default.removeItem(at: url) }
    // Concurrent requests must take turns on the device's single offscreen GPU slot.
    async let first = presenter.captureSnapshot(to: url)
    async let second = presenter.captureSnapshot(to: url)
    let (result, repeatResult) = try await (first, second)
    #expect(!result.isHDRPQ && !repeatResult.isHDRPQ && presenter.pacer.snapshotState?.reference === source)
    try await verifySnapshot(result, expected: CGSize(width: 96, height: 64), hdr: false)
}

@MainActor @Test func displaySnapshotWritesValidSDRAndHDRPQPNGs() async throws {
    let context = try Metal4Context()
    let presenter = try Metal4DisplayPresenter(context: context, contentSize: CGSize(width: 320, height: 180),
                                               showsWindow: false)
    defer { presenter.close() }
    let scale = presenter.window.backingScaleFactor
    presenter.window.setContentSize(CGSize(width: 5120 / scale, height: 2880 / scale))
    let frame = try await Task.detached {
        try splitFrame(context, width: 3840, height: 2160, left: 0xffffffff, right: 0xff000000)
    }.value
    let telemetry = PipelineTelemetrySnapshot(captureFPS: 60, detectedCadence: .fps60Native, presentationFPS: 0,
        timings: .init(flowMs: 0, warpMs: 0, metalFXMs: 0, totalMs: 0), droppedFrames: 0,
        width: frame.width, height: frame.height, drawableWidth: 0, drawableHeight: 0, pixelFormat: frame.pixelFormat,
        colorRange: frame.colorRange, flowBackend: .passthrough, modelVersion: "", flowScale: .quarter, scalerPath: "")
    try await presenter.present(frame, telemetry: telemetry)
    presenter.window.contentView?.layoutSubtreeIfNeeded()
    let viewport = try #require(presenter.window.contentView?.subviews.compactMap { $0 as? MetalViewport }.first)
    let expected = DrawableSizing.pixels(bounds: viewport.bounds.size, backingScaleFactor: presenter.window.backingScaleFactor)
    #expect(expected == CGSize(width: 5120, height: 2880))
    let url = URL(filePath: "/tmp/vaelis-snap-test-\(UUID().uuidString).png")
    defer { try? FileManager.default.removeItem(at: url) }
    for hdr in [false, true] {
        presenter.colorSettings = .init(colorSpace: .displayP3, edr: .init(isEnabled: hdr, maxHeadroomOverride: 2))
        let result = try await presenter.captureSnapshot(to: url)
        #expect(result.url == url && result.isHDRPQ == hdr)
        try await verifySnapshot(result, expected: expected, hdr: hdr)
    }
}

@concurrent private func verifySnapshot(_ result: DisplaySnapshotResult, expected: CGSize, hdr: Bool) async throws {
    let source = try #require(CGImageSourceCreateWithURL(result.url as CFURL, nil))
    let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
    #expect(image.width == result.width && image.width == Int(expected.width))
    #expect(image.height == result.height && image.height == Int(expected.height))
    let bitmap = NSBitmapImageRep(cgImage: image)
    var channels = Array(repeating: 0, count: bitmap.samplesPerPixel)
    bitmap.getPixel(&channels, atX: image.width / 4, y: image.height / 2)
    // White is boosted to 2x in EDR: ST 2084 at 800 nits is code 744.
    let white = hdr ? 744 << 6 : 255
    #expect(channels.prefix(3).allSatisfy { $0 == white })
    bitmap.getPixel(&channels, atX: 3 * image.width / 4, y: image.height / 2)
    #expect(channels.prefix(3).allSatisfy { $0 == 0 })
    #expect(image.bitsPerComponent == (hdr ? 16 : 8))
    #expect(image.colorSpace?.name == (hdr ? CGColorSpace.displayP3_PQ : CGColorSpace.displayP3))
}

@MainActor @Test func maskEditorCommitsDrawMoveAndDeletion() throws {
    let presenter = try Metal4DisplayPresenter(context: Metal4Context(), showsWindow: false)
    defer { presenter.close() }
    let viewport = try #require(presenter.window.contentView?.subviews.compactMap { $0 as? MetalViewport }.first)
    let overlay = try #require(viewport.subviews.compactMap { $0 as? HUDMaskOverlay }.first)
    presenter.window.contentView?.layoutSubtreeIfNeeded()
    var commits = [[HUDMaskRect]]()
    presenter.onHUDMasksChanged = { commits.append($0) }
    presenter.perform(.toggleHUDMaskEditor)
    #expect(!overlay.isHidden)
    func mouse(_ type: NSEvent.EventType, _ x: CGFloat, _ y: CGFloat) throws -> NSEvent {
        let point = overlay.convert(CGPoint(x: overlay.bounds.width * x, y: overlay.bounds.height * y), to: nil)
        return try #require(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [], timestamp: 0,
                              windowNumber: presenter.window.windowNumber, context: nil, eventNumber: 1,
                              clickCount: 1, pressure: 0))
    }
    func drag(_ x: CGFloat, _ y: CGFloat, toX: CGFloat, toY: CGFloat) throws {
        let before = commits.count
        overlay.mouseDown(with: try mouse(.leftMouseDown, x, y))
        overlay.mouseDragged(with: try mouse(.leftMouseDragged, toX, toY))
        #expect(commits.count == before)
        overlay.mouseUp(with: try mouse(.leftMouseUp, toX, toY))
    }
    try drag(0.25, 0.25, toX: 0.5, toY: 0.5)
    #expect(commits == [[.init(x: 0.25, y: 0.5, width: 0.25, height: 0.25)]])
    try drag(0.375, 0.375, toX: -0.25, toY: 1.25)
    #expect(commits.last == [.init(x: 0, y: 0, width: 0.25, height: 0.25)])
    func press(_ code: UInt16, _ key: String) throws {
        let event = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0,
                                windowNumber: presenter.window.windowNumber, context: nil, characters: key,
                                charactersIgnoringModifiers: key, isARepeat: false, keyCode: code))
        viewport.keyDown(with: event)
    }
    try press(51, "\u{7f}")
    #expect(commits.count == 3 && presenter.hudMaskRects.isEmpty)
    try drag(0.25, 0.25, toX: 0.251, toY: 0.251)
    #expect(commits.count == 3)
    try drag(0.25, 0.25, toX: 0.5, toY: 0.5)
    overlay.mouseDown(with: try mouse(.leftMouseDown, 0.499, 0.499))
    #expect(commits.count == 5 && presenter.hudMaskRects.isEmpty)
    try press(53, "\u{1b}")
    #expect(overlay.isHidden && !presenter.isEditingHUDMasks)
}

@Test func screenProfileEDRFallbackAndPolicies() throws {
    let xdr = DisplayScreenProfile(displayID: 1, localizedName: "Studio Display XDR",
                                   potentialEDRHeadroom: 4.0, activeEDRHeadroom: 2.5,
                                   maxFramesPerSecond: 120, hasScreen: true)
    let sidecar = DisplayScreenProfile(displayID: 2, localizedName: "Sidecar iPad",
                                       potentialEDRHeadroom: 1.0, activeEDRHeadroom: 1.0,
                                       maxFramesPerSecond: 60, hasScreen: true)
    let headless = DisplayScreenProfile(hasScreen: false)

    var edr = EDRSettings(isEnabled: true, highlightBoost: 2.0, policy: .auto)
    #expect(xdr.resolvedEDREnabled(for: edr) && xdr.resolvedEDRHeadroom(for: edr) == 2.5)
    #expect(!sidecar.resolvedEDREnabled(for: edr) && sidecar.resolvedEDRHeadroom(for: edr) == 1.0)
    #expect(headless.resolvedEDREnabled(for: edr))

    edr.policy = .forceSDR
    #expect(!xdr.resolvedEDREnabled(for: edr))
    edr.policy = .forceEDR
    #expect(sidecar.resolvedEDREnabled(for: edr))
    edr.policy = .auto
    edr.maxHeadroomOverride = 1.8
    #expect(sidecar.resolvedEDREnabled(for: edr) && sidecar.resolvedEDRHeadroom(for: edr) == 1.8)

    // Backwards-compatible decoding when legacy JSON omits `policy` and `scaleMode`.
    let legacyColor = #"{"colorSpace":"displayP3","edr":{"isEnabled":true,"highlightBoost":2,"kneeStart":0.7}}"#
    let decoded = try JSONDecoder().decode(DisplayColorSettings.self, from: Data(legacyColor.utf8))
    #expect(decoded.edr.policy == .auto && decoded.scaleMode == .fit && decoded.colorSpace == .displayP3)
}

@Test func aspectPreservingContentRectAndWindowFitOnNon16x9Displays() {
    let aspect = CGSize(width: 16, height: 9)
    // iPad 4:3 (1024 x 768)
    let ipad = CGRect(x: 0, y: 0, width: 1024, height: 768)
    let ipadFit = DisplayScreenProfile.fittedContentRect(in: ipad, aspectRatio: aspect, mode: .fit)
    #expect(abs(ipadFit.width - 1024) < 0.01 && abs(ipadFit.height - 576) < 0.01 && abs(ipadFit.minY - 96) < 0.01)
    let ipadFill = DisplayScreenProfile.fittedContentRect(in: ipad, aspectRatio: aspect, mode: .fill)
    #expect(abs(ipadFill.height - 768) < 0.01 && abs(ipadFill.width - 768 * 16 / 9) < 0.01)

    // Ultrawide 21:9 (2560 x 1080)
    let wide = CGRect(x: 0, y: 0, width: 2560, height: 1080)
    let wideFit = DisplayScreenProfile.fittedContentRect(in: wide, aspectRatio: aspect, mode: .fit)
    #expect(abs(wideFit.width - 1920) < 0.01 && abs(wideFit.height - 1080) < 0.01 && abs(wideFit.minX - 320) < 0.01)

    // Moving a 2560x1440 Studio Display window onto a 1194x804 Sidecar iPad shrinks proportionally.
    let bigWindow = CGRect(x: 0, y: 0, width: 2560, height: 1440)
    let ipadVisible = CGRect(x: 2560, y: 0, width: 1194, height: 804)
    let fitted = DisplayScreenProfile.fittedWindowFrame(current: bigWindow, visibleFrame: ipadVisible, aspectRatio: aspect)
    #expect(fitted != nil)
    if let fitted {
        #expect(fitted.width <= ipadVisible.width && fitted.height <= ipadVisible.height)
        #expect(abs(fitted.width / fitted.height - 16.0 / 9.0) < 0.02)
        #expect(fitted.minX >= ipadVisible.minX && fitted.maxX <= ipadVisible.maxX)
    }

    // A window that already fits with exact 16:9 aspect is left untouched.
    let smallWindow = CGRect(x: 2600, y: 50, width: 960, height: 540)
    #expect(DisplayScreenProfile.fittedWindowFrame(current: smallWindow, visibleFrame: ipadVisible, aspectRatio: aspect) == nil)
}

@MainActor @Test func presenterReconfiguresLayerOnCrossDisplayEDRAndFullscreen() throws {
    let presenter = try Metal4DisplayPresenter(context: Metal4Context(), showsWindow: false)
    defer { presenter.close() }
    let viewport = try #require(presenter.window.contentView?.subviews.compactMap { $0 as? MetalViewport }.first)
    var profileEvents = [DisplayScreenProfile]()
    presenter.onScreenProfileChanged = { profileEvents.append($0) }

    presenter.colorSettings = DisplayColorSettings(colorSpace: .rec709, edr: EDRSettings(isEnabled: true))
    let sidecar = DisplayScreenProfile(displayID: 42, localizedName: "iPad Sidecar",
                                       backingScaleFactor: 2, frame: CGRect(x: 0, y: 0, width: 1194, height: 834),
                                       visibleFrame: CGRect(x: 0, y: 0, width: 1194, height: 804),
                                       potentialEDRHeadroom: 1.0, activeEDRHeadroom: 1.0,
                                       maxFramesPerSecond: 60, hasScreen: true)
    presenter.screenProfileOverride = sidecar
    #expect(presenter.isEDRFallbackToSDR)
    #expect(!presenter.effectiveEDREnabled)
    #expect(presenter.screenMaxFPS == 60)
    #expect(viewport.metal.pixelFormat == .bgra8Unorm)
    #expect(!viewport.metal.wantsExtendedDynamicRangeContent)
    #expect(viewport.metal.colorspace?.name == CGColorSpace.itur_709)
    #expect(profileEvents.last == sidecar)

    let xdr = DisplayScreenProfile(displayID: 1, localizedName: "Studio Display XDR",
                                   backingScaleFactor: 2, frame: CGRect(x: 0, y: 0, width: 2560, height: 1440),
                                   visibleFrame: CGRect(x: 0, y: 0, width: 2560, height: 1415),
                                   potentialEDRHeadroom: 4.0, activeEDRHeadroom: 2.4,
                                   maxFramesPerSecond: 120, hasScreen: true)
    presenter.screenProfileOverride = xdr
    #expect(!presenter.isEDRFallbackToSDR)
    #expect(presenter.effectiveEDREnabled)
    #expect(viewport.metal.pixelFormat == .rgba16Float)
    #expect(viewport.metal.wantsExtendedDynamicRangeContent)
    #expect(viewport.metal.colorspace?.name == CGColorSpace.extendedLinearDisplayP3)

    // Fullscreen unlocks NSWindow.contentAspectRatio via contentResizeIncrements=(1, 1), then restores it on exit.
    presenter.windowWillEnterFullScreen(Notification(name: NSWindow.willEnterFullScreenNotification))
    #expect(presenter.window.contentAspectRatio == .zero)
    #expect(presenter.window.resizeIncrements == NSSize(width: 1, height: 1))
    presenter.windowDidExitFullScreen(Notification(name: NSWindow.didExitFullScreenNotification))
    #expect(presenter.window.contentAspectRatio == CGSize(width: 16, height: 9))
}

@Test func metalFXHeavyDownscaleRoutesToAntiAliasedLanczosMinify() async throws {
    let context = try Metal4Context()
    let renderer = try Metal4FXUpscaler(context: context)
    let frame = try splitFrame(context, width: 1280, height: 720)
    let output = try await renderer.renderOffscreen(frame, width: 384, height: 216,
                                                    colorSettings: DisplayColorSettings(scalerMode: .metalFX))
    #expect(output.measurement.scalerPath == "Lanczos3-AR(1280x720->384x216)+Minify+AutoDownscale")
    #expect(try await sample(output.frame, xs: [32, 352], context: context) == [0xff00ff00, 0xffff0000])
}

@MainActor @Test func virtualDisplayZeroPresentedTimeMeasuresFPSWithoutFalseDrops() throws {
    let context = try Metal4Context()
    let renderer = try DisplayRenderSlot(context: context)
    let layer = CAMetalLayer()
    layer.device = context.device
    var clock: CFTimeInterval = 100.0
    let pacer = DisplayLinkPacer(layer: layer, renderer: renderer, rate: .hz60, queueClock: { clock })
    defer { pacer.stop() }
    let source = try splitFrame(context, width: 64, height: 36)
    let frame = try CapturedFrame(texture: source.textures[0], presentationTimeNs: 0,
                                  captureHostTimeNs: 99_990_000_000, frameIndex: 1)
    let state = SnapshotState(frame: frame, reference: source, options: .init(), width: 64, height: 36)
    var latencyCallbacks = 0
    pacer.onConfirmedPresentationLatency = { _ in latencyCallbacks += 1 }

    // First 3 zero timestamps stay in the probe window (real display transient drop).
    for _ in 0..<3 {
        clock += 1.0 / 60.0
        pacer.didPresent(state, isGenerated: false, at: 0)
    }
    #expect(pacer.counters.notPresented == 3)

    // 4th consecutive zero timestamp identifies a virtual display, rolls back probe drops,
    // and keeps tracking presentation cadence without faking hardware scanout latency.
    for _ in 0..<35 {
        clock += 1.0 / 60.0
        pacer.didPresent(state, isGenerated: false, at: 0)
    }
    #expect(pacer.counters.notPresented == 0)
    #expect(pacer.snapshotState?.reference === source)
    #expect(pacer.latestConfirmedPresentationLatencyMs == nil && latencyCallbacks == 0)

    // Returning to a physical display with valid scanout timestamps restores hardware latency reporting.
    pacer.notifyScreenTransition()
    pacer.didPresent(state, isGenerated: false, at: 100.015)
    #expect(latencyCallbacks == 1 && pacer.latestConfirmedPresentationLatencyMs != nil)
}

@MainActor @Test func fullScreenLifecycleRestoresButtonsResponderAndGuardsInput() throws {
    let presenter = try Metal4DisplayPresenter(context: Metal4Context(), showsWindow: false)
    defer { presenter.close() }
    let viewport = try #require(presenter.window.contentView?.subviews.compactMap { $0 as? MetalViewport }.first)
    presenter.window.contentView?.layoutSubtreeIfNeeded()

    func allTrafficLightsEnabled() -> Bool {
        [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton].allSatisfy { type in
            guard let button = presenter.window.standardWindowButton(type) else { return false }
            return button.isEnabled && button.alphaValue > 0
        }
    }

    var commands: [DisplayCommand] = []
    presenter.onCommand = { commands.append($0) }

    // Simulate traffic-light buttons left faded out before entering fullscreen.
    for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
        presenter.window.standardWindowButton(type)?.alphaValue = 0
    }
    #expect(!allTrafficLightsEnabled())

    // Entering fullscreen restores traffic-light buttons, unlocks aspect ratio, and guards re-entrant toggles.
    presenter.windowWillEnterFullScreen(Notification(name: NSWindow.willEnterFullScreenNotification))
    #expect(presenter.fullScreenState == .entering)
    #expect(presenter.window.contentAspectRatio == .zero)
    #expect(presenter.window.resizeIncrements == NSSize(width: 1, height: 1))
    #expect(allTrafficLightsEnabled())

    // Re-entrant toggleFullscreen during transition is ignored.
    presenter.perform(.toggleFullscreen)
    #expect(commands.isEmpty)

    presenter.windowDidEnterFullScreen(Notification(name: NSWindow.didEnterFullScreenNotification))
    #expect(presenter.fullScreenState == .fullScreen)
    #expect(presenter.window.firstResponder === viewport)

    // Going idle while fullscreen must never fade or disable system fullscreen titlebar buttons.
    viewport.controlsIdle()
    #expect(allTrafficLightsEnabled())

    // Escape exits fullscreen when not editing HUD masks, and stays scoped to mask editor when editing.
    let esc = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
                                            timestamp: 0, windowNumber: presenter.window.windowNumber,
                                            context: nil, characters: "\u{1b}", charactersIgnoringModifiers: "\u{1b}",
                                            isARepeat: false, keyCode: 53))
    presenter.perform(.toggleHUDMaskEditor)
    viewport.keyDown(with: esc)
    #expect(!presenter.isEditingHUDMasks)
    #expect(commands == [.toggleHUDMaskEditor, .toggleHUDMaskEditor])

    let originalCommand = viewport.command
    var intercepted: [DisplayCommand] = []
    viewport.command = { intercepted.append($0) }
    viewport.keyDown(with: esc)
    #expect(intercepted == [.toggleFullscreen])
    viewport.command = originalCommand

    commands.removeAll()
    // Simulate firstResponder falling back to the window itself; ViewportWindow forwards shortcuts and restores focus.
    presenter.window.makeFirstResponder(presenter.window)
    #expect(presenter.window.firstResponder !== viewport)
    let hudKey = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [],
                                               timestamp: 0, windowNumber: presenter.window.windowNumber,
                                               context: nil, characters: "h", charactersIgnoringModifiers: "h",
                                               isARepeat: false, keyCode: 4))
    presenter.window.keyDown(with: hudKey)
    #expect(commands == [.toggleHUD])
    #expect(presenter.window.firstResponder === viewport)

    // Start exiting fullscreen, verify failure recovery back to fullscreen, then clean exit.
    presenter.windowWillExitFullScreen(Notification(name: NSWindow.willExitFullScreenNotification))
    #expect(presenter.fullScreenState == .exiting)
    presenter.windowDidFailToExitFullScreen(presenter.window)
    #expect(presenter.fullScreenState == .fullScreen)

    presenter.windowWillExitFullScreen(Notification(name: NSWindow.willExitFullScreenNotification))
    presenter.window.makeFirstResponder(presenter.window)
    presenter.windowDidExitFullScreen(Notification(name: NSWindow.didExitFullScreenNotification))
    #expect(presenter.fullScreenState == .windowed)
    #expect(presenter.window.contentAspectRatio == CGSize(width: 16, height: 9))
    #expect(presenter.window.firstResponder === viewport)
    #expect(allTrafficLightsEnabled())

    // Window drag is allowed on single-click in video area, blocked on double-click or over traffic-light buttons.
    let centerClick = try #require(NSEvent.mouseEvent(with: .leftMouseDown,
        location: CGPoint(x: viewport.bounds.midX, y: viewport.bounds.midY),
        modifierFlags: [], timestamp: 0, windowNumber: presenter.window.windowNumber,
        context: nil, eventNumber: 1, clickCount: 1, pressure: 0))
    let doubleClick = try #require(NSEvent.mouseEvent(with: .leftMouseDown,
        location: CGPoint(x: viewport.bounds.midX, y: viewport.bounds.midY),
        modifierFlags: [], timestamp: 0, windowNumber: presenter.window.windowNumber,
        context: nil, eventNumber: 2, clickCount: 2, pressure: 0))
    #expect(viewport.shouldPerformWindowDrag(for: centerClick))
    #expect(!viewport.shouldPerformWindowDrag(for: doubleClick))

    let closeButton = try #require(presenter.window.standardWindowButton(.closeButton))
    let closeRect = closeButton.convert(closeButton.bounds, to: nil)
    let closeClick = try #require(NSEvent.mouseEvent(with: .leftMouseDown,
        location: CGPoint(x: closeRect.midX, y: closeRect.midY),
        modifierFlags: [], timestamp: 0, windowNumber: presenter.window.windowNumber,
        context: nil, eventNumber: 3, clickCount: 1, pressure: 0))
    #expect(!viewport.shouldPerformWindowDrag(for: closeClick))

    // Unfocused windows keep traffic-light buttons enabled even after controls go idle.
    for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
        presenter.window.standardWindowButton(type)?.alphaValue = 0
    }
    NotificationCenter.default.post(name: NSWindow.didResignKeyNotification, object: presenter.window)
    #expect(allTrafficLightsEnabled())
    viewport.controlsIdle()
    #expect(allTrafficLightsEnabled())
}

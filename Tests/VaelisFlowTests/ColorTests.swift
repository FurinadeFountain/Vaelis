import CoreVideo
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    // The fixture fills CV buffers on the CPU; production never locks these buffers.
    func yuv(_ f: FlowFixture, format: MTLPixelFormat, range: ColorRangeMode, index: UInt64 = 1) throws -> CapturedFrame {
        let planar = format == .r8Unorm
        let code = planar ? kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange : kCVPixelFormatType_422YpCbCr8_yuvs
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey as String: [:], kCVPixelBufferMetalCompatibilityKey as String: true] as [String:Any]
        var pixelBuffer: CVPixelBuffer?
        let width = f.spec.width, height = f.spec.height
        let status = CVPixelBufferCreate(nil, width, height, code, attrs as CFDictionary, &pixelBuffer)
        try #require(status == kCVReturnSuccess)
        let pb = try #require(pixelBuffer)
        try #require(CVPixelBufferLockBaseAddress(pb, []) == kCVReturnSuccess)
        func fill(_ base: UnsafeMutableRawPointer, stride: Int, w: Int, h: Int, pattern: [UInt8]) {
            for y in 0..<h {
                let row = base.advanced(by: stride*y).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { row[x] = pattern[x % pattern.count] }
            }
        }
        if planar {
            fill(CVPixelBufferGetBaseAddressOfPlane(pb,0)!, stride: CVPixelBufferGetBytesPerRowOfPlane(pb,0),
                 w: width, h: height, pattern: [88,156])
            fill(CVPixelBufferGetBaseAddressOfPlane(pb,1)!, stride: CVPixelBufferGetBytesPerRowOfPlane(pb,1),
                 w: width, h: height/2, pattern: [110,150])
        } else {
            fill(CVPixelBufferGetBaseAddress(pb)!, stride: CVPixelBufferGetBytesPerRow(pb),
                 w: width*2, h: height, pattern: [88,110,156,150])
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        var cache: CVMetalTextureCache?
        try #require(CVMetalTextureCacheCreate(nil,nil,f.context.device,nil,&cache) == kCVReturnSuccess)
        var planes: [CVMetalTexture] = []
        for (i, fmt) in (planar ? [MTLPixelFormat.r8Unorm,.rg8Unorm] : [format]).enumerated() {
            let w = i == 1 || fmt == .rgba8Unorm ? width/2 : width
            var view: CVMetalTexture?
            let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache!, pb, nil, fmt, w, i == 1 ? height/2 : height, i, &view)
            try #require(status == kCVReturnSuccess)
            planes.append(try #require(view))
        }
        return try CapturedFrame(pixelBuffer: pb, planeViews: planes, presentationTimeNs: 100*index, captureHostTimeNs: 200*index,
                                 frameIndex: index, colorRange: range)
    }

    @Test func nativeYUVRangeAndChannelOrder() async throws {
        let f = try FlowFixture(width: 64, height: 32)
        let b = try await f.frame(shift: .zero, index: 2)
        let identity = try IdentityFlowEstimator(context: f.context, spec: f.spec, mask: 1)
        let w = try Metal4FrameWarper(context: f.context)
        let prep = try FlowPreprocessor(Kernels(f.context))
        let surface = try SurfacePlane(device: f.context.device, shape: f.spec.shape, channels: 3)
        let slot = try FlowSlot(f.context.device, tables: 1)
        for fmt: MTLPixelFormat in [.r8Unorm,.gbgr422,.rg8Unorm,.rgba8Unorm] {
            for range: ColorRangeMode in [.videoRange,.fullRange] {
                let a = try yuv(f, format: fmt, range: range)
                let est = try await identity.estimate(previous: a, current: b)
                let out = try await w.midpoint(previous: a, current: b, estimate: est)
                func rgb(_ code: Float) -> SIMD3<Float> {
                    let limited = range == .videoRange
                    let y = (code - (limited ? 16 : 0)) / (limited ? 219 : 255)
                    let cb: Float = -18 / (limited ? 224 : 255)
                    let cr: Float = 22 / (limited ? 224 : 255)
                    return SIMD3(y+1.5748*cr,y-0.187324*cb-0.468124*cr,y+1.8556*cb)
                }
                for x: UInt32 in [14,15] {
                    let actual = try await f.pixel(out.textures[0], x: x, y: 4)
                    let expected = rgb(x == 14 ? 88 : 156)
                    for c in 0..<3 { #expect(abs(actual[c]-expected[c]) < 0.001, "format \(fmt.rawValue), \(range): \(actual)") }
                }
                slot.begin()
                try prep.encode(a, spec: f.spec, into: .surface(surface), slot: slot, table: 0)
                _ = try await slot.finish(waits: [])
                for c in 0..<3 {
                    let actual = try await f.pixel(surface.texture, x: 3, y: UInt32(1 + c*f.spec.shape.paddedHeight))
                    #expect(abs(actual.x-rgb(122)[c]) < 0.002, "preprocess \(fmt.rawValue), \(range)")
                }
            }
        }
    }

    @Test func fractionalOffsetsAtFar4KEdge() async throws {
        let f = try FlowFixture()
        let a = try await f.frame(shift: .zero, index: 1)
        let b = try await f.frame(shift: [1,0], index: 2)
        let w = try Metal4FrameWarper(context: f.context)
        let estimator = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [0.0625,0,0,0], mask: 1)
        let estimate = try await estimator.estimate(previous: a, current: b)
        let out = try await w.midpoint(previous: a, current: b, estimate: estimate)
        var transitions = 0
        for x: UInt32 in 3820..<3834 {
            let l = try await f.pixel(a.textures[0], x: x, y: 2111)
            let r = try await f.pixel(a.textures[0], x: x+1, y: 2111)
            let actual = try await f.pixel(out.textures[0], x: x, y: 2111)
            #expect(actual == l*0.75 + r*0.25)
            if l != r { transitions += 1 }
        }
        #expect(transitions > 0)
    }
}

import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    @Test func fp16StaticGuardContinuity() async throws {
        let f = try FlowFixture(width: 512, height: 32)
        let width = f.spec.width, height = f.spec.height
        func input(newer: Bool) throws -> CapturedFrame {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width,
                                                                 height: height, mipmapped: false)
            desc.storageMode = .shared
            desc.usage = .shaderRead
            let texture = try #require(f.context.device.makeTexture(descriptor: desc))
            let pixels = (0..<width*height).map { index -> SIMD4<Float16> in
                let x = index % width, y = index / width
                let value: Float
                if y < 12 {
                    // At row 4 the unwarped difference crosses the guard threshold,
                    // but only one of the two displaced samples is stationary.
                    switch y {
                    case 4: value = 0.5 + (newer ? 0.04 * Float(x) / Float(width-1) : 0)
                    case 8: value = newer ? 0.8 : 0.2
                    default: value = 0.2
                    }
                } else {
                    // A slowly varying sky with temporally alternating FP16 dither.
                    let dither: Float = (x + y + (newer ? 1 : 0)).isMultiple(of: 2) ? 0.0007 : -0.0007
                    value = 0.35 + Float(x) * 0.0001 + dither
                }
                let gray = Float16(value)
                return SIMD4(gray, gray, gray, 1)
            }
            pixels.withUnsafeBytes {
                texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                                withBytes: $0.baseAddress!, bytesPerRow: $0.count / height)
            }
            let index: UInt64 = newer ? 2 : 1
            return try CapturedFrame(texture: texture, presentationTimeNs: index, captureHostTimeNs: index, frameIndex: index)
        }
        let a = try input(newer: false), b = try input(newer: true)
        let id = try IdentityFlowEstimator(context: f.context, spec: f.spec, offsets: [0,-1,0,1])
        let field = try await id.estimate(previous: a, current: b)
        let w = try Metal4FrameWarper(context: f.context)
        let off = try await w.midpoint(previous: a, current: b, estimate: field)
        await w.setHUDProtection(.init(isEnabled: true))
        let on = try await w.midpoint(previous: a, current: b, estimate: field)
        // Read just three rows after GPU completion; evaluate every pixel
        // without a per-pixel command submission or CPU/GPU round trip.
        let rowBytes = width * MemoryLayout<SIMD4<Float16>>.stride
        let rows = try #require(f.context.device.makeBuffer(length: 3 * rowBytes, options: .storageModeShared))
        f.slot.begin()
        f.slot.resources.addAllocation(rows)
        let encoder = try #require(f.slot.commands.makeComputeCommandEncoder())
        for (i, source) in [(on, 4), (on, 24), (off, 24)].enumerated() {
            let texture = source.0.textures[0]
            f.slot.resources.addAllocation(texture)
            encoder.copy(sourceTexture: texture, sourceSlice: 0, sourceLevel: 0,
                         sourceOrigin: .init(x: 0, y: source.1, z: 0),
                         sourceSize: .init(width: width, height: 1, depth: 1), destinationBuffer: rows,
                         destinationOffset: i * rowBytes, destinationBytesPerRow: rowBytes, destinationBytesPerImage: rowBytes)
        }
        encoder.endEncoding()
        _ = try await f.slot.finish(waits: [on.readyPoint, off.readyPoint])
        let pixels = rows.contents().bindMemory(to: SIMD4<Float16>.self, capacity: 3 * width)
        var maxStep: Float = 0, maxSkyError: Float = 0
        for x in 0..<width {
            if x >= 2 { maxStep = max(maxStep, abs(Float(pixels[x].x) - Float(pixels[x-2].x))) }
            maxSkyError = max(maxSkyError, abs(Float(pixels[width+x].x) - Float(pixels[2*width+x].x)))
        }
        print("FP16 guard: max two-pixel transition step \(maxStep), sky error \(maxSkyError)")
        #expect(pixels[width-1].x == Float16(0.8))  // fully confident repair at the far end
        #expect(maxStep < 0.03)
        #expect(maxSkyError == 0)
    }
}

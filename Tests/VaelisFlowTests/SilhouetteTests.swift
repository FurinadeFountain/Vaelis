import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    @Test func midpointSilhouetteOnTexturedBackground() async throws {
        // The screen-locked floor is exposed on one side and covered on the
        // other. A textured foreground moves 16 native pixels between inputs.
        let f = try FlowFixture(width: 128, height: 64)
        func scene(_ x: Int, left: Int) -> Float {
            if (left..<left+32).contains(x) {
                return (x-left).isMultiple(of: 3) ? 0.875 : 0.625
            }
            return x.isMultiple(of: 3) ? 0.25 : 0.125
        }
        func texture<T>(_ format: MTLPixelFormat, width: Int, height: Int,
                        values: [T]) throws -> any MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width,
                                                                       height: height, mipmapped: false)
            descriptor.storageMode = .shared
            descriptor.usage = .shaderRead
            let result = try #require(f.context.device.makeTexture(descriptor: descriptor))
            values.withUnsafeBytes {
                result.replace(region: MTLRegionMake2D(0,0,width,height), mipmapLevel: 0,
                               withBytes: $0.baseAddress!, bytesPerRow: $0.count/height)
            }
            return result
        }
        func input(left: Int, index: UInt64) throws -> CapturedFrame {
            let pixels = (0..<128*64).map { i -> SIMD4<Float16> in
                let gray = Float16(scene(i % 128, left: left))
                return [gray,gray,gray,1]
            }
            return try CapturedFrame(texture: texture(.rgba16Float, width: 128, height: 64, values: pixels),
                                     presentationTimeNs: index, captureHostTimeNs: index, frameIndex: index)
        }
        let a = try input(left: 40, index: 1), b = try input(left: 56, index: 2)
        let shape = f.spec.shape
        let centers = (0..<shape.paddedWidth*shape.paddedHeight).map { ($0 % shape.paddedWidth)*4 + 2 }
        let flow: [SIMD4<Float16>] = centers.map { (48..<80).contains($0) ? [-2,0,2,0] : .zero }
        let mask: [Float16] = centers.map { $0 < 48 ? 0 : ($0 >= 80 ? 1 : 0.5) }
        let field = try FlowEstimate(spec: f.spec,
                                     flow: texture(.rgba16Float, width: shape.paddedWidth, height: shape.paddedHeight, values: flow),
                                     mask: texture(.r16Float, width: shape.paddedWidth, height: shape.paddedHeight, values: mask))
        let warper = try Metal4FrameWarper(context: f.context)
        let output = try await warper.midpoint(previous: a, current: b, estimate: field)
        func sample(_ q: Float, left: Int) -> Float {
            let lo = Int(q.rounded(.down)), u = q - Float(lo)
            return (1-u)*scene(lo,left: left) + u*scene(lo+1,left: left)
        }
        var baselineError: Float = 0, snappedError: Float = 0
        // All pixels in the two cells straddling the true midpoint edges;
        // the image and field are constant in y, so one scan line suffices.
        for x in Array(46..<50) + Array(78..<82) {
            let q = (Float(x) + 0.5)/4 - 0.5
            let i = Int(q), u = q - Float(i)
            let dx = 4 * ((1-u)*Float(flow[i].z) + u*Float(flow[i+1].z))
            let weight = (1-u)*Float(mask[i]) + u*Float(mask[i+1])
            let linear = weight*sample(Float(x)-dx,left: 40) + (1-weight)*sample(Float(x)+dx,left: 56)
            let truePixel = scene(x,left: 48)
            let snapped = try await f.pixel(output.textures[0], x: UInt32(x), y: 32).x
            baselineError += abs(linear - truePixel)
            snappedError += abs(snapped - truePixel)
        }
        print("Synthetic silhouette MAE: bilinear \(baselineError/8), snapped \(snappedError/8)")
        #expect(snappedError < baselineError)
    }

    @Test func uniformFractionalTranslationPreservesBilinearBits() async throws {
        let f = try FlowFixture(width: 128, height: 64)
        let a = try await f.frame(shift: .zero, index: 1, format: .rgba16Float)
        let b = try await f.frame(shift: [3,0], index: 2, format: .rgba16Float)
        // ±1.5 native-pixel offsets. At interior pixels the two half-texel
        // samples coincide and should equal the exact arithmetic mean below.
        let estimator = try IdentityFlowEstimator(context: f.context, spec: f.spec,
                                                  offsets: [-0.375,0,0.375,0], mask: 0.25)
        let field = try await estimator.estimate(previous: a, current: b)
        let warper = try Metal4FrameWarper(context: f.context)
        let output = try await warper.midpoint(previous: a, current: b, estimate: field)
        for x: UInt32 in 3..<35 {
            let lo = try await f.pixel(a.textures[0], x: x-2, y: 32)
            let hi = try await f.pixel(a.textures[0], x: x-1, y: 32)
            let expected = (lo + hi) * 0.5
            let result = try await f.pixel(output.textures[0], x: x, y: 32)
            #expect(result == expected)
        }
    }
}

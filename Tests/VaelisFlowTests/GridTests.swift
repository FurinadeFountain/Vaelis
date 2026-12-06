import Foundation
import Metal
import Testing
import VaelisCore
@testable import VaelisFlow

extension FlowTests {
    @Test func oddNativeSizeMapsToUnpaddedCenters() async throws {
        let f = try FlowFixture(width: 259, height: 131)
        let s = f.spec.shape
        #expect(s.contentWidth == 65 && s.paddedWidth == 128)
        #expect(s.contentHeight == 33 && s.paddedHeight == 64)
        func sharedTexture<T>(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ data: [T]) throws -> any MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
            desc.storageMode = .shared
            desc.usage = .shaderRead
            let t = try #require(f.context.device.makeTexture(descriptor: desc))
            data.withUnsafeBytes {
                t.replace(region: MTLRegionMake2D(0,0,w,h), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: $0.count/h)
            }
            return t
        }
        func solid(_ v: Float16, index: UInt64) throws -> CapturedFrame {
            let pixels = Array(repeating: SIMD4<Float16>(v,v,v,1), count: f.spec.width*f.spec.height)
            return try CapturedFrame(texture: sharedTexture(.rgba16Float, f.spec.width, f.spec.height, pixels),
                                     presentationTimeNs: index, captureHostTimeNs: index, frameIndex: index)
        }
        func weight(_ x: Int, _ y: Int) -> Float {
            if x >= s.contentWidth || y >= s.contentHeight { return 0.875 }
            return Float((x ^ y) & 1)
        }
        let w = s.paddedWidth, h = s.paddedHeight
        let mask = try sharedTexture(.r16Float, w, h, (0..<w*h).map { Float16(weight($0%w, $0/w)) })
        let flow = try sharedTexture(.rgba16Float, w, h, Array(repeating: SIMD4<Float16>.zero, count: w*h))
        let estimate = try FlowEstimate(spec: f.spec, flow: flow, mask: mask)
        let a = try solid(1, index: 1), b = try solid(0, index: 3)
        let warper = try Metal4FrameWarper(context: f.context)
        let frame = try await warper.midpoint(previous: a, current: b, estimate: estimate)
        for (x,y) in [(0,0),(1,2),(111,56),(149,79),(254,126),(257,129),(258,130)] {
            func coord(_ p: Int, _ content: Int, _ native: Int) -> Float {
                min(max((Float(p)+0.5)*Float(content)/Float(native)-0.5, 0), Float(content-1))
            }
            let u = coord(x,s.contentWidth,f.spec.width), v = coord(y,s.contentHeight,f.spec.height)
            let i = Int(u), j = Int(v), dx = u-Float(i), dy = v-Float(j)
            let top = weight(i,j)*(1-dx) + weight(i+1,j)*dx
            let bottom = weight(i,j+1)*(1-dx) + weight(i+1,j+1)*dx
            let expected = top*(1-dy) + bottom*dy
            let actual = try await f.pixel(frame.textures[0], x: UInt32(x), y: UInt32(y))
            #expect(abs(actual.x-expected) < 0.004)
        }
        let plane = try SurfacePlane(device: f.context.device, shape: s, channels: 3)
        let slot = try FlowSlot(f.context.device, tables: 1)
        let prep = try FlowPreprocessor(Kernels(f.context))
        slot.begin()
        try prep.encode(a, spec: f.spec, into: .surface(plane), slot: slot, table: 0)
        _ = try await slot.finish(waits: [])
        for c in 0..<3 {
            for (x,y,expected) in [(64,32,1), (65,32,0), (64,33,0), (127,63,0)] {
                let actual = try await f.pixel(plane.texture, x: UInt32(x), y: UInt32(y + c*h))
                #expect(actual.x == Float(expected))
            }
        }
    }
}

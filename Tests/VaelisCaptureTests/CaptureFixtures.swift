import CoreVideo
import Metal
import Testing
import VaelisCore
@testable import VaelisCapture

/// Small explicit input fixtures only; production never locks a pixel buffer.
func yuvFrame(context: Metal4Context, packed: Bool, y0: UInt8, y1: UInt8, cb: UInt8 = 128, cr: UInt8 = 128,
              index: UInt64 = 0, range: ColorRangeMode = .videoRange,
              width: Int = 64, height: Int = 8, slotNs: UInt64 = 16_666_667, planarLuma: ((Int, Int) -> UInt8)? = nil) throws -> CapturedFrame {
    var allocated: CVPixelBuffer?
    let code = packed ? kCVPixelFormatType_422YpCbCr8_yuvs : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    let attributes: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true]
    try #require(CVPixelBufferCreate(nil, width, height, code, attributes as CFDictionary, &allocated) == kCVReturnSuccess)
    let buffer = try #require(allocated)
    try #require(CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess)
    func fill(_ base: UnsafeMutableRawPointer?, stride: Int, rows: Int, pattern: [UInt8], bytes: Int) {
        for y in 0..<rows {
            let row = base!.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<bytes { row[x] = pattern[x % pattern.count] }
        }
    }
    if packed {
        fill(CVPixelBufferGetBaseAddress(buffer), stride: CVPixelBufferGetBytesPerRow(buffer), rows: height,
             pattern: [y0, cb, y1, cr], bytes: width * 2)
    } else {
        fill(CVPixelBufferGetBaseAddressOfPlane(buffer, 0), stride: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0),
             rows: height, pattern: [y0, y1], bytes: width)
        if let planarLuma {
            let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)!.assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            for y in 0..<height {
                for x in 0..<width { base[y * stride + x] = planarLuma(x, y) }
            }
        }
        fill(CVPixelBufferGetBaseAddressOfPlane(buffer, 1), stride: CVPixelBufferGetBytesPerRowOfPlane(buffer, 1),
             rows: height / 2, pattern: [cb, cr], bytes: width)
    }
    CVPixelBufferUnlockBaseAddress(buffer, [])
    let bridge = try UVCTextureBridge(device: context.device)
    return try CapturedFrame(pixelBuffer: buffer, planeViews: bridge.views(for: buffer),
                             presentationTimeNs: 17 + index * slotNs, captureHostTimeNs: 31 + index * slotNs,
                             frameIndex: index, colorRange: range)
}

/// Test-only: inspect one actual output pixel, waiting on the published event
/// on a separate Metal 4 queue as an external consumer would.
func readPixel(_ frame: CapturedFrame, context: Metal4Context, x: Int = 0, y: Int = 0) async throws -> SIMD4<Float> {
    try await readRow(frame, context: context, x: x, y: y, width: 1)[0]
}

func readRow(_ frame: CapturedFrame, context: Metal4Context, x: Int, y: Int, width: Int) async throws -> [SIMD4<Float>] {
    let texture = frame.textures[0]
    let commands = try #require(context.device.makeCommandBuffer())
    let allocator = try context.device.makeCommandAllocator(descriptor: MTL4CommandAllocatorDescriptor())
    let fp16 = texture.pixelFormat == .rgba16Float
    let stride = (width * (fp16 ? 8 : 4) + 255) / 256 * 256
    let output = try #require(context.device.makeBuffer(length: stride, options: .storageModeShared))
    let residency = try context.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    residency.addAllocation(texture)
    residency.addAllocation(output)
    residency.commit()
    commands.beginCommandBuffer(allocator: allocator)
    commands.useResidencySet(residency)
    let encoder = try #require(commands.makeComputeCommandEncoder())
    encoder.copy(sourceTexture: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(x: x, y: y, z: 0),
                 sourceSize: .init(width: width, height: 1, depth: 1), destinationBuffer: output,
                 destinationOffset: 0, destinationBytesPerRow: stride, destinationBytesPerImage: stride)
    encoder.endEncoding()
    commands.endCommandBuffer()
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
        let options = MTL4CommitOptions()
        options.addFeedbackHandler { feedback in
            if let error = feedback.error { continuation.resume(throwing: error) }
            else { continuation.resume() }
        }
        if let point = frame.readyPoint { context.commandQueue.waitForEvent(point.event, value: point.value) }
        context.commandQueue.commit([commands], options: options)
    }
    defer { withExtendedLifetime((frame, allocator, commands, residency)) {} }
    return (0..<width).map { i in
        if fp16 { return SIMD4<Float>(output.contents().load(fromByteOffset: i * 8, as: SIMD4<Float16>.self)) }
        let v = output.contents().load(fromByteOffset: i * 4, as: SIMD4<UInt8>.self)
        return SIMD4<Float>(Float(v.z), Float(v.y), Float(v.x), Float(v.w)) / 255
    }
}

func expectRGB(_ actual: SIMD4<Float>, _ expected: SIMD3<Float>, tolerance: Float = 0.001,
               sourceLocation: SourceLocation = #_sourceLocation) {
    for i in 0..<3 {
        #expect(abs(actual[i] - expected[i]) < tolerance, "channel \(i): \(actual) vs \(expected)", sourceLocation: sourceLocation)
    }
    #expect(actual.w == 1, sourceLocation: sourceLocation)
}

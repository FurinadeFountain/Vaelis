import CoreVideo
import Metal

public enum PixelFormatKind: String, Sendable, Codable {
    case nv12VideoRange420v = "420v"
    case yuyv422yuvs = "yuvs"
    case bgra8Unorm
    case rgba16Float
}

public enum ColorRangeMode: String, Sendable, Codable {
    case videoRange, fullRange
    public static let `default`: Self = .videoRange
}

/// The producer enqueues its signal before publishing this point to consumers.
public struct GPUReadyPoint: Sendable {
    public let event: any MTLSharedEvent
    public let value: UInt64

    public init(event: any MTLSharedEvent, value: UInt64) {
        self.event = event
        self.value = value
    }
}

/// Core Video handles have no Swift Sendable annotation. The publisher gives up
/// all write access, and downstream submissions retain this lease until GPU completion.
public final class CapturedFrame: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer?
    public let planeViews: [CVMetalTexture]
    public let textures: [any MTLTexture]
    public let presentationTimeNs: UInt64
    public let captureHostTimeNs: UInt64
    public let width: Int
    public let height: Int
    public let pixelFormat: PixelFormatKind
    public let colorRange: ColorRangeMode
    public let frameIndex: UInt64
    public let readyPoint: GPUReadyPoint?

    public init(
        pixelBuffer: CVPixelBuffer, planeViews: [CVMetalTexture],
        presentationTimeNs: UInt64, captureHostTimeNs: UInt64, frameIndex: UInt64,
        colorRange: ColorRangeMode = .videoRange, readyPoint: GPUReadyPoint? = nil
    ) throws {
        width = CVPixelBufferGetWidth(pixelBuffer)
        height = CVPixelBufferGetHeight(pixelBuffer)
        switch CVPixelBufferGetPixelFormatType(pixelBuffer) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: pixelFormat = .nv12VideoRange420v
        case kCVPixelFormatType_422YpCbCr8_yuvs: pixelFormat = .yuyv422yuvs
        case kCVPixelFormatType_32BGRA: pixelFormat = .bgra8Unorm
        case kCVPixelFormatType_64RGBAHalf: pixelFormat = .rgba16Float
        case let fourCC: throw VaelisError.captureFormatUnavailable("Unsupported CV pixel format \(fourCC)")
        }

        textures = try planeViews.map { view in
            guard let texture = CVMetalTextureGetTexture(view) else {
                throw VaelisError.invalidFrame("Core Video view has no Metal texture")
            }
            return texture
        }
        let expectedPlanes = max(1, CVPixelBufferGetPlaneCount(pixelBuffer))
        guard textures.count == expectedPlanes, let first = textures.first else {
            throw VaelisError.invalidFrame("Expected \(expectedPlanes) texture planes for \(pixelFormat.rawValue)")
        }
        func matches(_ texture: any MTLTexture, _ format: MTLPixelFormat, _ w: Int, _ h: Int) -> Bool {
            texture.pixelFormat == format && texture.width == w && texture.height == h
        }
        let valid: Bool
        switch pixelFormat {
        case .nv12VideoRange420v:
            valid = textures.count == 2 && matches(first, .r8Unorm, width, height)
                && matches(textures[1], .rg8Unorm, CVPixelBufferGetWidthOfPlane(pixelBuffer, 1),
                           CVPixelBufferGetHeightOfPlane(pixelBuffer, 1))
        case .yuyv422yuvs:
            valid = matches(first, .rgba8Unorm, width / 2, height) || matches(first, .rg8Unorm, width, height)
                || matches(first, .gbgr422, width, height)
        case .bgra8Unorm: valid = matches(first, .bgra8Unorm, width, height)
        case .rgba16Float: valid = matches(first, .rgba16Float, width, height)
        }
        guard valid else { throw VaelisError.invalidFrame("Unexpected texture dimensions or formats for \(pixelFormat.rawValue)") }
        self.pixelBuffer = pixelBuffer
        self.planeViews = planeViews
        self.presentationTimeNs = presentationTimeNs
        self.captureHostTimeNs = captureHostTimeNs
        self.frameIndex = frameIndex
        self.colorRange = colorRange
        self.readyPoint = readyPoint
    }

    /// Single native RGB texture produced by the synthetic source or warper.
    public init(
        texture: any MTLTexture, presentationTimeNs: UInt64, captureHostTimeNs: UInt64,
        frameIndex: UInt64, colorRange: ColorRangeMode = .videoRange, readyPoint: GPUReadyPoint? = nil
    ) throws {
        switch texture.pixelFormat {
        case .bgra8Unorm: pixelFormat = .bgra8Unorm
        case .rgba16Float: pixelFormat = .rgba16Float
        default: throw VaelisError.invalidFrame("Expected a native BGRA8 or RGBA16Float RGB texture")
        }
        pixelBuffer = nil
        planeViews = []
        textures = [texture]
        width = texture.width
        height = texture.height
        self.presentationTimeNs = presentationTimeNs
        self.captureHostTimeNs = captureHostTimeNs
        self.frameIndex = frameIndex
        self.colorRange = colorRange
        self.readyPoint = readyPoint
    }
}

import CoreML
import Metal

public enum FlowScale: Double, Sendable, Codable {
    case half = 0.5
    case threeEighths = 0.375
    case third = 0.3333333333333333
    case quarter = 0.25

    public var label: String {
        switch self {
        case .threeEighths: "0.375"
        case .third: "0.33"
        default: String(rawValue)
        }
    }

    public func shape(width: Int, height: Int) throws -> FlowShape {
        guard width > 0, height > 0 else { throw VaelisError.invalidFlowShape(width: width, height: height) }
        func scaled(_ dimension: Int) -> Int {
            switch self {
            case .half: (dimension - 1) / 2 + 1
            case .third: (dimension - 1) / 3 + 1
            case .quarter: (dimension - 1) / 4 + 1
            // ceil(3n/8), without overflowing the intermediate product.
            case .threeEighths: (dimension / 8) * 3 + (dimension % 8 * 3 + 7) / 8
            }
        }
        func aligned(_ dimension: Int) -> Int { ((dimension - 1) / 64 + 1) * 64 }
        let w = scaled(width)
        let h = scaled(height)
        return FlowShape(contentWidth: w, contentHeight: h, paddedWidth: aligned(w), paddedHeight: aligned(h))
    }
}

public struct FlowShape: Sendable, Equatable {
    public let contentWidth, contentHeight, paddedWidth, paddedHeight: Int
}

public enum FlowComputeUnits: String, Sendable {
    case cpuAndNeuralEngine, cpuAndGPU, all

    public var mlComputeUnits: MLComputeUnits {
        switch self {
        case .cpuAndNeuralEngine: .cpuAndNeuralEngine
        case .cpuAndGPU: .cpuAndGPU
        case .all: .all
        }
    }
}

public enum FlowBackend: Sendable, Equatable {
    case aneHybrid
    case metal4ML
    case coreMLANE(FlowComputeUnits)
    case identitySynthetic
    case passthrough
}

public struct FlowModelSpec: Sendable, Equatable {
    public let modelVersion: String
    public let width, height: Int
    public let scale: FlowScale
    public let shape: FlowShape
    public static let inputNames = ["img0", "img1"]
    public static let outputNames = ["flow", "mask"]
    public static let flowChannels = ["flow01.x", "flow01.y", "flow10.x", "flow10.y"]
    public static let timestep: Float16 = 0.5

    public var imageTensorShape: [Int] { [1, 3, shape.paddedHeight, shape.paddedWidth] }
    public var flowTensorShape: [Int] { [1, 4, shape.paddedHeight, shape.paddedWidth] }
    public var maskTensorShape: [Int] { [1, 1, shape.paddedHeight, shape.paddedWidth] }

    public init(width: Int, height: Int, scale: FlowScale, modelVersion: String = "RIFE v4.26") throws {
        self.width = width
        self.height = height
        self.scale = scale
        self.modelVersion = modelVersion
        shape = try scale.shape(width: width, height: height)
    }
}

/// On-GPU representation after adapting exported NCHW tensors for the warper.
/// Metal textures have no Sendable annotation. As with CapturedFrame, a producer
/// publishes these exclusively for reading and cannot reuse their storage in flight.
public struct FlowEstimate: @unchecked Sendable {
    public let spec: FlowModelSpec
    public let flow: any MTLTexture
    public let mask: any MTLTexture
    public let readyPoint: GPUReadyPoint?

    public init(spec: FlowModelSpec, flow: any MTLTexture, mask: any MTLTexture, readyPoint: GPUReadyPoint? = nil) throws {
        let shape = spec.shape
        guard flow.pixelFormat == .rgba16Float, mask.pixelFormat == .r16Float,
              flow.width == shape.paddedWidth, flow.height == shape.paddedHeight,
              mask.width == flow.width, mask.height == flow.height,
              flow.device.registryID == mask.device.registryID else {
            throw VaelisError.invalidFrame("Expected aligned RGBA16Float flow and R16Float mask on the same GPU")
        }
        self.spec = spec
        self.flow = flow
        self.mask = mask
        self.readyPoint = readyPoint
    }
}

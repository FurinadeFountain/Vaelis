import CoreML
import CoreVideo
import Metal
import VaelisCore

/// Buffer-backed tensor: compute and ML bind distinct views of the same GPU pages.
/// Metal extents are innermost-first (W,H,C,N); the model contract is NCHW.
struct TensorPlane {
    let buffer: any MTLBuffer
    let tensor: any MTLTensor

    init(device: any MTLDevice, shape: FlowShape, channels: Int) throws {
        let w = shape.paddedWidth, h = shape.paddedHeight
        guard let buffer = device.makeBuffer(length: 2*w*h*channels, options: .storageModePrivate),
              let dims = MTLTensorExtents([w,h,channels,1]),
              let strides = MTLTensorExtents([1,w,w*h,w*h*channels]) else {
            throw VaelisError.metal4SetupFailed("Cannot allocate a contiguous FP16 Metal tensor")
        }
        let desc = MTLTensorDescriptor()
        desc.dimensions = dims
        desc.strides = strides
        desc.dataType = .float16
        desc.usage = [.compute, .machineLearning]
        desc.storageMode = .private
        self.buffer = buffer
        tensor = try buffer.makeTensor(descriptor: desc, offset: 0)
    }
}

/// The texture addresses the same IOSurface rows as the MLMultiArray. This
/// avoids pointer bridging, CPU locks and assumptions about CV row alignment.
struct SurfacePlane {
    let array: MLMultiArray
    let texture: any MTLTexture

    init(device: any MTLDevice, shape: FlowShape, channels: Int) throws {
        try self.init(device: device, width: shape.paddedWidth, height: shape.paddedHeight, channels: channels)
    }

    init(device: any MTLDevice, width w: Int, height h: Int, channels: Int) throws {
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:],
                                    kCVPixelBufferMetalCompatibilityKey as String: true]
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(nil, w, h*channels, kCVPixelFormatType_OneComponent16Half,
                                         attrs as CFDictionary, &pb)
        guard status == kCVReturnSuccess, let pb, let surface = CVPixelBufferGetIOSurface(pb)?.takeUnretainedValue() else {
            throw VaelisError.metal4SetupFailed("Cannot allocate FP16 tensor IOSurface (CVReturn \(status))")
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: w, height: h*channels, mipmapped: false)
        desc.storageMode = .shared
        desc.usage = [.shaderRead, .shaderWrite]
        guard let texture = device.makeTexture(descriptor: desc, iosurface: surface, plane: 0) else {
            throw VaelisError.metal4SetupFailed("Cannot create FP16 IOSurface Metal view")
        }
        self.texture = texture
        array = MLMultiArray(pixelBuffer: pb, shape: [1, channels, h, w].map(NSNumber.init(value:)))
    }
}

struct FlowPreprocessor {
    private let prepTensor, prepSurface: any MTLComputePipelineState
    init(_ kernels: Kernels) throws {
        prepTensor = try kernels.pipeline("prepTensor")
        prepSurface = try kernels.pipeline("prepSurface")
    }

    enum Destination {
        case tensor(TensorPlane), surface(SurfacePlane)
    }

    func encode(_ frame: CapturedFrame, spec: FlowModelSpec, into destination: Destination,
                slot: FlowSlot, table: Int, after stages: MTLStages = []) throws {
        try validate(frame, spec, slot.device)
        try slot.constant(Grid(spec, frame), table: table, index: 0)
        slot.bind(frame, table: table, index: 0)
        let pipeline: any MTLComputePipelineState
        switch destination {
        case .tensor(let plane):
            slot.bind(plane.buffer, table: table, index: 1)
            pipeline = prepTensor
        case .surface(let plane):
            slot.bind(plane.texture, table: table, index: 2)
            pipeline = prepSurface
        }
        try slot.dispatch(pipeline, table: table, width: spec.shape.paddedWidth, height: spec.shape.paddedHeight, after: stages)
    }
}

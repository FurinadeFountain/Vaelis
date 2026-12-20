// Model descriptions and the export manifest are checked independently, before
// any endpoint is allocated. No package path from the manifest is trusted.
@preconcurrency import CoreML
import CoreVideo
import Metal
import VaelisCore

struct HybridTensor: Decodable, Equatable, Sendable {
    let name, dtype: String
    let shape: [Int]

    func matches(_ descriptions: [String: MLFeatureDescription]) -> Bool {
        guard descriptions.count == 1, let c = descriptions[name]?.multiArrayConstraint else { return false }
        return c.dataType == .float16 && c.shape.map(\.intValue) == shape
    }
}

struct HybridModule: Decodable, Equatable, Sendable {
    let package: String
    let input, output: HybridTensor
}

private struct HybridManifest: Decodable {
    let schemaVersion, nativeWidth, nativeHeight, contentWidth, contentHeight, paddedWidth, paddedHeight: Int
    let modelVersion, scaleTag: String
    let pyramid: [Int]
    let subgraphs: [String: HybridModule]
}

struct HybridModel: @unchecked Sendable {
    // Immutable after loading; prediction providers and output backings belong to the caller.
    let model: MLModel
    let module: HybridModule

    static let factors = [16, 8, 4, 2, 1]

    static func load(_ url: URL, spec: FlowModelSpec, cache: CoreMLModelCache) async throws -> [HybridModel] {
        let manifestURL = url.appending(path: "manifest.json")
        let manifest: HybridManifest
        do { manifest = try JSONDecoder().decode(HybridManifest.self, from: Data(contentsOf: manifestURL)) }
        catch { throw VaelisError.modelLoadFailed(url: manifestURL, diagnostics: error.localizedDescription) }
        let shape = spec.shape
        let tags: [FlowScale: String] = [.third: "033", .threeEighths: "0375", .half: "05"]
        guard manifest.schemaVersion == 1, manifest.modelVersion == "rife_v426", manifest.scaleTag == tags[spec.scale],
              manifest.nativeWidth == spec.width, manifest.nativeHeight == spec.height,
              manifest.contentWidth == shape.contentWidth, manifest.contentHeight == shape.contentHeight,
              manifest.paddedWidth == shape.paddedWidth, manifest.paddedHeight == shape.paddedHeight,
              manifest.pyramid == factors else {
            throw VaelisError.modelLoadFailed(url: manifestURL, diagnostics: "Expected RIFE v4.26 schema 1, \(spec.width)×\(spec.height) @ \(spec.scale.label), \(shape), pyramid \(factors)")
        }
        let names = ["encode_single"] + factors.indices.map { "block\($0)" }
        guard Set(manifest.subgraphs.keys) == Set(names) else {
            throw VaelisError.modelLoadFailed(url: manifestURL, diagnostics: "Expected subgraphs: \(names)")
        }
        return try await withThrowingTaskGroup(of: (Int, HybridModel).self) { group in
            for (i, name) in names.enumerated() {
                let encode = i == 0
                let factor = encode ? 1 : factors[i - 1]
                func tensor(_ name: String, _ channels: Int) -> HybridTensor {
                    HybridTensor(name: name, dtype: "float16", shape: [1, channels, shape.paddedHeight/factor, shape.paddedWidth/factor])
                }
                let expected = HybridModule(package: name + ".mlpackage",
                                            input: tensor(encode ? "img" : "x", encode ? 3 : i == 1 ? 15 : 28),
                                            output: tensor(encode ? "features" : "raw", encode ? 4 : i == 5 ? 5 : 13))
                let package = url.appending(path: expected.package)
                guard manifest.subgraphs[name] == expected, FileManager.default.fileExists(atPath: package.path) else {
                    throw VaelisError.modelLoadFailed(url: package, diagnostics: "Missing package or incorrect manifest contract: \(expected)")
                }
                group.addTask {
                    let model = try await cache.load(package: package, computeUnits: .cpuAndNeuralEngine)
                    let d = model.modelDescription
                    guard expected.input.matches(d.inputDescriptionsByName), expected.output.matches(d.outputDescriptionsByName) else {
                        throw VaelisError.modelLoadFailed(url: package, diagnostics: "Compiled model does not match \(expected)")
                    }
                    return (i, HybridModel(model: model, module: expected))
                }
            }
            var loaded: [(Int, HybridModel)] = []
            for try await item in group { loaded.append(item) }
            return loaded.sorted { $0.0 < $1.0 }.map(\.1)
        }
    }
}

/// A tall 28-channel input exceeds Metal's maximum 2D texture height.
/// Alias the same page-aligned IOSurface as a buffer, retaining the pixel
/// buffer through the array; the shader respects its physical row pitch.
struct HybridInputBuffer {
    let array: MLMultiArray
    let buffer: any MTLBuffer
    let rowElements: UInt32

    init(device: any MTLDevice, shape: [Int]) throws {
        let width = shape[3], rows = shape[2] * shape[1]
        // ANE requires 64-byte row alignment; 256-byte padding makes 1472/736/960-wide
        // inputs non-contiguous and triggers expensive Core ML / ANE row-stride copies.
        let pitch = (width * 2 + 63) / 64 * 64
        let page = Int(getpagesize())
        let bytes = (pitch * rows + page - 1) / page * page
        let attrs: [CFString: Any] = [kIOSurfaceWidth: width, kIOSurfaceHeight: rows,
            kIOSurfaceBytesPerRow: pitch, kIOSurfaceBytesPerElement: 2, kIOSurfaceAllocSize: bytes,
            kIOSurfacePixelFormat: kCVPixelFormatType_OneComponent16Half]
        guard let surface = IOSurfaceCreate(attrs as CFDictionary) else {
            throw VaelisError.metal4SetupFailed("Cannot allocate input IOSurface for \(shape)")
        }
        var pb: Unmanaged<CVPixelBuffer>?
        guard CVPixelBufferCreateWithIOSurface(nil, surface, nil, &pb) == kCVReturnSuccess, let pb,
              let buffer = device.makeBuffer(bytesNoCopy: IOSurfaceGetBaseAddress(surface), length: bytes,
                                             options: .storageModeShared, deallocator: nil) else {
            throw VaelisError.metal4SetupFailed("Cannot alias IOSurface for \(shape)")
        }
        let pixel = pb.takeRetainedValue()
        self.buffer = buffer
        rowElements = UInt32(CVPixelBufferGetBytesPerRow(pixel) / 2)
        array = MLMultiArray(pixelBuffer: pixel, shape: shape.map(NSNumber.init(value:)))
    }
}

struct HybridPrediction {
    let model: HybridModel
    let provider: MLDictionaryFeatureProvider
    let options: MLPredictionOptions
    let output: SurfacePlane

    init(_ model: HybridModel, input: MLMultiArray, device: any MTLDevice) throws {
        self.model = model
        let contract = model.module
        let s = contract.output.shape
        output = try SurfacePlane(device: device, width: s[3], height: s[2], channels: s[1])
        provider = try MLDictionaryFeatureProvider(dictionary: [contract.input.name: input])
        options = MLPredictionOptions()
        options.outputBackings = [contract.output.name: output.array]
    }

    // Execute synchronously on the estimator's userInteractive serial executor:
    // avoids 6x Core ML async queue hops and ANE contention between overlapping pairs.
    func run() throws {
        let result = try model.model.prediction(from: provider, options: options)
        let array = result.featureValue(for: model.module.output.name)?.multiArrayValue
        guard let actual = array?.pixelBuffer, let expected = output.array.pixelBuffer,
              let a = CVPixelBufferGetIOSurface(actual), let b = CVPixelBufferGetIOSurface(expected),
              IOSurfaceGetID(a.takeUnretainedValue()) == IOSurfaceGetID(b.takeUnretainedValue()) else {
            throw VaelisError.gpuExecutionFailed("\(model.module.package) did not write to its IOSurface backing")
        }
    }
}

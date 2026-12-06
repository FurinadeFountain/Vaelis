import CoreML
import Foundation
import Testing
import VaelisCore

/// Minimal Core ML GLMRegressor "y = x", using the wire layout from a native
/// Create ML export. No model download or build-time compiler required.
private func makeIdentityPackage(in root: URL) throws -> URL {
    let package = root.appending(path: "identity.mlpackage")
    let data = package.appending(path: "Data/com.apple.CoreML")
    try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
    let id = "55cec821-9933-4674-91a5-c78e7980e269"
    let manifest = """
        {"fileFormatVersion":"1.0.0","rootModelIdentifier":"\(id)","itemInfoEntries":{
        "\(id)":{"author":"com.apple.CoreML","description":"Identity","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"}}}
        """
    try Data(manifest.utf8).write(to: package.appending(path: "Manifest.json"))
    let model = Data([
        0x08, 0x01,                     // Model.specificationVersion = 1
        0x12, 28,                       // Model.description
        0x0a, 14, 0x0a, 1, 120, 0x1a, 9, 0x2a, 7, 0x0a, 1, 1, 0x10, 0xc0, 0x80, 4, // x: double[1]
        0x52, 7, 0x0a, 1, 121, 0x1a, 2, 0x12, 0, // output y: double
        0x5a, 1, 121,                   // predictedFeatureName = "y"
        0xe2, 0x12, 22,                 // Model.glmRegressor
        0x0a, 10, 0x0a, 8, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f, // weight = 1.0
        0x12, 8, 0, 0, 0, 0, 0, 0, 0, 0, // offset = 0.0
    ])
    try model.write(to: data.appending(path: "model.mlmodel"))
    return package
}

@Test func runtimeCoreMLCache() async throws {
    let fm = FileManager.default
    let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? fm.removeItem(at: root) }
    let package = try makeIdentityPackage(in: root)
    let cache = CoreMLModelCache(directory: root.appending(path: "cache"))
    async let first = cache.compiledModel(at: package)
    async let second = cache.compiledModel(at: package)
    let (a, b) = try await (first, second)
    #expect(a == b)
    #expect(a.pathExtension == "mlmodelc")
    #expect(try fm.contentsOfDirectory(atPath: cache.directory.path) == [a.lastPathComponent])
    let model = try await cache.load(package: package, computeUnits: .cpuAndNeuralEngine)
    #expect(FlowComputeUnits.cpuAndNeuralEngine.mlComputeUnits == .cpuAndNeuralEngine)
    #expect(model.modelDescription.inputDescriptionsByName["x"]?.type == .multiArray)
    let x = try MLMultiArray(shape: [1], dataType: .double)
    x[0] = 3
    let input = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: x)])
    let output = try await model.prediction(from: input)
    #expect(output.featureValue(for: "y")?.doubleValue == 3)
    // Replace the nested regressor's offset with +1. Its package name is unchanged.
    let sourceModel = package.appending(path: "Data/com.apple.CoreML/model.mlmodel")
    var revised = try Data(contentsOf: sourceModel)
    revised.replaceSubrange((revised.endIndex - 2)..<revised.endIndex, with: [0xf0, 0x3f])
    try revised.write(to: sourceModel)
    #expect(try await cache.compiledModel(at: package) != a)
    let updated = try await cache.load(package: package, computeUnits: .all)
    let next = try await updated.prediction(from: input)
    #expect(next.featureValue(for: "y")?.doubleValue == 4)
    #expect(throws: VaelisError.self) { try CoreMLModelCache.metalPackage(alongside: package) }
    let sidecar = root.appending(path: "identity.mtlpackage")
    try fm.createDirectory(at: sidecar, withIntermediateDirectories: false)
    #expect(try CoreMLModelCache.metalPackage(alongside: package).path == sidecar.path)
}

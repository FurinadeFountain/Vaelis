// Offline native timing and parity; CPU fixture uploads/readbacks are outside timed loops.
import CoreML
import Foundation
import Metal
import Synchronization

struct CheckError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

func milliseconds(since start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
}

func report(wall: [Double], gpu: [Double]) throws {
    let data = try JSONEncoder().encode(["wall_ms": wall, "gpu_ms": gpu])
    print(String(decoding: data, as: UTF8.self))
}

func run(package: URL, directory: URL, warmup: Int, runs: Int) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw CheckError("No Metal device") }
    let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
    let library = try device.makeLibrary(URL: package)
    let function = MTL4LibraryFunctionDescriptor()
    function.library = library
    function.name = "main"
    let pipeline = MTL4MachineLearningPipelineDescriptor()
    pipeline.machineLearningFunctionDescriptor = function
    let options = MTL4PipelineOptions()
    options.shaderReflection = [.bindingInfo, .bufferTypeInfo]
    pipeline.options = options
    let state = try compiler.makeMachineLearningPipelineState(descriptor: pipeline)
    guard let bindings = state.reflection?.bindings,
          Set(bindings.map(\.name)) == ["img0", "img1", "flow", "mask"] else {
        throw CheckError("Unexpected Metal tensor bindings")
    }

    let queue = try device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
    let allocator = try device.makeCommandAllocator(descriptor: MTL4CommandAllocatorDescriptor())
    let resources = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    let tableDescription = MTL4ArgumentTableDescriptor()
    tableDescription.maxBufferBindCount = (bindings.map(\.index).max() ?? 0) + 1
    let table = try device.makeArgumentTable(descriptor: tableDescription)
    let heapDescriptor = MTLHeapDescriptor()
    heapDescriptor.size = max(1, state.intermediatesHeapSize)
    guard let heap = device.makeHeap(descriptor: heapDescriptor),
          let buffer = device.makeCommandBuffer() else { throw CheckError("Metal allocation failed") }
    resources.addAllocation(heap)
    var outputs: [(String, any MTLTensor, MTLTensorExtents, Int)] = []
    for argument in bindings {
        guard let binding = argument as? any MTLTensorBinding, let dims = binding.dimensions,
              dims.rank == 4, binding.tensorDataType == .float16 else {
            throw CheckError("Expected a static rank-4 FP16 tensor: \(argument.name)")
        }
        let space = dims.extents
        let count = space.reduce(1, *)
        let strides = MTLTensorExtents([1, space[0], space[0]*space[1], space[0]*space[1]*space[2]])!
        let desc = MTLTensorDescriptor()
        desc.dimensions = dims
        desc.dataType = .float16
        desc.usage = [.machineLearning]
        desc.resourceOptions = .storageModeShared
        let tensor = try device.makeTensor(descriptor: desc)
        resources.addAllocation(tensor)
        table.setResource(tensor.gpuResourceID, bufferIndex: binding.index)
        if binding.name == "img0" || binding.name == "img1" {
            let input = try Data(contentsOf: directory.appendingPathComponent(binding.name + ".f16"))
            guard input.count == 2 * count else { throw CheckError("Wrong input size for \(binding.name)") }
            let zero = MTLTensorExtents([0, 0, 0, 0])!
            input.withUnsafeBytes { bytes in
                tensor.replace(sliceOrigin: zero, sliceDimensions: dims, withBytes: bytes.baseAddress!, strides: strides)
            }
        } else {
            outputs.append((binding.name, tensor, strides, 2 * count))
        }
    }
    resources.commit()
    queue.addResidencySet(resources)
    defer { queue.removeResidencySet(resources) }
    var wall: [Double] = []
    var gpu: [Double] = []
    for iteration in 0..<(warmup + runs) {
        let start = DispatchTime.now().uptimeNanoseconds
        buffer.beginCommandBuffer(allocator: allocator)
        guard let ml = buffer.makeMachineLearningCommandEncoder() else { throw CheckError("No ML encoder") }
        ml.setPipelineState(state)
        ml.setArgumentTable(table)
        ml.dispatchNetwork(intermediatesHeap: heap)
        ml.endEncoding()
        buffer.endCommandBuffer()
        let done = DispatchSemaphore(value: 0)
        let commit = MTL4CommitOptions()
        let executionError = Mutex<String?>(nil)
        let duration = Mutex<Double>(0)
        commit.addFeedbackHandler { feedback in
            executionError.withLock { $0 = feedback.error?.localizedDescription }
            duration.withLock { $0 = 1000 * (feedback.gpuEndTime - feedback.gpuStartTime) }
            done.signal()
        }
        queue.commit([buffer], options: commit)
        guard done.wait(timeout: .now() + 60) == .success else { throw CheckError("Metal dispatch timed out") }
        if let detail = executionError.withLock({ $0 }) { throw CheckError(detail) }
        if iteration >= warmup {
            wall.append(milliseconds(since: start))
            gpu.append(duration.withLock { $0 })
        }
        allocator.reset()
    }
    try report(wall: wall, gpu: gpu)
    for (name, tensor, strides, byteCount) in outputs {
        var data = Data(count: byteCount)
        let zero = MTLTensorExtents([0, 0, 0, 0])!
        data.withUnsafeMutableBytes { bytes in
            tensor.getBytes(bytes.baseAddress!, strides: strides, sliceOrigin: zero, sliceDimensions: tensor.dimensions)
        }
        try data.write(to: directory.appendingPathComponent(name + ".f16"))
    }
}

func coreML(package: URL, directory: URL, warmup: Int, runs: Int) throws {
    let compiled = try MLModel.compileModel(at: package)
    defer { try? FileManager.default.removeItem(at: compiled) }
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndGPU
    let model = try MLModel(contentsOf: compiled, configuration: config)
    let desc = model.modelDescription
    guard Set(desc.inputDescriptionsByName.keys) == ["img0", "img1"],
          Set(desc.outputDescriptionsByName.keys) == ["flow", "mask"] else {
        throw CheckError("Unexpected Core ML bindings")
    }
    var inputs: [String: MLMultiArray] = [:]
    var outputs: [String: MLMultiArray] = [:]
    for (name, feature) in desc.inputDescriptionsByName.merging(desc.outputDescriptionsByName, uniquingKeysWith: { a, _ in a }) {
        guard let constraint = feature.multiArrayConstraint, constraint.dataType == .float16 else {
            throw CheckError("Expected FP16 tensor: \(name)")
        }
        let array = try MLMultiArray(shape: constraint.shape, dataType: .float16)
        if name == "img0" || name == "img1" {
            let input = try Data(contentsOf: directory.appendingPathComponent(name + ".f16"))
            guard input.count == 2 * array.count else { throw CheckError("Input size mismatch: \(name)") }
            _ = array.withUnsafeMutableBytes { buffer, _ in input.copyBytes(to: buffer) }
            inputs[name] = array
        } else {
            outputs[name] = array
        }
    }
    let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
    let options = MLPredictionOptions()
    options.outputBackings = outputs
    var samples: [Double] = []
    var last: (any MLFeatureProvider)?
    for index in 0..<(warmup + runs) {
        try autoreleasepool {
            let start = DispatchTime.now().uptimeNanoseconds
            last = try model.prediction(from: provider, options: options)
            if index >= warmup { samples.append(milliseconds(since: start)) }
        }
    }
    try report(wall: samples, gpu: [])
    for (name, backing) in outputs {
        guard let value = last?.featureValue(for: name)?.multiArrayValue else {
            throw CheckError("Missing output: \(name)")
        }
        let packed = try MLMultiArray(shape: backing.shape, dataType: .float16)
        value.transfer(to: packed)
        try packed.withUnsafeBytes { bytes in
            try Data(bytes).write(to: directory.appendingPathComponent(name + ".f16"))
        }
    }
}

do {
    let args = CommandLine.arguments
    guard args.count == 3 || args.count == 5 else {
        throw CheckError("Usage: verify_metal <package> <fixture directory> [warmups runs]")
    }
    let warmup = args.count == 5 ? Int(args[3]) : 0
    let runs = args.count == 5 ? Int(args[4]) : 1
    guard let warmup, warmup >= 0, let runs, runs > 0 else { throw CheckError("Invalid sample counts") }
    let package = URL(fileURLWithPath: args[1]), directory = URL(fileURLWithPath: args[2])
    switch package.pathExtension {
    case "mlpackage": try coreML(package: package, directory: directory, warmup: warmup, runs: runs)
    case "mtlpackage": try run(package: package, directory: directory, warmup: warmup, runs: runs)
    default: throw CheckError("Expected .mlpackage or .mtlpackage")
    }
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}

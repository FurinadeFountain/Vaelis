import CoreVideo
import Foundation
import Metal
import Testing
import VaelisCore

@Test func interpolationPhases() {
    let cases: [(InterpolationMultiplier, [Float])] = [
        (.x2, [0.5]), (.x3, [1.0 / 3, 2.0 / 3]), (.x4, [0.25, 0.5, 0.75]),
    ]
    for (multiplier, expected) in cases {
        #expect(multiplier.timesteps == expected)
        #expect(multiplier.generatedFramesPerInterval == expected.count)
    }
}

@Test func cadenceDecisionSceneCut() {
    let ordinary = CadenceDecision(mode: .fps40In120, isDuplicateOfPrevious: false,
                                   lumaMeanAbsDiff: 0.1, shouldInterpolate: true)
    let cut = CadenceDecision(mode: .fps40In120, isDuplicateOfPrevious: false,
                              lumaMeanAbsDiff: 0.9, shouldInterpolate: false, isSceneCut: true)
    #expect(!ordinary.isSceneCut)
    #expect(cut.isSceneCut)
}

@Test func fortyIn120CadenceCoding() throws {
    let data = try JSONEncoder().encode(CadenceMode.fps40In120)
    #expect(try JSONDecoder().decode(String.self, from: data) == "fps40In120")
    #expect(try JSONDecoder().decode(CadenceMode.self, from: data) == .fps40In120)
}

@Test func hudMaskRectClampsOnConstructionAndDecoding() throws {
    let rect = HUDMaskRect(x: -0.25, y: 0.75, width: 0.75, height: 0.5)
    #expect([rect.x, rect.y, rect.width, rect.height] == [0, 0.75, 0.5, 0.25])
    let decoder = JSONDecoder()
    let outside = Data(#"{"x":-0.25,"y":0.75,"width":0.75,"height":0.5}"#.utf8)
    #expect(try decoder.decode(HUDMaskRect.self, from: outside) == rect)
    let encoded = try JSONEncoder().encode(rect)
    #expect(try decoder.decode(HUDMaskRect.self, from: encoded) == rect)
}

@Test func flowScaleRoundTrips() throws {
    for scale in [FlowScale.quarter, .third, .threeEighths, .half] {
        let data = try JSONEncoder().encode(scale)
        #expect(try JSONDecoder().decode(FlowScale.self, from: data) == scale)
    }
    #expect(try JSONDecoder().decode(FlowScale.self, from: Data("0.25".utf8)) == .quarter)
    #expect(try JSONDecoder().decode(FlowScale.self, from: Data("0.5".utf8)) == .half)
}

@Test func alignedStaticShapes() throws {
    let cases: [(Int, Int, FlowScale, [Int])] = [
        (3840, 2160, .third, [1280, 720, 1280, 768]),
        (3840, 2160, .threeEighths, [1440, 810, 1472, 832]),
        (17, 9, .threeEighths, [7, 4, 64, 64]),
        (3840, 2160, .half, [1920, 1080, 1920, 1088]),
        (3840, 2160, .quarter, [960, 540, 960, 576]),
        (2560, 1440, .half, [1280, 720, 1280, 768]),
        (2560, 1440, .quarter, [640, 360, 640, 384]),
        (1920, 1080, .half, [960, 540, 960, 576]),
        (1920, 1080, .quarter, [480, 270, 512, 320]),
        (65, 1, .half, [33, 1, 64, 64]),
    ]
    for (width, height, scale, expected) in cases {
        let spec = try FlowModelSpec(width: width, height: height, scale: scale)
        let s = spec.shape
        #expect([s.contentWidth, s.contentHeight, s.paddedWidth, s.paddedHeight] == expected)
        #expect(spec.modelVersion == "RIFE v4.26")
    }
    #expect(throws: VaelisError.self) { try FlowScale.quarter.shape(width: 0, height: 2160) }
}

@Test func defaultAndExplicitColorRange() throws {
    #expect(ColorRangeMode.default == .videoRange)
    let device = try Metal4Context().device
    let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 8, height: 4, mipmapped: false)
    let texture = try #require(device.makeTexture(descriptor: descriptor))
    let frame = try CapturedFrame(texture: texture, presentationTimeNs: 10, captureHostTimeNs: 20, frameIndex: 3)
    #expect(frame.colorRange == .videoRange)
    #expect(frame.textures.first === texture)
    let full = try CapturedFrame(texture: texture, presentationTimeNs: 10, captureHostTimeNs: 20, frameIndex: 3, colorRange: .fullRange)
    #expect(full.colorRange == .fullRange)
}

@Test func runtimeMetal4Compiler() throws {
    let context = try Metal4Context()
    #expect(context.device.supportsFamily(.metal4))
    let library = try context.makeLibrary(source: """
        #include <metal_stdlib>
        using namespace metal;
        kernel void contract_probe(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            out[i] = i;
        }
        """, name: "contract-test")
    #expect(library.functionNames.contains("contract_probe"))
}

@Test func zeroCopyNV12PlaneLease() throws {
    let device = try Metal4Context().device
    var maybeCache: CVMetalTextureCache?
    try #require(CVMetalTextureCacheCreate(nil, nil, device, nil, &maybeCache) == kCVReturnSuccess)
    let cache = try #require(maybeCache)
    var maybeBuffer: CVPixelBuffer?
    let attributes: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true]
    try #require(CVPixelBufferCreate(nil, 64, 32, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                    attributes as CFDictionary, &maybeBuffer) == kCVReturnSuccess)
    let buffer = try #require(maybeBuffer)
    let views: [CVMetalTexture] = try [MTLPixelFormat.r8Unorm, .rg8Unorm].enumerated().map { plane, format in
        var result: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, buffer, nil, format,
            CVPixelBufferGetWidthOfPlane(buffer, plane), CVPixelBufferGetHeightOfPlane(buffer, plane), plane, &result)
        try #require(status == kCVReturnSuccess)
        return try #require(result)
    }
    let frame = try CapturedFrame(pixelBuffer: buffer, planeViews: views, presentationTimeNs: 10, captureHostTimeNs: 20, frameIndex: 1)
    #expect(frame.pixelBuffer === buffer)
    #expect(frame.textures[1] === CVMetalTextureGetTexture(views[1]))
    #expect(frame.pixelFormat == .nv12VideoRange420v && frame.colorRange == .videoRange)
    #expect(throws: VaelisError.self) {
        try CapturedFrame(pixelBuffer: buffer, planeViews: [views[0]], presentationTimeNs: 10, captureHostTimeNs: 20, frameIndex: 1)
    }
}

@Test func compilerErrorsCarryDiagnostics() throws {
    let context = try Metal4Context()
    do {
        _ = try context.makeLibrary(source: "kernel void broken( {", name: "broken-shader")
        Issue.record("Malformed shader unexpectedly compiled")
    } catch VaelisError.shaderCompilationFailed(let name, let diagnostics) {
        #expect(name == "broken-shader")
        #expect(diagnostics.contains("error:"))
    }
}

@Test func telemetryFormatting() {
    let snapshot = PipelineTelemetrySnapshot(
        captureFPS: 59.94, detectedCadence: .fps30In60, presentationFPS: 60,
        timings: .init(flowMs: 4, warpMs: 1.5, metalFXMs: 2.25, totalMs: 7.5), droppedFrames: 3,
        width: 3840, height: 2160, drawableWidth: 5120, drawableHeight: 2880,
        pixelFormat: .nv12VideoRange420v, colorRange: .videoRange, flowBackend: .coreMLANE(.cpuAndNeuralEngine),
        modelVersion: "RIFE v4.26", flowScale: .half, scalerPath: "MTL4FXSpatialScaler"
    )
    #expect(snapshot.description ==
        "capture=59.94fps cadence=fps30In60 present=60.00fps flow=4.00ms warp=1.50ms metalfx=2.25ms total=7.50ms dropped=3 " +
        "input=3840x2160:420v:videoRange drawable=5120x2880 backend=coreMLANE/cpuAndNeuralEngine model=RIFE v4.26 scale=0.5 scaler=MTL4FXSpatialScaler")
    #expect(abs(snapshot.timings.computeMs - 7.75) < 0.001)
    #expect(abs(snapshot.budgetMs - 33.333) < 0.01)
    #expect(abs(snapshot.budgetLoad - (7.75 / 33.333)) < 0.001)
}

@Test func telemetryBudgetAdaptsToCadenceAndPassthrough() {
    let interp120 = PipelineTelemetrySnapshot(
        captureFPS: 60, detectedCadence: .fps60Native, presentationFPS: 120,
        timings: .init(flowMs: 6.0, warpMs: 0.4, metalFXMs: 1.2, totalMs: 14.0), droppedFrames: 0,
        width: 3840, height: 2160, drawableWidth: 5120, drawableHeight: 2880,
        pixelFormat: .nv12VideoRange420v, colorRange: .videoRange, flowBackend: .coreMLANE(.cpuAndGPU),
        modelVersion: "rife_v426", flowScale: .quarter, scalerPath: "MTL4FXSpatialScaler",
        sourceContentFPS: 60, interpolatedFPS: 60, targetFPS: 120, queueDepth: 2
    )
    #expect(abs(interp120.budgetMs - 16.667) < 0.01)
    #expect(abs(interp120.timings.computeMs - 7.6) < 0.001)
    #expect(interp120.sourceContentFPS == 60 && interp120.interpolatedFPS == 60 && interp120.targetFPS == 120 && interp120.queueDepth == 2)

    let pass60 = PipelineTelemetrySnapshot(
        captureFPS: 60, detectedCadence: .unknown, presentationFPS: 60,
        timings: .init(flowMs: 0, warpMs: 0, metalFXMs: 1.4, totalMs: 2.1), droppedFrames: 0,
        width: 3840, height: 2160, drawableWidth: 5120, drawableHeight: 2880,
        pixelFormat: .nv12VideoRange420v, colorRange: .videoRange, flowBackend: .passthrough,
        modelVersion: "none", flowScale: .quarter, scalerPath: "MTL4FXSpatialScaler",
        sourceContentFPS: 60, interpolatedFPS: 0, targetFPS: 60, queueDepth: 1
    )
    #expect(abs(pass60.budgetMs - 16.667) < 0.01)
    #expect(abs(pass60.budgetLoad - (1.4 / 16.667)) < 0.001)
}

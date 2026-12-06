import Metal
import VaelisCore

public actor GPUCadenceDetector: CadenceDetector {
    private let gpu: CaptureGPU
    private let sceneCutThreshold: Double
    private let sceneCutChangedRatio: Double
    private let duplicateThreshold: Double
    private let rejectQuantizationNoise: Bool
    private var mode = CadenceMode.unknown
    private var duplicateRun = 0
    private var previousDuplicateRun = 0
    private var completedTriplets = 0
    private var distinctRun = 0
    private var lastSlot: (index: UInt64, presentation: UInt64, acquisition: UInt64)?
    private var lastSlotDuration: Double?
    private var generation: UInt64 = 0

    public init(context: Metal4Context, sceneCutThreshold: Double = 0.22, sceneCutChangedRatio: Double = 0.45) throws {
        try self.init(context: context, threshold: 0.001, rejectQuantizationNoise: true,
                      sceneCutThreshold: sceneCutThreshold, sceneCutChangedRatio: sceneCutChangedRatio)
    }

    /// An explicitly supplied threshold retains strict raw-MAD semantics.
    public init(context: Metal4Context, duplicateThreshold: Double, sceneCutThreshold: Double = 0.22,
                sceneCutChangedRatio: Double = 0.45) throws {
        try self.init(context: context, threshold: duplicateThreshold, rejectQuantizationNoise: false,
                      sceneCutThreshold: sceneCutThreshold, sceneCutChangedRatio: sceneCutChangedRatio)
    }

    private init(context: Metal4Context, threshold duplicateThreshold: Double, rejectQuantizationNoise: Bool,
                 sceneCutThreshold: Double, sceneCutChangedRatio: Double) throws {
        self.rejectQuantizationNoise = rejectQuantizationNoise
        guard (0..<1).contains(duplicateThreshold) else {
            throw VaelisError.invalidFrame("Duplicate threshold must be in [0, 1)")
        }
        guard (0...1).contains(sceneCutThreshold), (0...1).contains(sceneCutChangedRatio) else {
            throw VaelisError.invalidFrame("Scene cut thresholds must be in [0, 1]")
        }
        self.sceneCutThreshold = sceneCutThreshold
        self.sceneCutChangedRatio = sceneCutChangedRatio
        gpu = try CaptureGPU(context: context, kernel: "captureDifference")
        self.duplicateThreshold = duplicateThreshold
    }

    public func reset() {
        generation &+= 1
        mode = .unknown
        lastSlot = nil
        lastSlotDuration = nil
        clearPatternEvidence()
    }

    private func clearPatternEvidence() {
        distinctRun = 0
        duplicateRun = 0
        previousDuplicateRun = 0
        completedTriplets = 0
    }

    private static let first = CadenceDecision(mode: .unknown, isDuplicateOfPrevious: false,
                                               lumaMeanAbsDiff: 0, shouldInterpolate: false)

    private func beginSequence(at frame: CapturedFrame) -> CadenceDecision {
        reset()
        lastSlot = (frame.frameIndex, frame.presentationTimeNs, frame.captureHostTimeNs)
        return Self.first
    }

    public func evaluate(previous: CapturedFrame?, current: CapturedFrame) async throws -> CadenceDecision {
        guard let previous, let lastSlot,
              previous.frameIndex == lastSlot.index, previous.presentationTimeNs == lastSlot.presentation,
              previous.captureHostTimeNs == lastSlot.acquisition, previous.frameIndex < UInt64.max,
              current.frameIndex == previous.frameIndex + 1,
              current.presentationTimeNs > previous.presentationTimeNs,
              current.width == previous.width, current.height == previous.height,
              current.pixelFormat == previous.pixelFormat, current.colorRange == previous.colorRange,
              current.captureShaderLayout == previous.captureShaderLayout else {
            return beginSequence(at: current)
        }
        let width = current.width, height = current.height
        let duration = Double(current.presentationTimeNs - previous.presentationTimeNs)
        // A source can jump forward in media time without its delegate receiving
        // didDrop. A missing capture slot is not evidence of new content.
        if let prior = lastSlotDuration, duration > prior * 1.5 || duration < prior / 1.5 {
            return beginSequence(at: current)
        }
        let params = SIMD4(current.captureShaderLayout, current.colorRange == .fullRange ? 1 : 0, UInt32(width), UInt32(height))
        let workers = min(65_536, ((width * height + 255) / 256) * 256)
        let epoch = generation
        let submission = try await gpu.dispatch(textures: [previous.textures[0], current.textures[0]],
                                   parameters: params, inputs: [previous, current],
                                   grid: .init(width: workers, height: 1, depth: 1), group: .init(width: 256, height: 1, depth: 1), reduce: true)
        // A reset during GPU execution invalidates this entire observation.
        guard epoch == generation else { return Self.first }
        lastSlotDuration = duration
        let measured = Double(submission.result.x)
        // Parallel floating-point summation may round slightly above one.
        let difference = min(1, measured)
        self.lastSlot = (current.frameIndex, current.presentationTimeNs, current.captureHostTimeNs)
        let changedRatio = Double(submission.result.w)
        if difference >= 0.35 || (difference >= sceneCutThreshold && changedRatio >= sceneCutChangedRatio) {
            clearPatternEvidence()
            return CadenceDecision(mode: mode, isDuplicateOfPrevious: false, lumaMeanAbsDiff: difference,
                                   shouldInterpolate: false, isSceneCut: true)
        }
        // Decode jitter can exceed the strict MAD threshold even when no
        // content moved. Require both sign cancellation and negligible energy
        // above two video luma codes; coherent fades and sparse high-contrast
        // motion must still count as distinct even with the same global MAD.
        // A signed/absolute ratio <= 0.6 requires at least one fifth of
        // the measured change to have each sign (after local reduction).
        let noiseLike = rejectQuantizationNoise && difference <= 2.1 / 219
            && Double(submission.result.y) <= difference * 0.6
            && Double(submission.result.z) <= duplicateThreshold * 0.25
        let duplicate = difference <= duplicateThreshold || noiseLike
        distinctRun = duplicate ? 0 : min(3, distinctRun + 1)
        if duplicate {
            duplicateRun = min(3, duplicateRun + 1)
        } else {
            // Close a run only at the next distinct frame: a still can have
            // two duplicates initially, but does not form repeated triplets.
            previousDuplicateRun = duplicateRun
            completedTriplets = duplicateRun == 2 ? min(2, completedTriplets + 1) : 0
            duplicateRun = 0
        }
        // Repeated still images supply no evidence of *which* content cadence
        // produced them. Keep the previous lock until a competing pattern wins.
        if distinctRun == 3 {
            mode = .fps60Native
        } else if completedTriplets == 2 {
            mode = .fps40In120
        } else if duplicateRun == 1 && previousDuplicateRun == 1 {
            mode = .fps30In60
        }
        return CadenceDecision(mode: mode, isDuplicateOfPrevious: duplicate, lumaMeanAbsDiff: difference,
                               shouldInterpolate: !duplicate)
    }
}


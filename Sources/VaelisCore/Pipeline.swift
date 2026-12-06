public enum CadenceMode: String, Sendable, Codable {
    case fps30In60, fps40In120, fps60Native, unknown
}

public struct CadenceDecision: Sendable {
    public let mode: CadenceMode
    public let isDuplicateOfPrevious: Bool
    public let isSceneCut: Bool
    public let lumaMeanAbsDiff: Double
    public let shouldInterpolate: Bool

    public init(mode: CadenceMode, isDuplicateOfPrevious: Bool, lumaMeanAbsDiff: Double,
                shouldInterpolate: Bool, isSceneCut: Bool = false) {
        self.mode = mode
        self.isDuplicateOfPrevious = isDuplicateOfPrevious
        self.isSceneCut = isSceneCut
        self.lumaMeanAbsDiff = lumaMeanAbsDiff
        self.shouldInterpolate = shouldInterpolate
    }
}

public enum InterpolationMultiplier: Int, CaseIterable, Codable, Sendable {
    case x2 = 2
    case x3 = 3
    case x4 = 4

    /// Normalized interpolation phases in (0, 1) ordered chronologically between previous (0) and current (1).
    public var timesteps: [Float] {
        switch self {
        case .x2: [0.5]
        case .x3: [1.0 / 3.0, 2.0 / 3.0]
        case .x4: [0.25, 0.5, 0.75]
        }
    }

    public var generatedFramesPerInterval: Int { rawValue - 1 }
}

public enum DisplayPacingMode: String, CaseIterable, Codable, Sendable {
    case fixed
    case adaptiveSync
}

public protocol FrameSource: Sendable {
    func start() async throws
    func nextFrame() async throws -> CapturedFrame?
    func stop() async
}

public protocol CadenceDetector: Sendable {
    func evaluate(previous: CapturedFrame?, current: CapturedFrame) async throws -> CadenceDecision
    func reset() async
}

public protocol FlowEstimator: Sendable {
    var backend: FlowBackend { get }
    var spec: FlowModelSpec { get }
    func estimate(previous: CapturedFrame, current: CapturedFrame) async throws -> FlowEstimate
}

public protocol FrameWarper: Sendable {
    func midpoint(previous: CapturedFrame, current: CapturedFrame, estimate: FlowEstimate) async throws -> CapturedFrame
}

public protocol DisplayPresenter: Sendable {
    func present(_ frame: CapturedFrame, telemetry: PipelineTelemetrySnapshot) async throws
}

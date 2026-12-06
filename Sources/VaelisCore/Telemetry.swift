import Foundation

/// Fractions of valid (unpadded) model-grid cells for one source pair.
public struct FlowHealthMetrics: Sendable, Equatable {
    public let extremeMotionFraction, collapseFraction: Float

    public init(extremeMotionFraction: Float, collapseFraction: Float) {
        self.extremeMotionFraction = extremeMotionFraction
        self.collapseFraction = collapseFraction
    }
}

public struct FrameTimings: Sendable {
    public let flowMs, warpMs, metalFXMs, totalMs: Double

    public let flowHealth: FlowHealthMetrics?

    /// Sum of active GPU/ANE stage durations (excluding VSync queue wait).
    public var computeMs: Double { flowMs + warpMs + metalFXMs }

    /// Total is measured end-to-end; individual stages can overlap.
    public init(flowMs: Double, warpMs: Double, metalFXMs: Double, totalMs: Double, flowHealth: FlowHealthMetrics? = nil) {
        self.flowHealth = flowHealth
        self.flowMs = flowMs
        self.warpMs = warpMs
        self.metalFXMs = metalFXMs
        self.totalMs = totalMs
    }
}

public struct PipelineTelemetrySnapshot: Sendable, CustomStringConvertible {
    public let captureFPS, presentationFPS: Double
    public let sourceContentFPS, interpolatedFPS: Double
    public let targetFPS: Int
    public let queueDepth: Int
    public let detectedCadence: CadenceMode
    public let timings: FrameTimings
    public let droppedFrames: UInt64
    public let width, height, drawableWidth, drawableHeight: Int
    public let pixelFormat: PixelFormatKind
    public let colorRange: ColorRangeMode
    public let flowBackend: FlowBackend
    public let modelVersion: String
    public let flowScale: FlowScale
    public let scalerPath: String

    public init(
        captureFPS: Double, detectedCadence: CadenceMode, presentationFPS: Double,
        timings: FrameTimings, droppedFrames: UInt64,
        width: Int, height: Int, drawableWidth: Int, drawableHeight: Int,
        pixelFormat: PixelFormatKind, colorRange: ColorRangeMode,
        flowBackend: FlowBackend, modelVersion: String, flowScale: FlowScale, scalerPath: String,
        sourceContentFPS: Double = 0, interpolatedFPS: Double = 0, targetFPS: Int = 60, queueDepth: Int = 0
    ) {
        self.captureFPS = captureFPS
        self.sourceContentFPS = sourceContentFPS
        self.interpolatedFPS = interpolatedFPS
        self.targetFPS = targetFPS
        self.queueDepth = queueDepth
        self.detectedCadence = detectedCadence
        self.presentationFPS = presentationFPS
        self.timings = timings
        self.droppedFrames = droppedFrames
        self.width = width
        self.height = height
        self.drawableWidth = drawableWidth
        self.drawableHeight = drawableHeight
        self.pixelFormat = pixelFormat
        self.colorRange = colorRange
        self.flowBackend = flowBackend
        self.modelVersion = modelVersion
        self.flowScale = flowScale
        self.scalerPath = scalerPath
    }

    /// Per-batch processing budget in milliseconds for load/pressure indicators.
    public var budgetMs: Double {
        switch flowBackend {
        case .passthrough, .identitySynthetic:
            return targetFPS >= 119 ? 8.333 : 16.667
        case .metal4ML, .coreMLANE, .aneHybrid:
            switch detectedCadence {
            case .fps30In60: return 33.333
            case .fps40In120: return 25
            case .fps60Native: return 16.667
            case .unknown: return targetFPS >= 119 ? 16.667 : 33.333
            }
        }
    }

    /// Active GPU/ANE processing pressure as a fraction of the current budget (0.0 ... unbounded).
    public var budgetLoad: Double {
        guard budgetMs > 0 else { return 0 }
        return max(0, timings.computeMs / budgetMs)
    }

    public var description: String {
        let units: String
        switch flowBackend {
        case .aneHybrid: units = "ANE+Metal"
        case .metal4ML: units = "metal4ML/GPU"
        case .coreMLANE(let selection): units = "coreMLANE/\(selection.rawValue)"
        case .identitySynthetic: units = "identitySynthetic"
        case .passthrough: units = "passthrough"
        }
        func fixed(_ value: Double) -> String {
            String(format: "%.2f", locale: Locale(identifier: "en_US_POSIX"), value)
        }
        return [
            "capture=\(fixed(captureFPS))fps", "cadence=\(detectedCadence.rawValue)",
            "present=\(fixed(presentationFPS))fps", "flow=\(fixed(timings.flowMs))ms",
            "warp=\(fixed(timings.warpMs))ms", "metalfx=\(fixed(timings.metalFXMs))ms",
            "total=\(fixed(timings.totalMs))ms", "dropped=\(droppedFrames)",
            "input=\(width)x\(height):\(pixelFormat.rawValue):\(colorRange.rawValue)",
            "drawable=\(drawableWidth)x\(drawableHeight)", "backend=\(units)",
            "model=\(modelVersion)", "scale=\(flowScale.rawValue)", "scaler=\(scalerPath)",
        ].joined(separator: " ")
    }
}

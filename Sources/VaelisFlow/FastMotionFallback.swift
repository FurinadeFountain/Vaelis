import VaelisCore

/// One decision per source interval, in presentation order.
public struct FastMotionFallbackController: Sendable {
    private let enterCollapse, exitCollapse, enterExtreme, exitExtreme: Float
    private let minHoldIntervals: Int
    private var active = false
    private var remaining = 0

    public init(enterCollapse: Float = 0.15, exitCollapse: Float = 0.08,
                enterExtreme: Float = 0.35, exitExtreme: Float = 0.22, minHoldIntervals: Int = 2) {
        precondition(0 <= exitCollapse && exitCollapse < enterCollapse && enterCollapse <= 1)
        precondition(0 <= exitExtreme && exitExtreme < enterExtreme && enterExtreme <= 1)
        precondition(minHoldIntervals >= 1)
        self.enterCollapse = enterCollapse
        self.exitCollapse = exitCollapse
        self.enterExtreme = enterExtreme
        self.exitExtreme = exitExtreme
        self.minHoldIntervals = minHoldIntervals
    }

    public mutating func shouldFallback(metrics: FlowHealthMetrics) -> Bool {
        if metrics.collapseFraction >= enterCollapse || metrics.extremeMotionFraction >= enterExtreme {
            active = true
            remaining = minHoldIntervals - 1 // This interval is the first held original.
        } else if remaining > 0 {
            remaining -= 1
        } else if metrics.collapseFraction <= exitCollapse && metrics.extremeMotionFraction <= exitExtreme {
            active = false
        }
        return active
    }

    public mutating func reset() {
        active = false
        remaining = 0
    }
}

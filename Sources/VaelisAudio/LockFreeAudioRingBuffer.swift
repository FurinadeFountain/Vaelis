import Synchronization

public enum AudioDownmixMode: Int, Sendable, CaseIterable {
    case stereoCh12, stereoCh34, downmix4To2, monoSum

    @inline(__always)
    func mix(_ frame: UnsafePointer<Float>, channels: Int) -> SIMD2<Float> {
        let stereo = SIMD2(frame[0], frame[channels == 1 ? 0 : 1])
        switch self {
        case .stereoCh12: return stereo
        case .stereoCh34: return channels >= 4 ? SIMD2(frame[2], frame[3]) : stereo
        case .downmix4To2:
            // Unity gain for correlated, full-scale dual stereo (no limiter or clipping).
            return channels >= 4 ? (stereo + SIMD2(frame[2], frame[3])) * 0.5 : stereo
        case .monoSum:
            var sum: Float = 0
            for i in 0..<channels { sum += frame[i] }
            return SIMD2(repeating: sum / Float(channels))
        }
    }
}

public enum AudioVideoTiming: Sendable, Equatable {
    case passthrough, fps30To60, fps30To120, fps40To120, fps60To120

    func measuredLatency(_ milliseconds: Double) -> Double {
        self != .passthrough && milliseconds.isFinite ? min(80, max(0, milliseconds)) : 0
    }

    static func trim(_ milliseconds: Double) -> Double {
        milliseconds.isFinite ? min(120, max(-30, milliseconds)) : 0
    }

    public func delayMs(pipelineLatencyMs: Double = 0, manualTrimMs: Double = 0) -> Double {
        let base: Double = switch self {
        case .passthrough: 0
        case .fps30To60, .fps30To120: 1000 / 30.0
        case .fps40To120: 1000 / 40.0
        case .fps60To120: 1000 / 60.0
        }
        return max(0, base + measuredLatency(pipelineLatencyMs) + Self.trim(manualTrimMs))
    }
}

/// Exactly one input callback calls write and one output callback calls render. Each owns
/// its local DSP state. A release-store publishes completed frames; the converse handoff
/// prevents the writer from reusing a slot until interpolation has finished reading it.
public final class LockFreeAudioRingBuffer: @unchecked Sendable {
    public let sampleRate: Double
    public let capacity: Int
    private let samples: UnsafeMutablePointer<SIMD2<Float>>
    private let generations: UnsafeMutablePointer<UInt32>
    private let readCursor = Atomic<Int>(0)
    private let writeCursor = Atomic<Int>(0)
    private let targetFrames = Atomic<Int>(0)
    private let mode = Atomic<Int>(AudioDownmixMode.stereoCh12.rawValue)
    private let level = Atomic<Float>(1)
    private let mute = Atomic<Bool>(false)
    private let underrunCount = Atomic<UInt64>(0)
    private let overrunCount = Atomic<UInt64>(0)
    private let measuredFrames = Atomic<Int>(0)
    private let leftPeak = Atomic<Float>(0)
    private let rightPeak = Atomic<Float>(0)
    // Producer-only state.
    private var generation: UInt32 = 0
    private var lastMode = AudioDownmixMode.stereoCh12
    // Consumer-only state (also accessible when output is stopped).
    private var phase = 0.0
    private var filteredError = 0.0
    private var integralError = 0.0
    private var primed = false
    private var gain: Float = 0
    private var lastSource = SIMD2<Float>.zero
    private var fadeOrigin = SIMD2<Float>.zero
    private var fadeRemaining = 0
    private var previousGeneration: UInt32?
    private let fadeFrames = 64

    public init(sampleRate: Double = 48_000, capacity: Int = 32_768) {
        precondition(sampleRate.isFinite && sampleRate > 0 && capacity >= 4 && capacity.nonzeroBitCount == 1)
        self.sampleRate = sampleRate
        self.capacity = capacity
        // At most one capacity of unread frames ahead of readCursor; retain one
        // more behind it for delay taps. The producer never touches that history
        // until the consumer's release-store moves the boundary forward.
        samples = .allocate(capacity: capacity * 2)
        generations = .allocate(capacity: capacity * 2)
        samples.initialize(repeating: .zero, count: capacity * 2)
        generations.initialize(repeating: 0, count: capacity * 2)
    }

    deinit {
        samples.deinitialize(count: capacity * 2)
        generations.deinitialize(count: capacity * 2)
        samples.deallocate()
        generations.deallocate()
    }

    public var downmixMode: AudioDownmixMode {
        get { AudioDownmixMode(rawValue: mode.load(ordering: .relaxed))! }
        set { mode.store(newValue.rawValue, ordering: .relaxed) }
    }
    public var volume: Float {
        get { level.load(ordering: .relaxed) }
        set { if newValue.isFinite { level.store(min(1.5, max(0, newValue)), ordering: .relaxed) } }
    }
    public var isMuted: Bool {
        get { mute.load(ordering: .relaxed) }
        set { mute.store(newValue, ordering: .relaxed) }
    }
    public var targetDelayMs: Double {
        get { Double(targetFrames.load(ordering: .relaxed)) * 1000 / sampleRate }
        set {
            guard newValue.isFinite else { return }
            let frames = min(Double(capacity - 2), max(0, newValue * (sampleRate / 1000)))
            targetFrames.store(Int(frames.rounded()), ordering: .relaxed)
        }
    }
    /// Software delay (FIFO plus delay tap) after the last render; excludes device/transport latency.
    public var currentDelayMs: Double { Double(measuredFrames.load(ordering: .relaxed)) * 1000 / sampleRate }
    public var underruns: UInt64 { underrunCount.load(ordering: .relaxed) }
    public var overruns: UInt64 { overrunCount.load(ordering: .relaxed) }
    public var peakLevelL: Float { leftPeak.load(ordering: .relaxed) }
    public var peakLevelR: Float { rightPeak.load(ordering: .relaxed) }

    /// Interleaved native Float32, in device channel order. Never overwrite unread data.
    @discardableResult
    public func write(_ input: UnsafePointer<Float>, frames: Int, channels: Int) -> Bool {
        guard frames > 0, channels > 0 else { return frames == 0 }
        let start = writeCursor.load(ordering: .relaxed)
        let used = start &- readCursor.load(ordering: .acquiring)
        guard frames <= capacity - used else {
            overrunCount.wrappingAdd(1, ordering: .relaxed)
            generation &+= 1
            return false
        }
        let downmix = downmixMode
        if downmix != lastMode { generation &+= 1; lastMode = downmix }
        for i in 0..<frames {
            let slot = (start &+ i) & (2 * capacity - 1)
            samples[slot] = downmix.mix(input.advanced(by: i * channels), channels: channels)
            generations[slot] = generation
        }
        writeCursor.store(start &+ frames, ordering: .releasing)
        return true
    }

    /// Consumer thread only, on the first render after an output change. The producer
    /// can keep capturing while the system switches its default output.
    func discardQueuedAudio() {
        readCursor.store(writeCursor.load(ordering: .acquiring), ordering: .releasing)
        measuredFrames.store(0, ordering: .relaxed)
        phase = 0
        filteredError = 0
        integralError = 0
        primed = false
        gain = 0
        lastSource = .zero
        previousGeneration = nil
        fadeRemaining = 0
        history = 0
        startupReserve = nil
        blendRemaining = 0
    }

    // All tap/servo state belongs to the sole consumer. Crossfade fixed-delay
    // reads on a cadence change; only the independent clock servo changes pitch.
    private var history = 0
    private var startupReserve: Int?
    private var tap = 0
    private var oldTap = 0
    private var blendRemaining = 0
    private var blendLength = 1
    private var oldGeneration: UInt32?

    @inline(__always)
    private func sample(at slot: Int, generation: UInt32, ahead: Int, delayTap: Int) -> SIMD2<Float> {
        let first = samples[slot]
        guard phase > 0, ahead >= 2 else { return first }
        let mask = 2 * capacity - 1
        let next = (slot + 1) & mask
        guard generations[next] == generation else { return first }
        let second = samples[next]
        let t = Float(phase)
        let prev = (slot - 1) & mask
        let next2 = (slot + 2) & mask
        guard ahead >= 3, history > delayTap,
              generations[prev] == generation, generations[next2] == generation else {
            return first + (second - first) * t
        }
        // Hermite polynomial with centered (Catmull–Rom) endpoint slopes.
        let m0 = (second - samples[prev]) * 0.5
        let m1 = (samples[next2] - first) * 0.5
        let delta = second - first
        return first + t * (m0 + t * ((3 * delta - 2 * m0 - m1) + t * (m0 + m1 - 2 * delta)))
    }

    /// Unity slope up to -0.45 dBFS; a continuous, unity-slope knee above it
    /// approaches full scale without hard clipping boosted or correlated peaks.
    @inline(__always)
    private func softLimit(_ value: Float) -> Float {
        let magnitude = abs(value)
        guard magnitude > 0.95 else { return value }
        let excess = magnitude - 0.95
        let limited: Float = 0.95 + 0.05 * (excess / (0.05 + excess))
        return value < 0 ? -limited : limited
    }

    /// Writes every sample, including silence during priming. reserveFrames is an optional
    /// lower bound in source frames for independent HAL clock domains and callback jitter.
    public func render(into output: UnsafeMutablePointer<Float>, frames: Int, outputRate: Double,
                       reserveFrames: Int = 0, mono: Bool = false) {
        guard frames > 0 else { return }
        precondition(outputRate.isFinite && outputRate > 0)
        let published = writeCursor.load(ordering: .acquiring)
        var cursor = readCursor.load(ordering: .relaxed)
        var available = published &- cursor
        let nominal = sampleRate / outputRate
        let needed = Int((Double(frames) * nominal).rounded(.up))
        let target = min(max(0, capacity - needed - 2), max(targetFrames.load(ordering: .relaxed), reserveFrames))
        // Without an explicit HAL reserve, keep up to two startup periods of
        // an already requested delay available for publisher jitter.
        if startupReserve == nil { startupReserve = min(2 * needed, max(0, capacity - 2 * needed), target) }
        let reserve = min(target, reserveFrames > 0 ? reserveFrames : (startupReserve ?? 0))
        let requestedTap = target - reserve
        // Prime only the live FIFO. A long presentation delay fills its history
        // while we consume; waiting for the entire delay in the FIFO can deadlock
        // when the next producer block cannot fit the remaining free slots.
        if !primed && available >= needed + reserve {
            let skipped = available - (needed + reserve)
            cursor = cursor &+ skipped
            history = min(capacity, history + skipped)
            available -= skipped
            primed = true
            tap = requestedTap
            blendRemaining = 0
            previousGeneration = nil
            beginFade()
        } else if primed, blendRemaining == 0, requestedTap != tap, history >= requestedTap {
            oldTap = tap
            oldGeneration = previousGeneration
            previousGeneration = nil
            tap = requestedTap
            blendLength = max(1, Int(0.008 * outputRate))
            blendRemaining = blendLength
        }
        // Regulate the residual queue after a nominal pull, not its callback-size sawtooth.
        // The low-pass rejects arrival jitter. The correction is bounded to five per mille.
        let error = Double(available - needed - reserve)
        let dt = Double(frames) / outputRate
        // With Kp=4/s, Ki=0.25/s² and a 50 ms proportional low-pass, the
        // 128/48k discrete poles are 0.96048, 0.98579, 0.99983 (no ringing).
        // The former 150 ms filter introduces a complex pole pair at these gains.
        if primed {
            filteredError += min(1, dt / 0.05) * (error - filteredError)
            integralError = min(0.002, max(-0.002, integralError + error * dt / (4 * sampleRate)))
        }
        let correction = min(0.005, max(-0.005, filteredError / (0.25 * sampleRate) + integralError))
        let step = nominal * (1 + correction)
        let targetGain = isMuted ? Float(0) : volume
        let gainStep = Float(1 / max(1, 0.003 * outputRate))
        var peak = SIMD2<Float>.zero

        for i in 0..<frames {
            var source = SIMD2<Float>.zero
            if primed {
                let remaining = published &- cursor
                let nextPhase = phase + step
                let advance = Int(nextPhase)
                if remaining >= max(1, advance) {
                    if history >= tap {
                        let slot = (cursor &- tap) & (2 * capacity - 1)
                        let segment = generations[slot]
                        if previousGeneration != segment && (previousGeneration != nil || blendRemaining == 0) {
                            beginFade()
                        }
                        previousGeneration = segment
                        source = sample(at: slot, generation: segment, ahead: remaining + tap, delayTap: tap)
                    }
                    if blendRemaining > 0 {
                        var old = SIMD2<Float>.zero
                        if history >= oldTap {
                            let oldSlot = (cursor &- oldTap) & (2 * capacity - 1)
                            let generation = generations[oldSlot]
                            if let oldGeneration, oldGeneration != generation { beginFade() }
                            oldGeneration = generation
                            old = sample(at: oldSlot, generation: generation, ahead: remaining + oldTap, delayTap: oldTap)
                        }
                        source += (old - source) * (Float(blendRemaining) / Float(blendLength))
                        blendRemaining -= 1
                    }
                    phase = nextPhase - Double(advance)
                    cursor = cursor &+ advance
                    history = min(capacity, history + advance)
                } else {
                    underrunCount.wrappingAdd(1, ordering: .relaxed)
                    primed = false
                    phase = 0
                    filteredError = 0
                    integralError = 0
                    beginFade()
                }
            }
            if fadeRemaining > 0 {
                source += (fadeOrigin - source) * (Float(fadeRemaining) / Float(fadeFrames))
                fadeRemaining -= 1
            }
            lastSource = source
            gain += min(gainStep, max(-gainStep, targetGain - gain))
            let pair = SIMD2(softLimit(source.x * gain), softLimit(source.y * gain))
            if mono {
                output[i] = (pair.x + pair.y) * 0.5
            } else {
                output[i * 2] = pair.x
                output[i * 2 + 1] = pair.y
            }
            peak = SIMD2(max(peak.x, abs(pair.x)), max(peak.y, abs(pair.y)))
        }
        readCursor.store(cursor, ordering: .releasing)
        let effectiveTap = tap + (oldTap - tap) * blendRemaining / blendLength
        measuredFrames.store((published &- cursor) + (primed ? effectiveTap : 0), ordering: .relaxed)
        leftPeak.store(peak.x, ordering: .relaxed)
        rightPeak.store(peak.y, ordering: .relaxed)
    }

    private func beginFade() {
        fadeOrigin = lastSource
        fadeRemaining = fadeFrames
    }
}


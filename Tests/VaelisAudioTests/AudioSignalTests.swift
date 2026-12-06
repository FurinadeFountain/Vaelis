import Foundation
import Synchronization
import Testing
@testable import VaelisAudio

private func write(_ data: [Float], channels: Int, to ring: LockFreeAudioRingBuffer) -> Bool {
    data.withUnsafeBufferPointer { ring.write($0.baseAddress!, frames: data.count / channels, channels: channels) }
}

private func pull(_ ring: LockFreeAudioRingBuffer, frames: Int, rate: Double = 48_000, reserve: Int = 0) -> [Float] {
    var result = [Float](repeating: .nan, count: frames * 2)
    result.withUnsafeMutableBufferPointer {
        ring.render(into: $0.baseAddress!, frames: frames, outputRate: rate, reserveFrames: reserve)
    }
    return result
}

@Suite struct AudioSignalTests {
    @Test func piClockDriftServoHoldsSteadyStateUnder100PPMOffset() {
        let quantum = 128, callbacks = 22_500
        for ppm in [-100, 100] {
            let ring = LockFreeAudioRingBuffer(capacity: 2048)
            let reserve = 256
            ring.targetDelayMs = Double(reserve) / 48
            let input = [Float](repeating: 0.25, count: reserve)
            var output = [Float](repeating: 0, count: 2 * quantum)
            var maxTailError = 0.0, tailSum = 0.0
            var remainder = 0
            var allWritten = true
            input.withUnsafeBufferPointer { source in
                output.withUnsafeMutableBufferPointer { dest in
                    allWritten = ring.write(source.baseAddress!, frames: reserve, channels: 1)
                    for i in 0..<callbacks {
                        remainder += quantum * ppm
                        let count = quantum + remainder / 1_000_000
                        remainder %= 1_000_000
                        if !ring.write(source.baseAddress!, frames: count, channels: 1) { allWritten = false }
                        ring.render(into: dest.baseAddress!, frames: quantum, outputRate: 48_000, reserveFrames: reserve)
                        if i >= callbacks - 3750 { // Last ten seconds.
                            let error = ring.currentDelayMs - ring.targetDelayMs
                            maxTailError = max(maxTailError, abs(error))
                            tailSum += error
                        }
                    }
                }
            }
            print("Drift \(ppm) ppm: target \(ring.targetDelayMs) ms, final \(ring.currentDelayMs) ms, last 10 s mean error \(tailSum / 3750) ms, max error \(maxTailError) ms, underruns/overruns \(ring.underruns)/\(ring.overruns)")
            #expect(allWritten && ring.underruns == 0 && ring.overruns == 0)
            #expect(maxTailError < 0.5)
            // The proportional path alone needs a persistent 1.2-frame error at 100 ppm.
            #expect(abs(tailSum / 3750) < 0.5 / 48)
        }
    }

    @Test func cubicHermiteResamplingPreservesHighFrequencySine() {
        let rate = 44_100.0, ratio = 48_000 / rate
        let frames = 4096, reserve = 8
        let count = Int(ceil(Double(frames) * ratio)) + reserve
        let ring = LockFreeAudioRingBuffer(capacity: 8192)
        let omega = 2 * Double.pi * 10_000 / 48_000
        let input = (0..<count).map { Float(0.5 * sin(omega * Double($0))) }
        #expect(write(input, channels: 1, to: ring))
        let output = pull(ring, frames: frames, rate: rate, reserve: reserve)
        var cubicError = 0.0, linearError = 0.0
        let settled = 256..<frames
        for i in settled {
            let x = Double(i) * ratio
            let index = Int(x)
            let linear = Double(input[index]) + (x - Double(index)) * Double(input[index + 1] - input[index])
            let expected = 0.5 * sin(omega * x)
            cubicError += pow(Double(output[2 * i]) - expected, 2)
            linearError += pow(linear - expected, 2)
        }
        let cubicRMS = sqrt(cubicError / Double(settled.count))
        let linearRMS = sqrt(linearError / Double(settled.count))
        print("10 kHz at 48→44.1 kHz (0.5 peak): RMS error Hermite \(cubicRMS), linear \(linearRMS)")
        #expect(cubicRMS < 0.4 * linearRMS && ring.underruns == 0)

        // Changing downmix starts a new generation halfway through a fractional pull.
        let edge = LockFreeAudioRingBuffer(capacity: 2048)
        #expect(write([Float](repeating: -0.5, count: 512), channels: 1, to: edge))
        edge.downmixMode = .monoSum
        #expect(write([Float](repeating: 0.5, count: 512), channels: 1, to: edge))
        let transition = pull(edge, frames: 900, rate: rate, reserve: 1024 - Int(ceil(900 * ratio)))
        let boundary = Int(ceil(512 / ratio))
        #expect(transition[2 * (boundary - 1)] == -0.5 && transition[2 * boundary] == -0.5)
        for i in (boundary - 3)...(boundary + 65) {
            let step = transition[2 * i] - transition[2 * (i - 1)]
            #expect((0...Float(1.0 / 64)).contains(step))
        }
        #expect(transition.last == 0.5 && edge.underruns == 0)
    }

    @Test func fractionalReadAtPublishedEdgeIgnoresPreviousLap() {
        let ring = LockFreeAudioRingBuffer(capacity: 256)
        let stale = [Float](repeating: -0.75, count: 256)
        // Fill both physical halves with the same generation so generation
        // checks alone cannot distinguish stale samples from lookahead.
        for _ in 0..<2 {
            #expect(write(stale, channels: 1, to: ring))
            _ = pull(ring, frames: 256)
        }
        var input = [Float](repeating: 0, count: 128)
        input[127] = 0.5
        #expect(write(input, channels: 1, to: ring))
        let output = pull(ring, frames: 256, rate: 96_000)
        #expect(output[2 * 253] == 0.25) // Only two published taps: linear.
        #expect(output[2 * 255] == 0.5)  // Only one: hold, not a false underrun.
        #expect(ring.underruns == 0 && ring.overruns == 0)
    }

    @MainActor @Test func audioVideoTimingIncludes40To120AndPipelineLatencyDeadband() {
        #expect(AudioVideoTiming.fps40To120.delayMs() == 25)
        #expect(AudioVideoTiming.fps30To120.delayMs() == 1000 / 30.0)
        #expect(AudioVideoTiming.fps40To120.delayMs(pipelineLatencyMs: 1000) == 105)
        #expect(AudioVideoTiming.fps40To120.delayMs(pipelineLatencyMs: -5) == 25)
        #expect(AudioVideoTiming.fps40To120.delayMs(pipelineLatencyMs: .infinity, manualTrimMs: .nan) == 25)
        #expect(AudioVideoTiming.passthrough.delayMs(pipelineLatencyMs: 50) == 0)
        var now = 0.0
        let engine = CoreAudioPassthroughEngine(hardware: AudioHardwareBackend(), uptime: { now })
        engine.setVideoTiming(.fps60To120, pipelineLatencyMs: 0)
        #expect(engine.targetDelayMs == 0)
        engine.setVideoTiming(.fps60To120, pipelineLatencyMs: 9)
        let locked = 1000 / 60.0 + 9
        #expect(engine.targetDelayMs == locked)
        for i in 1...3600 {
            now = Double(i) / 60
            let jitter = 9 + 2 * sin(Double(i) * 0.05)
            engine.setVideoTiming(.fps60To120, pipelineLatencyMs: jitter)
            #expect(engine.targetDelayMs == locked)
        }
        // A real step moves the tap, but cannot move it again for five seconds.
        for _ in 0..<100 {
            now += 1 / 60.0
            engine.setVideoTiming(.fps60To120, pipelineLatencyMs: 25)
            if engine.targetDelayMs != locked { break }
        }
        let adjusted = engine.targetDelayMs
        #expect(adjusted >= locked + 5)
        for _ in 0..<299 {
            now += 1 / 60.0
            engine.setVideoTiming(.fps60To120, pipelineLatencyMs: 25)
        }
        #expect(engine.targetDelayMs == adjusted)
        now += 0.1
        engine.setVideoTiming(.fps60To120, pipelineLatencyMs: 25)
        #expect(engine.targetDelayMs >= adjusted + 5)
        let beforeTrim = engine.targetDelayMs
        engine.setVideoTiming(.fps60To120, pipelineLatencyMs: 0, manualTrimMs: 3)
        #expect(engine.targetDelayMs == beforeTrim + 3)
        engine.setVideoTiming(.passthrough, pipelineLatencyMs: 14)
        #expect(engine.targetDelayMs == 0)
        engine.setVideoTiming(.passthrough, manualTrimMs: 0.25)
        #expect(engine.targetDelayMs == 0.25)
    }

    @Test func channelMathAndFallback() {
        let frame: [Float] = [1, 0.75, -0.5, 0.25]
        frame.withUnsafeBufferPointer {
            let p = $0.baseAddress!
            #expect(AudioDownmixMode.stereoCh12.mix(p, channels: 4) == SIMD2(1, 0.75))
            #expect(AudioDownmixMode.stereoCh34.mix(p, channels: 4) == SIMD2(-0.5, 0.25))
            #expect(AudioDownmixMode.downmix4To2.mix(p, channels: 4) == SIMD2(0.25, 0.5))
            #expect(AudioDownmixMode.monoSum.mix(p, channels: 4) == SIMD2(repeating: 0.375))
            #expect(AudioDownmixMode.stereoCh34.mix(p, channels: 2) == SIMD2(1, 0.75))
            for mode in AudioDownmixMode.allCases {
                #expect(mode.mix(p, channels: 1) == SIMD2(repeating: 1))
            }
        }
    }

    @Test func volumeAndMuteRamp() {
        let ring = LockFreeAudioRingBuffer()
        let block = [Float](repeating: 0.5, count: 512)
        func cycle() -> [Float] {
            _ = write(block, channels: 2, to: ring)
            return pull(ring, frames: 256)
        }
        #expect(cycle().last == 0.5)
        ring.isMuted = true
        let muted = cycle()
        #expect(muted.first! > 0.49 && muted.last == 0)
        #expect(zip(muted, muted.dropFirst(2)).allSatisfy { $0 - $1 >= 0 && $0 - $1 < 0.008 })
        #expect(cycle().allSatisfy { $0 == 0 })
        #expect(ring.peakLevelR == 0 && ring.peakLevelL == 0)
        ring.volume = 3
        ring.isMuted = false
        let loud = cycle()
        #expect(loud.first! < 0.008 && loud.last == 0.75 && ring.volume == 1.5)
        ring.volume = -1
        #expect(cycle().last == 0)
    }

    @Test func fullBufferPreservesUnreadFramesAcrossWrap() {
        let ring = LockFreeAudioRingBuffer(capacity: 512)
        let warm = [Float](repeating: 0, count: 512)
        _ = write(warm, channels: 2, to: ring)
        _ = pull(ring, frames: 256)
        let signal = (0..<1024).map { Float($0) / 2048 }
        #expect(write(signal, channels: 2, to: ring))
        #expect(!write([1, 1], channels: 2, to: ring))
        #expect(ring.overruns == 1)
        #expect(pull(ring, frames: 512) == signal)
        let silence = pull(ring, frames: 128)
        #expect(ring.underruns == 1)
        #expect(silence[0] == signal[1022] && silence.last == 0)
        #expect(pull(ring, frames: 128).allSatisfy { $0 == 0 })
    }

    /// Bounded notification jitter; the writer can publish the following block while the
    /// reader is interpolating this one. Absolute sample index tests ordering across wraps
    /// and the inverted right channel detects torn stereo frames.
    @Test func concurrentProducerConsumer() {
        let ring = LockFreeAudioRingBuffer(capacity: 1024)
        let frames = 64, blocks = 4096
        ring.targetDelayMs = Double(2 * frames) / 48
        let ready = DispatchSemaphore(value: 0)
        let free = DispatchSemaphore(value: 4)
        let group = DispatchGroup()
        let bad = Atomic<Bool>(false)
        DispatchQueue(label: "audio-test.writes").async(group: group) {
            var block = [Float](repeating: 0, count: frames * 2)
            for n in 0..<blocks {
                free.wait()
                for i in 0..<frames {
                    block[i * 2] = Float(n * frames + i) / Float(blocks * frames * 2)
                    block[i * 2 + 1] = -block[i * 2]
                }
                if !write(block, channels: 2, to: ring) { bad.store(true, ordering: .relaxed) }
                ready.signal()
            }
        }
        DispatchQueue(label: "audio-test.reads").async(group: group) {
            var previous: Float = 0
            ready.wait()
            ready.wait()
            for n in 0..<(blocks - 2) {
                ready.wait()
                let samples = pull(ring, frames: frames, reserve: frames)
                for i in 0..<frames {
                    let position = samples[i * 2] * Float(blocks * frames * 2)
                    if n >= 4 {
                        let step = position - previous
                        if !(0.96...1.04).contains(step) || samples[i * 2 + 1] != -samples[i * 2] {
                            bad.store(true, ordering: .relaxed)
                        }
                    }
                    previous = position
                }
                free.signal()
            }
            // Release the two blocks held as the consumer's jitter reserve.
            free.signal()
            free.signal()
        }
        #expect(group.wait(timeout: .now() + 30) == .success)
        let corrupt = bad.load(ordering: .relaxed)
        #expect(!corrupt)
        #expect(ring.underruns == 0 && ring.overruns == 0)
    }

    @Test func timingPresetsAndTrim() {
        #expect(AudioVideoTiming.passthrough.delayMs(manualTrimMs: -50) == 0)
        #expect(abs(AudioVideoTiming.fps60To120.delayMs(manualTrimMs: 999) - (120 + 1000 / 60.0)) < 1e-9)
        #expect(abs(AudioVideoTiming.fps30To60.delayMs(manualTrimMs: -999) - (1000 / 30.0 - 30)) < 1e-9)
    }

    @Test func largeDelayPrimesWithNonDivisibleBlocks() {
        let ring = LockFreeAudioRingBuffer(capacity: 512)
        ring.targetDelayMs = 10
        let block = [Float](repeating: 0.4, count: 200)
        var tail: Float = 0
        for _ in 0..<20 {
            #expect(write(block, channels: 1, to: ring))
            tail = pull(ring, frames: 200).last!
        }
        #expect(tail == 0.4)
        #expect(ring.underruns == 0 && ring.overruns == 0)
    }

    @Test func droppedBlockAndUnderrunRecoverWithBoundedSteps() {
        let ring = LockFreeAudioRingBuffer(capacity: 256)
        let up = [Float](repeating: 0.8, count: 256)
        let down = [Float](repeating: -0.8, count: 256)
        #expect(write(up, channels: 1, to: ring))
        #expect(!write(down, channels: 1, to: ring))
        _ = pull(ring, frames: 256)
        #expect(write(down, channels: 1, to: ring))
        let transition = pull(ring, frames: 256)
        #expect(transition.first == 0.8 && transition.last == -0.8)
        let fadeOut = pull(ring, frames: 128)
        #expect(fadeOut.first == -0.8 && fadeOut.last == 0)
        #expect(write(up, channels: 1, to: ring))
        let fadeIn = pull(ring, frames: 256)
        #expect(fadeIn.first == 0 && fadeIn.last == 0.8)
        for block in [transition, fadeOut, fadeIn] {
            #expect(zip(block, block.dropFirst(2)).allSatisfy { abs($0 - $1) <= 0.026 })
        }
        #expect(ring.underruns == 1 && ring.overruns == 1)
    }

    @Test func correlatedMultichannelPeaksStayBelowFullScale() {
        for mode in [AudioDownmixMode.downmix4To2, .monoSum] {
            let ring = LockFreeAudioRingBuffer()
            ring.downmixMode = mode
            ring.volume = 1.5
            var previous: Float = 0
            for amplitude: Float in [0.5, 0.7, 0.85, 1] {
                for sign: Float in [-1, 1] {
                    let input = [Float](repeating: amplitude * sign, count: 8 * 256)
                    #expect(write(input, channels: 8, to: ring))
                    let out = pull(ring, frames: 256)
                    let end = out.last! * sign
                    #expect(end > previous && end < 1)
                    #expect(out.allSatisfy { abs($0) <= 1 })
                    #expect(ring.peakLevelL < 1 && ring.peakLevelR < 1)
                    if amplitude == 0.5 { #expect(end == 0.75) }
                    if sign == 1 { previous = end }
                }
            }
        }
    }

    @Test func rapidCadenceChangesCrossfadeWithoutChangingSettledPitch() {
        let ring = LockFreeAudioRingBuffer(capacity: 4096)
        let table = (0..<4800).map { 0.4 * Float(sin(2 * .pi * 137 * Double($0) / 4800)) }
        var frame = 0
        var previous: Float = 0
        var maxStep: Float = 0
        var settledError: Float = 0
        var cycle = 0
        func process() {
            let count = [128, 96, 160][cycle % 3]
            cycle += 1
            let input = (0..<count).map { table[(frame + $0) % table.count] }
            _ = write(input, channels: 1, to: ring)
            var out = [Float](repeating: 0, count: count * 2)
            out.withUnsafeMutableBufferPointer {
                ring.render(into: $0.baseAddress!, frames: count, outputRate: 48_000, reserveFrames: 128)
            }
            for i in stride(from: 0, to: out.count, by: 2) {
                maxStep = max(maxStep, abs(out[i] - previous))
                previous = out[i]
            }
            frame += count
        }
        ring.targetDelayMs = AudioVideoTiming.fps30To60.delayMs()
        for _ in 0..<40 { process() }
        for change in 0..<260 {
            let delay = change.isMultiple(of: 2) ? 800 : 1600
            ring.targetDelayMs = Double(delay) / 48
            // Include changes arriving before the preceding 8 ms blend finishes.
            if change.isMultiple(of: 3) { process(); continue }
            for _ in 0..<10 { process() }
            settledError = max(settledError, abs(previous - table[(frame - 1 - delay) % table.count]))
        }
        #expect(settledError < 0.0001)
        #expect(maxStep < 0.075) // Maximum sine step is 0.072, allowing the bounded crossfade.
        #expect(ring.underruns == 0 && ring.overruns == 0)
    }

    @Test func videoModeChangesConvergeWithoutWaveformSteps() {
        let ring = LockFreeAudioRingBuffer()
        let frames = 240, hz = 117.0
        var frame = 0
        var previous: Float = 0
        var greatestStep: Float = 0
        var finite = true
        let sine = (0..<48_000).map { Float(sin(2 * .pi * hz * Double($0) / 48_000)) }
        for delay in [0.0, 33.3, 16.7] {
            ring.targetDelayMs = delay
            for _ in 0..<1700 {
                var input = [Float](repeating: 0, count: frames)
                for i in input.indices { input[i] = sine[(frame + i) % sine.count] }
                _ = write(input, channels: 1, to: ring)
                let output = pull(ring, frames: frames)
                for i in stride(from: 0, to: output.count, by: 2) {
                    greatestStep = max(greatestStep, abs(output[i] - previous))
                    finite = finite && output[i].isFinite
                    previous = output[i]
                }
                frame += frames
            }
            #expect(abs(ring.currentDelayMs - delay) <= 2)
            // Independently check the actual signal phase, not only the reported cursors.
            let queued = ring.currentDelayMs * 48
            let expected = sin(2 * .pi * hz * (Double(frame - 1) - queued) / 48_000)
            #expect(abs(Double(previous) - expected) < 0.025)
        }
        #expect(finite && greatestStep < 0.025)
        #expect(ring.underruns == 0 && ring.overruns == 0)
    }

    @Test func differentDeviceClocksPreservePitchAndDelay() {
        let rate = 44_100.0
        let ring = LockFreeAudioRingBuffer(sampleRate: rate)
        ring.targetDelayMs = 20
        var phase = 0, crossings = 0, previous: Float = 0
        for block in 0..<300 {
            let input = (0..<441).map { Float(sin(2 * .pi * 440 * Double(phase + $0) / rate)) }
            phase += 441
            _ = write(input, channels: 1, to: ring)
            let out = pull(ring, frames: 480)
            for i in stride(from: 0, to: out.count, by: 2) {
                if block >= 100 && previous < 0 && out[i] >= 0 { crossings += 1 }
                previous = out[i]
            }
        }
        #expect(abs(crossings - 880) <= 1)
        #expect(abs(ring.currentDelayMs - 20) < 1)
        #expect(ring.underruns == 0)
    }

    @Test func impulseMeasuresAbsoluteDelayAtBothCadences() {
        for delay in [33.3, 16.7] {
            let ring = LockFreeAudioRingBuffer()
            ring.targetDelayMs = delay
            let blockSize = 128, impulseAt = 4097
            var strongest: Float = 0, arrivedAt = -1
            for n in 0..<60 {
                var input = [Float](repeating: 0, count: blockSize)
                if n == impulseAt / blockSize { input[impulseAt % blockSize] = 0.75 }
                _ = write(input, channels: 1, to: ring)
                let samples = pull(ring, frames: blockSize)
                for i in 0..<blockSize where samples[i * 2] > strongest {
                    strongest = samples[i * 2]
                    arrivedAt = n * blockSize + i
                }
            }
            #expect(strongest == 0.75)
            #expect(arrivedAt - impulseAt == Int((delay * 48).rounded()))
        }
    }

    @Test func independentClockDriftDoesNotAccumulate() {
        let ring = LockFreeAudioRingBuffer()
        ring.targetDelayMs = 16.7
        // Input runs 400 ppm fast (one extra frame every 2,500), despite both
        // devices reporting the same nominal sample rate to HAL.
        var remainder = 0
        for _ in 0..<4000 {
            remainder += 240
            let count = 240 + remainder / 2500
            remainder %= 2500
            let input = [Float](repeating: 0.25, count: count)
            _ = write(input, channels: 1, to: ring)
            _ = pull(ring, frames: 240)
        }
        #expect(abs(ring.currentDelayMs - 16.7) < 2)
        #expect(ring.underruns == 0 && ring.overruns == 0)
    }
}


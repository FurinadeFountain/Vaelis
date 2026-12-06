import CoreAudio
import Foundation

public enum AudioEngineState: Sendable, Equatable {
    case stopped, running
    case waitingForDevice(String)
    case failed(String)
}

public struct AudioEngineStatus: Sendable {
    public let state: AudioEngineState
    public let inputDeviceName: String?
    public let inputChannels: Int
    public let outputDeviceName: String?
    public let sampleRate: Double
    public let outputSampleRate: Double
    public let downmixMode: AudioDownmixMode
    public let targetDelayMs: Double
    public let measuredDelayMs: Double
    public let underruns: UInt64
    public let overruns: UInt64
    public let isMuted: Bool
    public let peakLevelL: Float
    public let peakLevelR: Float
    public let inputIOFrames: Int
    public let outputIOFrames: Int
    public let inputCallbackFrames: Int
    public let outputCallbackFrames: Int
    public let inputBufferRequestStatus: OSStatus
    public let outputBufferRequestStatus: OSStatus
    public let lastInputRenderError: OSStatus
    public let lastOutputRenderError: OSStatus
}

struct AudioPropertyKey: Hashable {
    let id: AudioObjectID
    let selector: AudioObjectPropertySelector
}

private final class HALPropertyListener {
    let key: AudioPropertyKey
    let block: AudioObjectPropertyListenerBlock

    init(key: AudioPropertyKey, changed: @escaping @MainActor @Sendable () -> Void) throws {
        self.key = key
        block = { _, _ in MainActor.assumeIsolated { changed() } }
        var address = HAL.address(key.selector)
        try HAL.check(AudioObjectAddPropertyListenerBlock(key.id, &address, .main, block), "Listen to HAL property \(key.selector)")
    }

    deinit {
        var address = HAL.address(key.selector)
        AudioObjectRemovePropertyListenerBlock(key.id, &address, .main, block)
    }
}

@MainActor
struct AudioHardwareBackend {
    var devices: @MainActor () throws -> [ConsoleAudioDevice] = AudioDeviceDiscovery.devices
    var defaultOutput: @MainActor () throws -> AudioDeviceID = AudioDeviceDiscovery.defaultOutputDeviceID
    var listen: (AudioPropertyKey, @escaping @MainActor @Sendable () -> Void) throws -> AnyObject = {
        try HALPropertyListener(key: $0, changed: $1)
    }
    var endpoint: (ConsoleAudioDevice, HALAudioEndpoint.Direction, LockFreeAudioRingBuffer, UInt32?, Int) throws -> any AudioEndpoint = {
        try HALAudioEndpoint(device: $0, direction: $1, ring: $2, preferredFrames: $3, inputQuantum: $4)
    }
}

/// Device setup and notifications are serialized on the main actor. No IO callback
/// calls this object. Pass nil outputUID to follow the system default; an explicit
/// UID remains pinned even if an unrelated speaker/microphone appears.
@MainActor
public final class CoreAudioPassthroughEngine {
    private let hardware: AudioHardwareBackend
    private let preferredIOFrames: UInt32?
    private var active = false
    private var inputUID: String?
    private var outputUID: String?
    private var listeners: [AudioPropertyKey: (id: UInt64, token: AnyObject)] = [:]
    private var subscriptionID: UInt64 = 0
    private var retry: Task<Void, Never>?
    private var retrySeconds = 0.25
    private var input: (any AudioEndpoint)?
    private var output: (any AudioEndpoint)?
    private var ring: LockFreeAudioRingBuffer?
    private var pastUnderruns: UInt64 = 0
    private var pastOverruns: UInt64 = 0
    public private(set) var state = AudioEngineState.stopped
    public var downmixMode = AudioDownmixMode.stereoCh12 { didSet { ring?.downmixMode = downmixMode } }
    public var isMuted = false { didSet { ring?.isMuted = isMuted } }
    private var savedVolume: Float = 1
    public var volume: Float {
        get { savedVolume }
        set {
            guard newValue.isFinite else { return }
            savedVolume = max(0, min(1.5, newValue))
            ring?.volume = savedVolume
        }
    }
    public private(set) var targetDelayMs: Double = 0
    private var videoTiming: AudioVideoTiming?
    private var manualTrim = 0.0
    private var filteredLatency: Double?
    private var lastDelayUpdate = -Double.infinity
    private let uptime: () -> TimeInterval

    /// Pass nil to leave the shared HAL device buffer size unchanged.
    public convenience init(preferredIOFrames: UInt32? = 128) {
        self.init(hardware: AudioHardwareBackend(), preferredIOFrames: preferredIOFrames)
    }

    init(hardware: AudioHardwareBackend, preferredIOFrames: UInt32? = nil,
         uptime: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }) {
        self.uptime = uptime
        self.hardware = hardware
        self.preferredIOFrames = preferredIOFrames
    }

    /// Omit the measurement for base-delay-only operation. A supplied zero
    /// from a live interpolator means its first timed pair is not ready yet.
    public func setVideoTiming(_ timing: AudioVideoTiming, pipelineLatencyMs: Double? = nil, manualTrimMs: Double = 0) {
        let trim = AudioVideoTiming.trim(manualTrimMs)
        let modeChanged = timing != videoTiming
        let trimChanged = trim != manualTrim
        let measured = timing.measuredLatency(pipelineLatencyMs ?? 0)
        if timing != .passthrough && pipelineLatencyMs != nil && measured == 0 && !trimChanged {
            return
        }
        if modeChanged { filteredLatency = nil }
        let firstMeasurement = filteredLatency == nil && measured > 0
        if measured > 0 {
            filteredLatency = filteredLatency.map { $0 + 0.01 * (measured - $0) } ?? measured
        }
        let delay = timing.delayMs(pipelineLatencyMs: filteredLatency ?? 0, manualTrimMs: trim)
        let now = uptime()
        guard modeChanged || trimChanged || firstMeasurement ||
                (now - lastDelayUpdate >= 5 && abs(delay - targetDelayMs) >= 5) else { return }
        videoTiming = timing
        manualTrim = trim
        lastDelayUpdate = now
        targetDelayMs = delay
        ring?.targetDelayMs = delay
    }

    public func start(inputUID: String? = nil, outputUID: String? = nil) throws {
        stop()
        self.inputUID = inputUID
        self.outputUID = outputUID
        pastUnderruns = 0
        pastOverruns = 0
        active = true
        try updateRoute()
    }

    public func stop() {
        active = false
        retry?.cancel()
        retry = nil
        retrySeconds = 0.25
        listeners.removeAll()
        closeStream()
        state = .stopped
    }

    isolated deinit { stop() }

    public var status: AudioEngineStatus {
        AudioEngineStatus(state: state, inputDeviceName: input?.device.name,
            inputChannels: input?.device.inputChannelCount ?? 0, outputDeviceName: output?.device.name,
            sampleRate: input?.device.nominalSampleRate ?? 0, outputSampleRate: output?.device.nominalSampleRate ?? 0,
            downmixMode: downmixMode, targetDelayMs: targetDelayMs, measuredDelayMs: ring?.currentDelayMs ?? 0,
            underruns: pastUnderruns &+ (ring?.underruns ?? 0), overruns: pastOverruns &+ (ring?.overruns ?? 0),
            isMuted: isMuted, peakLevelL: ring?.peakLevelL ?? 0, peakLevelR: ring?.peakLevelR ?? 0,
            inputIOFrames: input?.ioFrames ?? 0, outputIOFrames: output?.ioFrames ?? 0,
            inputCallbackFrames: input?.lastCallbackFrames ?? 0, outputCallbackFrames: output?.lastCallbackFrames ?? 0,
            inputBufferRequestStatus: input?.bufferRequestStatus ?? noErr, outputBufferRequestStatus: output?.bufferRequestStatus ?? noErr,
            lastInputRenderError: input?.lastRenderError ?? noErr, lastOutputRenderError: output?.lastRenderError ?? noErr)
    }

    private func closeStream() {
        // Explicit stop while control side still owns each endpoint: final release
        // (and hence AUHAL disposal) must never be delegated to a render callback.
        output?.stop()
        output = nil
        input?.stop()
        input = nil
        pastUnderruns &+= ring?.underruns ?? 0
        pastOverruns &+= ring?.overruns ?? 0
        ring = nil
    }

    private func updateSubscriptions(source: AudioDeviceID?, sink: AudioDeviceID?) throws {
        var keys: Set<AudioPropertyKey> = [.init(id: HAL.system, selector: kAudioHardwarePropertyDevices)]
        if outputUID == nil { keys.insert(.init(id: HAL.system, selector: kAudioHardwarePropertyDefaultOutputDevice)) }
        for id in [source, sink].compactMap({ $0 }) {
            keys.insert(.init(id: id, selector: kAudioDevicePropertyDeviceIsAlive))
            keys.insert(.init(id: id, selector: kAudioDevicePropertyNominalSampleRate))
        }
        listeners = listeners.filter { keys.contains($0.key) }
        for key in keys where listeners[key] == nil {
            subscriptionID &+= 1
            let id = subscriptionID
            let token = try hardware.listen(key) { [weak self] in
                // Removal does not cancel a HAL block already enqueued on .main.
                guard let self, self.listeners[key]?.id == id else { return }
                self.routeChanged()
            }
            listeners[key] = (id, token)
        }
    }

    private func routeChanged() {
        guard active else { return }
        // updateRoute publishes the error to status and schedules a retry.
        do { try updateRoute() } catch { return }
    }

    private func updateRoute() throws {
        do {
            let devices = try hardware.devices()
            let source: ConsoleAudioDevice?
            if let inputUID {
                source = devices.first { $0.uid == inputUID && $0.inputChannelCount > 0 }
            } else {
                source = AudioDeviceDiscovery.preferredInput(in: devices)
            }
            if let source { inputUID = source.uid }
            let sink: ConsoleAudioDevice?
            if let outputUID {
                sink = devices.first { $0.uid == outputUID && $0.outputChannelCount > 0 }
            } else {
                let defaultID = try hardware.defaultOutput()
                sink = devices.first { $0.id == defaultID && $0.outputChannelCount > 0 }
            }
            try updateSubscriptions(source: source?.id, sink: sink?.id)
            if let source, let sink {
                try connect(source, sink)
                state = .running
            } else {
                closeStream()
                state = .waitingForDevice(source == nil ? inputUID ?? "console audio input" : outputUID ?? "default audio output")
            }
            retry?.cancel()
            retry = nil
            retrySeconds = 0.25
        } catch {
            closeStream()
            state = .failed(String(describing: error))
            // Enumeration/start can race a USB interface coming online. HAL need
            // not send a second topology event when the device clock becomes ready.
            if retry == nil {
                let delay = retrySeconds
                retrySeconds = min(5, delay * 2)
                retry = Task { [weak self] in
                    do { try await Task.sleep(for: .seconds(delay)) } catch { return }
                    guard !Task.isCancelled else { return }
                    self?.retry = nil
                    self?.routeChanged()
                }
            }
            throw error
        }
    }

    private func connect(_ source: ConsoleAudioDevice, _ sink: ConsoleAudioDevice) throws {
        guard source.nominalSampleRate.isFinite, source.nominalSampleRate > 0,
              sink.nominalSampleRate.isFinite, sink.nominalSampleRate > 0 else {
            throw AudioPassthroughError(operation: "Selected device has no usable clock", code: kAudioDeviceUnsupportedFormatError)
        }
        let replacingInput = input?.device != source
        if replacingInput {
            closeStream()
            let buffer = LockFreeAudioRingBuffer(sampleRate: source.nominalSampleRate)
            buffer.targetDelayMs = targetDelayMs
            buffer.downmixMode = downmixMode
            buffer.volume = volume
            buffer.isMuted = isMuted
            ring = buffer
            input = try hardware.endpoint(source, .input, buffer, preferredIOFrames, 0)
        }
        if output?.device != sink, let ring, let input {
            // Prepare a different output while the old one can still play. Never
            // run two consumers. For a format change on the same device, dispose
            // its old AUHAL (and shared buffer preference) before renegotiation.
            if output?.device.id == sink.id {
                output?.stop()
                output = nil
            }
            let replacement = try hardware.endpoint(sink, .output, ring, preferredIOFrames, input.ioFrames)
            output?.stop()
            output = replacement
            try replacement.start()
        }
        if replacingInput { try input?.start() }
    }
}


import CoreAudio
import Foundation
import Synchronization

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
    var scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal

    var address: AudioObjectPropertyAddress { HAL.address(selector, scope) }
}

private final class HALPropertyListener {
    private static let queue = DispatchQueue(label: "Vaelis.HAL.Listeners", qos: .userInitiated)
    let key: AudioPropertyKey
    let block: AudioObjectPropertyListenerBlock

    init(key: AudioPropertyKey, changed: @escaping @Sendable () -> Void) throws {
        self.key = key
        block = { _, _ in changed() }
        var address = key.address
        try HAL.check(AudioObjectAddPropertyListenerBlock(key.id, &address, Self.queue, block), "Listen to HAL property \(key.selector)")
    }

    deinit {
        var address = key.address
        AudioObjectRemovePropertyListenerBlock(key.id, &address, Self.queue, block)
    }
}

struct AudioHardwareBackend {
    var devices: () throws -> [ConsoleAudioDevice] = AudioDeviceDiscovery.devices
    var defaultOutput: () throws -> AudioDeviceID = AudioDeviceDiscovery.defaultOutputDeviceID
    var bufferFrames: (AudioDeviceID) throws -> Int = {
        try Int(HAL.scalar($0, kAudioDevicePropertyBufferFrameSize, initial: UInt32(0)))
    }
    var listen: (AudioPropertyKey, @escaping @Sendable () -> Void) throws -> AnyObject = {
        try HALPropertyListener(key: $0, changed: $1)
    }
    var endpoint: (ConsoleAudioDevice, HALAudioEndpoint.Direction, LockFreeAudioRingBuffer, UInt32?, Int) throws -> any AudioEndpoint = {
        try HALAudioEndpoint(device: $0, direction: $1, ring: $2, preferredFrames: $3, inputQuantum: $4)
    }
}

private struct AudioControls: Sendable, Equatable {
    var downmixMode = AudioDownmixMode.stereoCh12
    var isMuted = false
    var volume: Float = 1
    var targetDelayMs = 0.0

    func apply(to ring: LockFreeAudioRingBuffer) {
        ring.downmixMode = downmixMode
        ring.volume = volume
        ring.isMuted = isMuted
        ring.targetDelayMs = targetDelayMs
    }
}

private extension AudioEngineStatus {
    static func snapshot(state: AudioEngineState, controls: AudioControls,
                         input: (any AudioEndpoint)? = nil, output: (any AudioEndpoint)? = nil,
                         ring: LockFreeAudioRingBuffer? = nil, pastUnderruns: UInt64 = 0,
                         pastOverruns: UInt64 = 0) -> AudioEngineStatus {
        AudioEngineStatus(state: state, inputDeviceName: input?.device.name,
            inputChannels: input?.device.inputChannelCount ?? 0, outputDeviceName: output?.device.name,
            sampleRate: input?.device.nominalSampleRate ?? 0, outputSampleRate: output?.device.nominalSampleRate ?? 0,
            downmixMode: controls.downmixMode, targetDelayMs: controls.targetDelayMs, measuredDelayMs: ring?.currentDelayMs ?? 0,
            underruns: pastUnderruns &+ (ring?.underruns ?? 0), overruns: pastOverruns &+ (ring?.overruns ?? 0),
            isMuted: controls.isMuted, peakLevelL: ring?.peakLevelL ?? 0, peakLevelR: ring?.peakLevelR ?? 0,
            inputIOFrames: input?.ioFrames ?? 0, outputIOFrames: output?.ioFrames ?? 0,
            inputCallbackFrames: input?.lastCallbackFrames ?? 0, outputCallbackFrames: output?.lastCallbackFrames ?? 0,
            inputBufferRequestStatus: input?.bufferRequestStatus ?? noErr, outputBufferRequestStatus: output?.bufferRequestStatus ?? noErr,
            lastInputRenderError: input?.lastRenderError ?? noErr, lastOutputRenderError: output?.lastRenderError ?? noErr)
    }
}

/// The production control queue owns all HAL objects, including their final release.
/// Injected synchronous backends instead belong to MainActor. Neither executor
/// enters an IO callback; only ring atomics cross into the real-time path.
@MainActor
public final class CoreAudioPassthroughEngine {
    private let hardware: AudioHardwareBackend
    private let preferredIOFrames: UInt32?
    private let controlQueue: DispatchQueue?
    private var sessionGeneration: UInt64 = 0
    private var route: AudioRoute?
    private var published: AudioEngineStatus?
    private var controls = AudioControls() {
        didSet { if controls != oldValue { route?.setControls(controls) } }
    }

    public var state: AudioEngineState { status.state }
    public var status: AudioEngineStatus {
        if controlQueue == nil, let route { return route.status }
        return published ?? .snapshot(state: .stopped, controls: controls)
    }

    public var downmixMode: AudioDownmixMode {
        get { controls.downmixMode }
        set { controls.downmixMode = newValue }
    }
    public var isMuted: Bool {
        get { controls.isMuted }
        set { controls.isMuted = newValue }
    }
    public var volume: Float {
        get { controls.volume }
        set {
            guard newValue.isFinite else { return }
            controls.volume = max(0, min(1.5, newValue))
        }
    }
    public var targetDelayMs: Double { controls.targetDelayMs }
    private var videoTiming: AudioVideoTiming?
    private var manualTrim = 0.0
    private var filteredLatency: Double?
    private var lastDelayUpdate = -Double.infinity
    private let uptime: () -> TimeInterval

    /// Pass nil to leave the shared HAL device buffer size unchanged.
    public convenience init(preferredIOFrames: UInt32? = 128) {
        self.init(hardware: AudioHardwareBackend(), preferredIOFrames: preferredIOFrames, backgroundControl: true)
    }

    init(hardware: AudioHardwareBackend, preferredIOFrames: UInt32? = nil,
         backgroundControl: Bool = false,
         uptime: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }) {
        self.uptime = uptime
        self.hardware = hardware
        self.preferredIOFrames = preferredIOFrames
        controlQueue = backgroundControl ? DispatchQueue(label: "Vaelis.HAL.Control", qos: .userInitiated) : nil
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
        controls.targetDelayMs = delay
    }

    /// Production setup returns immediately. HAL failures are reported in status
    /// and retried on the control queue. Injected synchronous backends also throw.
    public func start(inputUID: String? = nil, outputUID: String? = nil) throws {
        stop()
        let generation = sessionGeneration
        let session = AudioRoute(hardware: hardware, preferredIOFrames: preferredIOFrames, queue: controlQueue,
                                 inputUID: inputUID, outputUID: outputUID, controls: controls) { [weak self] snapshot in
            guard let self, self.sessionGeneration == generation else { return }
            self.published = snapshot
        }
        route = session
        if let controlQueue {
            published = .snapshot(state: .waitingForDevice(inputUID ?? "console audio input"), controls: controls)
            controlQueue.async { session.routeChanged() }
        } else {
            try session.updateRoute()
        }
    }

    public func stop() {
        sessionGeneration &+= 1
        guard let session = route else { return }
        route = nil
        published = nil
        session.invalidate()
        // Enqueue unconditionally: supersession must never skip old AUHAL disposal.
        if let controlQueue { controlQueue.async { session.stop() } }
        else { session.stop() }
    }

    isolated deinit { stop() }

    /// Await completion of already queued HAL work without blocking the main run loop.
    func drainControlQueue() async {
        guard let controlQueue else { return }
        await withCheckedContinuation { continuation in
            controlQueue.async { DispatchQueue.main.async { continuation.resume() } }
        }
    }
}

/// One route per generation. Mutable endpoint, listener and retry state is confined
/// to the chosen serial executor. Only cancellation and controls are shared; no
/// HAL operation (including stop) is allowed under the controls lock.
private final class AudioRoute: @unchecked Sendable {
    private let queue: DispatchQueue?
    private let publish: @MainActor @Sendable (AudioEngineStatus) -> Void
    private let cancelled = Atomic(false)
    private let settings: Mutex<(controls: AudioControls, ring: LockFreeAudioRingBuffer?)>
    private var active: Bool { !cancelled.load(ordering: .acquiring) }
    private var meter: DispatchSourceTimer?
    private var state = AudioEngineState.stopped
    private let hardware: AudioHardwareBackend
    private let preferredIOFrames: UInt32?
    private var inputUID: String?
    private var outputUID: String?
    private var listeners: [AudioPropertyKey: (id: UInt64, token: AnyObject)] = [:]
    private var subscriptionID: UInt64 = 0
    private var retry: DispatchWorkItem?
    private var retrySeconds = 0.25
    private var input: (any AudioEndpoint)?
    private var output: (any AudioEndpoint)?
    private var ring: LockFreeAudioRingBuffer?
    private var pastUnderruns: UInt64 = 0
    private var pastOverruns: UInt64 = 0

    init(hardware: AudioHardwareBackend, preferredIOFrames: UInt32?, queue: DispatchQueue?,
         inputUID: String?, outputUID: String?, controls: AudioControls,
         publish: @escaping @MainActor @Sendable (AudioEngineStatus) -> Void) {
        self.hardware = hardware
        self.preferredIOFrames = preferredIOFrames
        self.queue = queue
        self.inputUID = inputUID
        self.outputUID = outputUID
        self.settings = Mutex((controls, nil))
        self.publish = publish
    }

    func setControls(_ controls: AudioControls) {
        settings.withLock { current in
            current.controls = controls
            if let ring = current.ring { controls.apply(to: ring) }
        }
        queue?.async { [weak self] in self?.publishStatus() }
    }

    func invalidate() {
        cancelled.store(true, ordering: .releasing)
        settings.withLock { $0.ring?.isMuted = true }
    }

    private func updateMeter() {
        guard active, let queue else { return }
        guard state == .running else {
            meter?.cancel()
            meter = nil
            return
        }
        guard meter == nil else { return }
        // Sample callback counters without retaining AUHAL endpoints on MainActor.
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .milliseconds(50), repeating: .milliseconds(50))
        timer.setEventHandler { [weak self] in
            guard let self, self.state == .running else { return }
            self.publishStatus()
        }
        meter = timer
        timer.resume()
    }

    func stop() {
        meter?.cancel()
        meter = nil
        retry?.cancel()
        retry = nil
        listeners.removeAll()
        closeStream()
        state = .stopped
    }

    var status: AudioEngineStatus {
        .snapshot(state: state, controls: settings.withLock { $0.controls }, input: input, output: output,
                  ring: ring, pastUnderruns: pastUnderruns, pastOverruns: pastOverruns)
    }

    private func publishStatus() {
        guard queue != nil, active else { return }
        let snapshot = status
        DispatchQueue.main.async { [publish] in publish(snapshot) }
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
        settings.withLock { $0.ring = nil }
        ring = nil
    }

    private func updateSubscriptions(source: AudioDeviceID?, sink: AudioDeviceID?) throws {
        var keys: Set<AudioPropertyKey> = [.init(id: HAL.system, selector: kAudioHardwarePropertyDevices)]
        if outputUID == nil { keys.insert(.init(id: HAL.system, selector: kAudioHardwarePropertyDefaultOutputDevice)) }
        // A duplex device shares one IO quantum but has two stream layouts.
        for (device, scope) in [(source, kAudioDevicePropertyScopeInput), (sink, kAudioDevicePropertyScopeOutput)] {
            guard let id = device else { continue }
            keys.insert(.init(id: id, selector: kAudioDevicePropertyDeviceIsAlive))
            keys.insert(.init(id: id, selector: kAudioDevicePropertyNominalSampleRate))
            keys.insert(.init(id: id, selector: kAudioDevicePropertyBufferFrameSize))
            keys.insert(.init(id: id, selector: kAudioDevicePropertyStreams, scope: scope))
            keys.insert(.init(id: id, selector: kAudioDevicePropertyStreamConfiguration, scope: scope))
        }
        listeners = listeners.filter { keys.contains($0.key) }
        for key in keys where listeners[key] == nil {
            guard active else { return }
            subscriptionID &+= 1
            let id = subscriptionID
            let token = try hardware.listen(key) { [weak self] in
                guard let self, self.active else { return }
                let refresh: @Sendable () -> Void = { [weak self] in
                    // Removal cannot cancel notifications already dispatched by HAL.
                    guard let self, self.active, self.listeners[key]?.id == id else { return }
                    self.routeChanged()
                }
                if let queue = self.queue { queue.async(execute: refresh) }
                else if Thread.isMainThread { refresh() }
                else { DispatchQueue.main.async(execute: refresh) }
            }
            listeners[key] = (id, token)
        }
    }

    func routeChanged() {
        guard active else { return }
        // updateRoute publishes the error to status and schedules a retry.
        do { try updateRoute() } catch { return }
    }

    func updateRoute() throws {
        guard active else { return }
        defer {
            if active {
                updateMeter()
                publishStatus()
            } else {
                closeStream()
            }
        }
        do {
            let devices = try hardware.devices()
            guard active else { return }
            let source: ConsoleAudioDevice?
            if let inputUID {
                source = devices.first { $0.uid == inputUID }
            } else {
                source = AudioDeviceDiscovery.preferredInput(in: devices)
            }
            if let source { inputUID = source.uid }
            let sink: ConsoleAudioDevice?
            if let outputUID {
                sink = devices.first { $0.uid == outputUID }
            } else {
                let defaultID = try hardware.defaultOutput()
                sink = devices.first { $0.id == defaultID }
            }
            // Keep listening while a known device temporarily has zero channels:
            // the layout can return without a device-list notification.
            guard active else { return }
            try updateSubscriptions(source: source?.id, sink: sink?.id)
            guard active else { return }
            let hasInput = (source?.inputChannelCount ?? 0) > 0
            if let source, hasInput, let sink, sink.outputChannelCount > 0 {
                try connect(source, sink)
                state = .running
            } else {
                closeStream()
                state = .waitingForDevice(hasInput ? outputUID ?? "default audio output" : inputUID ?? "console audio input")
            }
            retry?.cancel()
            retry = nil
            retrySeconds = 0.25
        } catch {
            closeStream()
            state = .failed(String(describing: error))
            // Enumeration/start can race a USB interface coming online. HAL need
            // not send a second topology event when the device clock becomes ready.
            if active, retry == nil {
                let delay = retrySeconds
                retrySeconds = min(5, delay * 2)
                let work = DispatchWorkItem { [weak self] in
                    guard let self, self.active else { return }
                    self.retry = nil
                    self.routeChanged()
                }
                retry = work
                (queue ?? .main).asyncAfter(deadline: .now() + delay, execute: work)
            }
            throw error
        }
    }

    private func needsReplacement(_ endpoint: (any AudioEndpoint)?, for device: ConsoleAudioDevice) throws -> Bool {
        // The snapshot includes channel counts and clock, but not the live IO
        // quantum. Compare readback, not the requested size or last callback.
        guard let endpoint, endpoint.device == device else { return true }
        return try hardware.bufferFrames(device.id) != endpoint.ioFrames
    }

    private func connect(_ source: ConsoleAudioDevice, _ sink: ConsoleAudioDevice) throws {
        guard source.nominalSampleRate.isFinite, source.nominalSampleRate > 0,
              sink.nominalSampleRate.isFinite, sink.nominalSampleRate > 0 else {
            throw AudioPassthroughError(operation: "Selected device has no usable clock", code: kAudioDeviceUnsupportedFormatError)
        }
        let replacingInput = try needsReplacement(input, for: source)
        if replacingInput {
            closeStream()
            guard active else { return }
            let buffer = LockFreeAudioRingBuffer(sampleRate: source.nominalSampleRate)
            settings.withLock {
                $0.controls.apply(to: buffer)
                $0.ring = buffer
            }
            ring = buffer
            guard active else { return }
            input = try hardware.endpoint(source, .input, buffer, preferredIOFrames, 0)
            guard active else { return }
        }
        if try needsReplacement(output, for: sink), let ring, let input {
            // Prepare a different output while the old one can still play. Never
            // run two consumers. For a format change on the same device, dispose
            // its old AUHAL (and shared buffer preference) before renegotiation.
            if output?.device.id == sink.id {
                output?.stop()
                output = nil
            }
            guard active else { return }
            let replacement = try hardware.endpoint(sink, .output, ring, preferredIOFrames, input.ioFrames)
            output?.stop()
            output = replacement
            guard active else { return }
            try replacement.start()
        }
        if replacingInput && active { try input?.start() }
    }
}


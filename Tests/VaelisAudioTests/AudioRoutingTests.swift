import AVFoundation
import CoreAudio
import Foundation
import Synchronization
import Testing
@testable import VaelisAudio

private final class TestEndpoint: AudioEndpoint {
    let device: ConsoleAudioDevice
    let ioFrames: Int
    let inputQuantum: Int
    var lastCallbackFrames: Int { ioFrames }
    let bufferRequestStatus: OSStatus = noErr
    let lastRenderError: OSStatus = noErr
    private(set) var started = false
    init(_ device: ConsoleAudioDevice, ioFrames: Int, inputQuantum: Int) {
        self.device = device
        self.ioFrames = ioFrames
        self.inputQuantum = inputQuantum
    }
    func start() { started = true }
    func stop() { started = false }
}

private func fixture(_ id: AudioDeviceID, _ uid: String, _ name: String, input: Int = 0,
                     output: Int = 0, rate: Double = 48_000) -> ConsoleAudioDevice {
    .init(id: id, uid: uid, name: name, inputChannelCount: input, outputChannelCount: output,
          nominalSampleRate: rate, isUSB: true)
}

@MainActor private final class SimulatedHAL {
    var devices = [ConsoleAudioDevice]()
    var defaultOutput: AudioDeviceID = 0
    var listeners: [AudioPropertyKey: @MainActor @Sendable () -> Void] = [:]
    var units = [TestEndpoint]()
    var bufferFrames: [AudioDeviceID: Int] = [:]
    func backend() -> AudioHardwareBackend {
        var backend = AudioHardwareBackend()
        backend.devices = { self.devices }
        backend.defaultOutput = { self.defaultOutput }
        backend.listen = { key, handler in self.listeners[key] = handler; return NSObject() }
        backend.bufferFrames = { self.bufferFrames[$0, default: 128] }
        backend.endpoint = { device, _, _, _, quantum in
            let unit = TestEndpoint(device, ioFrames: self.bufferFrames[device.id, default: 128], inputQuantum: quantum)
            self.units.append(unit)
            return unit
        }
        return backend
    }
    func notify(_ selector: AudioObjectPropertySelector, on id: AudioDeviceID = HAL.system,
                scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) {
        listeners[.init(id: id, selector: selector, scope: scope)]?()
    }
}

/// Block the first output's construction until MainActor has superseded it.
/// Unlike SimulatedHAL, this probe never shares endpoint references with the test.
private final class BackgroundHAL: Sendable {
    struct Trace: Sendable {
        var onMain = false
        var constructed = 0
        var disposed = 0
        var started = [String]()
        var consumers = 0
        var maxConsumers = 0
        var enumerations = 0
        var notify: (@Sendable () -> Void)?
        var blocked = false
        var timedOut = false
    }
    let trace = Mutex(Trace())
    let resume = DispatchSemaphore(value: 0)

    func record(_ event: (inout Trace) -> Void) {
        trace.withLock {
            $0.onMain = $0.onMain || Thread.isMainThread
            event(&$0)
        }
    }

    private final class Endpoint: AudioEndpoint {
        let device: ConsoleAudioDevice
        let probe: BackgroundHAL
        let ioFrames = 128, lastCallbackFrames = 128
        let bufferRequestStatus = noErr, lastRenderError = noErr
        private var running = false

        init(_ device: ConsoleAudioDevice, probe: BackgroundHAL) {
            self.device = device
            self.probe = probe
            probe.record { $0.constructed += 1 }
        }

        func start() {
            running = true
            probe.record {
                $0.started.append(device.uid)
                if device.outputChannelCount > 0 {
                    $0.consumers += 1
                    $0.maxConsumers = max($0.maxConsumers, $0.consumers)
                }
            }
        }

        func stop() {
            probe.record {
                if running && device.outputChannelCount > 0 { $0.consumers -= 1 }
            }
            running = false
        }

        deinit { probe.record { $0.disposed += 1 } }
    }

    func backend() -> AudioHardwareBackend {
        var backend = AudioHardwareBackend()
        backend.devices = {
            self.record { $0.enumerations += 1 }
            return [fixture(2, "old", "Old", input: 2), fixture(3, "new", "New", input: 4),
                    fixture(4, "out", "Speakers", output: 2)]
        }
        backend.defaultOutput = { self.record { _ in }; return 4 }
        backend.bufferFrames = { _ in self.record { _ in }; return 128 }
        backend.listen = { key, handler in
            self.record {
                if key.selector == kAudioHardwarePropertyDevices { $0.notify = handler }
            }
            return NSObject()
        }
        backend.endpoint = { device, direction, _, _, _ in
            let endpoint = Endpoint(device, probe: self)
            if direction == .output && self.trace.withLock({ $0.constructed == 2 }) {
                self.record { $0.blocked = true }
                if self.resume.wait(timeout: .now() + 5) == .timedOut {
                    self.record { $0.timedOut = true }
                }
            }
            return endpoint
        }
        return backend
    }
}

@Suite struct AudioRoutingTests {
    @Test @MainActor func backgroundControlPlaneCancelsBlockedSetupAndSerializesRestarts() async throws {
        let hal = BackgroundHAL()
        let engine = CoreAudioPassthroughEngine(hardware: hal.backend(), backgroundControl: true)
        defer { hal.resume.signal(); engine.stop() }
        try engine.start(inputUID: "old")
        let deadline = ContinuousClock.now + .seconds(3)
        while !hal.trace.withLock({ $0.blocked }) && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(2))
        }
        try #require(hal.trace.withLock { $0.blocked })
        let stale = try #require(hal.trace.withLock { $0.notify })
        engine.stop()
        #expect(engine.state == .stopped)
        try engine.start(inputUID: "new")
        engine.isMuted = true
        engine.setVideoTiming(.fps40To120)
        hal.resume.signal()
        await engine.drainControlQueue()
        #expect(engine.status.inputDeviceName == "New" && engine.state == .running)
        #expect(engine.status.isMuted && engine.status.targetDelayMs == 25)
        let first = hal.trace.withLock { $0 }
        #expect(!first.timedOut && first.started == ["out", "new"])
        #expect(first.disposed == 2 && first.consumers == 1)

        stale()
        let live = try #require(first.notify)
        live()
        await engine.drainControlQueue()
        #expect(hal.trace.withLock { $0.enumerations } == 3)
        engine.stop()
        try engine.start(inputUID: "new")
        live()
        await engine.drainControlQueue()
        #expect(engine.state == .running)
        engine.stop()
        await engine.drainControlQueue()
        let final = hal.trace.withLock { $0 }
        #expect(!final.onMain && final.enumerations == 4)
        #expect(final.maxConsumers == 1 && final.consumers == 0)
        #expect(final.constructed == 6 && final.disposed == final.constructed)
        #expect(engine.state == .stopped)
    }

    @Test @MainActor func unplugReplugPinsInputUIDAndFollowsDefaultOutput() throws {
        let card = fixture(21, "card", "Live Gamer Ultra 2.1-Audio", input: 4)
        let spare = fixture(22, "spare", "USB HDMI", input: 2)
        let speakers = fixture(23, "screen", "Display Speakers", output: 8)
        let earbuds = fixture(24, "buds", "Earbuds", output: 2, rate: 44_100)
        let hal = SimulatedHAL()
        hal.devices = [spare, speakers, card, earbuds]
        hal.defaultOutput = speakers.id
        let engine = CoreAudioPassthroughEngine(hardware: hal.backend())
        engine.downmixMode = .stereoCh34
        engine.isMuted = true
        engine.setVideoTiming(.fps30To60, manualTrimMs: 4)
        try engine.start()
        #expect(engine.state == .running && engine.status.inputDeviceName == card.name)
        #expect(engine.status.inputChannels == 4 && engine.status.outputDeviceName == speakers.name)
        hal.defaultOutput = earbuds.id
        hal.notify(kAudioHardwarePropertyDefaultOutputDevice)
        #expect(hal.units.count == 3 && hal.units[0].started && !hal.units[1].started && hal.units[2].started)
        #expect(engine.status.outputSampleRate == 44_100)

        hal.devices.removeAll { $0.id == card.id }
        hal.notify(kAudioDevicePropertyDeviceIsAlive, on: card.id)
        #expect(engine.state == .waitingForDevice("card"))
        #expect(hal.units.allSatisfy { !$0.started })
        let replug = fixture(87, "card", "Reattached capture", input: 4)
        hal.devices.append(replug)
        hal.notify(kAudioHardwarePropertyDevices)
        #expect(engine.state == .running && engine.status.inputDeviceName == replug.name)
        #expect(engine.status.isMuted && engine.status.downmixMode == .stereoCh34)
        #expect(abs(engine.status.targetDelayMs - 37.333) < 0.001)
        engine.stop()
        hal.notify(kAudioHardwarePropertyDevices)
        #expect(engine.state == .stopped && hal.units.allSatisfy { !$0.started })
    }

    @Test @MainActor func explicitOutputNeverFallsBackOrOpensRoomMic() throws {
        let hal = SimulatedHAL()
        hal.devices = [fixture(2, "mic", "Display Microphone", input: 1),
                       fixture(3, "out", "Speakers", output: 2)]
        hal.defaultOutput = 3
        let engine = CoreAudioPassthroughEngine(hardware: hal.backend())
        try engine.start()
        #expect(engine.state == .waitingForDevice("console audio input"))
        try engine.start(inputUID: "mic", outputUID: "headphones")
        #expect(engine.state == .waitingForDevice("headphones") && hal.units.isEmpty)
        hal.devices.append(fixture(4, "headphones", "Headphones", output: 2))
        hal.notify(kAudioHardwarePropertyDevices)
        #expect(engine.status.outputDeviceName == "Headphones")
        engine.stop()
    }

    @Test @MainActor func offlineUIDsWaitForBothPinnedDevicesAtStartup() throws {
        let hal = SimulatedHAL()
        hal.devices = [fixture(2, "spare", "USB HDMI", input: 2), fixture(3, "default", "Speakers", output: 2)]
        hal.defaultOutput = 3
        let engine = CoreAudioPassthroughEngine(hardware: hal.backend())
        defer { engine.stop() }
        try engine.start(inputUID: "saved-input", outputUID: "saved-output")
        #expect(engine.state == .waitingForDevice("saved-input") && hal.units.isEmpty)
        hal.devices.append(fixture(4, "saved-input", "Capture", input: 4))
        hal.notify(kAudioHardwarePropertyDevices)
        #expect(engine.state == .waitingForDevice("saved-output") && hal.units.isEmpty)
        hal.devices.append(fixture(5, "saved-output", "Display", output: 2))
        hal.notify(kAudioHardwarePropertyDevices)
        #expect(engine.state == .running && hal.units.map(\.device.id) == [4, 5])
        #expect(hal.units.allSatisfy { $0.started })
    }

    @Test @MainActor func scopedLayoutNotificationsOnlyRebuildChangedEndpoints() throws {
        let hal = SimulatedHAL()
        hal.devices = [fixture(2, "hdmi", "USB HDMI", input: 4), fixture(3, "out", "Speakers", output: 2)]
        hal.defaultOutput = 3
        let engine = CoreAudioPassthroughEngine(hardware: hal.backend())
        defer { engine.stop() }
        try engine.start()
        for (device, scope) in [(hal.devices[0], kAudioDevicePropertyScopeInput), (hal.devices[1], kAudioDevicePropertyScopeOutput)] {
            let buffer = AudioPropertyKey(id: device.id, selector: kAudioDevicePropertyBufferFrameSize)
            #expect(hal.listeners[buffer] != nil && buffer.address.mScope == kAudioObjectPropertyScopeGlobal)
            hal.notify(buffer.selector, on: device.id)
            for selector in [kAudioDevicePropertyStreams, kAudioDevicePropertyStreamConfiguration] {
                let key = AudioPropertyKey(id: device.id, selector: selector, scope: scope)
                #expect(hal.listeners[key] != nil && key.address.mScope == scope)
                hal.notify(selector, on: device.id, scope: scope)
            }
        }
        #expect(hal.units.count == 2 && hal.units.allSatisfy { $0.started })

        hal.bufferFrames[3] = 256
        hal.notify(kAudioDevicePropertyBufferFrameSize, on: 3)
        #expect(engine.status.outputIOFrames == 256 && hal.units.count == 3)
        #expect(hal.units[0].started && !hal.units[1].started)
        hal.bufferFrames[2] = 512
        hal.notify(kAudioDevicePropertyBufferFrameSize, on: 2)
        hal.notify(kAudioDevicePropertyBufferFrameSize, on: 2)
        #expect(engine.status.inputIOFrames == 512 && hal.units.count == 5)
        #expect(hal.units.last?.inputQuantum == 512 && !hal.units[0].started)

        hal.devices[1] = fixture(3, "out", "Speakers", output: 1)
        hal.notify(kAudioDevicePropertyStreams, on: 3, scope: kAudioDevicePropertyScopeOutput)
        #expect(hal.units.count == 6 && hal.units.last?.device.outputChannelCount == 1)
        hal.devices[0] = fixture(2, "hdmi", "USB HDMI", input: 2)
        hal.notify(kAudioDevicePropertyStreamConfiguration, on: 2, scope: kAudioDevicePropertyScopeInput)
        #expect(engine.status.inputChannels == 2 && hal.units.count == 8)
        hal.devices[0] = fixture(2, "hdmi", "USB HDMI", input: 0)
        hal.notify(kAudioDevicePropertyStreams, on: 2, scope: kAudioDevicePropertyScopeInput)
        #expect(engine.state == .waitingForDevice("hdmi") && hal.units.allSatisfy { !$0.started })
        hal.devices[0] = fixture(2, "hdmi", "USB HDMI", input: 4)
        hal.notify(kAudioDevicePropertyStreams, on: 2, scope: kAudioDevicePropertyScopeInput)
        #expect(engine.state == .running && engine.status.inputChannels == 4)
    }

    @Test @MainActor func partialStartFailureCleansUpAndNewNotificationRetries() throws {
        let hal = SimulatedHAL()
        hal.devices = [fixture(2, "hdmi", "USB HDMI", input: 2), fixture(3, "out", "Speakers", output: 2)]
        hal.defaultOutput = 3
        var hardware = hal.backend()
        var failOnce = true
        let make = hardware.endpoint
        hardware.endpoint = { device, direction, ring, size, quantum in
            if direction == .output && failOnce {
                failOnce = false
                throw AudioPassthroughError(operation: "test", code: kAudioHardwareBadDeviceError)
            }
            return try make(device, direction, ring, size, quantum)
        }
        let engine = CoreAudioPassthroughEngine(hardware: hardware)
        #expect(throws: AudioPassthroughError.self) { try engine.start() }
        #expect(hal.units.count == 1 && !hal.units[0].started)
        hal.notify(kAudioHardwarePropertyDevices)
        #expect(engine.state == .running && hal.units.count == 3)
        engine.stop()
    }

    @Test @MainActor func queuedNotificationsCannotReopenAStoppedOrReplacedRoute() throws {
        let hal = SimulatedHAL()
        hal.devices = [fixture(2, "hdmi", "USB HDMI", input: 4), fixture(3, "out", "Speakers", output: 2)]
        hal.defaultOutput = 3
        var hardware = hal.backend()
        var snapshots = 0
        hardware.devices = { snapshots += 1; return hal.devices }
        let engine = CoreAudioPassthroughEngine(hardware: hardware)
        try engine.start()
        let stale = try #require(hal.listeners[.init(id: HAL.system, selector: kAudioHardwarePropertyDevices)])
        let unplugged = try #require(hal.listeners[.init(id: 2, selector: kAudioDevicePropertyDeviceIsAlive)])
        hal.devices.removeFirst()
        unplugged()
        let afterRemoval = snapshots
        unplugged()
        #expect(snapshots == afterRemoval)
        engine.stop()
        stale()
        #expect(snapshots == afterRemoval)
        try engine.start(inputUID: "another")
        stale()
        #expect(snapshots == afterRemoval + 1)
        #expect(engine.state == .waitingForDevice("another"))
        engine.stop()
    }

    @Test @MainActor func cancelledRetryCannotRebuildNextSession() async throws {
        let hal = SimulatedHAL()
        hal.devices = [fixture(2, "hdmi", "USB HDMI", input: 4), fixture(3, "out", "Speakers", output: 2)]
        hal.defaultOutput = 3
        var hardware = hal.backend()
        var snapshots = 0
        hardware.devices = {
            snapshots += 1
            if snapshots == 1 {
                throw AudioPassthroughError(operation: "Enumeration during USB reset", code: kAudioHardwareBadDeviceError)
            }
            return hal.devices
        }
        let engine = CoreAudioPassthroughEngine(hardware: hardware)
        #expect(throws: AudioPassthroughError.self) { try engine.start() }
        await Task.yield()
        try engine.start()
        try await Task.sleep(for: .milliseconds(350))
        #expect(snapshots == 2 && hal.units.count == 2 && engine.state == .running)
        engine.stop()
    }

    @Test func clientBufferLayoutRejectsShortPlanarOrMismatchedBuffers() {
        let samples = UnsafeMutablePointer<Float>.allocate(capacity: 32)
        defer { samples.deallocate() }
        var list = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(mNumberChannels: 8,
            mDataByteSize: 128, mData: samples))
        #expect(interleavedSamples(&list, frames: 4, channels: 8) == samples)
        #expect(interleavedSamples(&list, frames: 5, channels: 8) == nil)
        #expect(interleavedSamples(&list, frames: 4, channels: 2) == nil)
        list.mNumberBuffers = 2
        #expect(interleavedSamples(&list, frames: 4, channels: 8) == nil)
    }

    @Test func discoverUSBDevicesWithoutOpeningMicrophone() throws {
        let all = try AudioDeviceDiscovery.devices()
        let defaultID = try AudioDeviceDiscovery.defaultOutputDeviceID()
        for d in all where d.isUSB {
            print("USB audio: id=\(d.id) uid=\(d.uid) name=\(d.name) in=\(d.inputChannelCount) out=\(d.outputChannelCount) rate=\(d.nominalSampleRate) defaultOutput=\(d.id == defaultID)")
        }
        #expect(Set(all.map(\.id)).count == all.count)
        #expect(all.allSatisfy { !$0.uid.isEmpty && !$0.name.isEmpty })
        if let card = all.first(where: { $0.name.lowercased().contains("live gamer ultra 2.1") && $0.inputChannelCount > 0 }) {
            #expect(AudioDeviceDiscovery.preferredInput(in: all)?.uid == card.uid)
        }
    }

    /// Opt-in, muted A/B against the unchanged HAL route. Read back callback sizes
    /// and both shared preferences after teardown; never prompt for microphone access.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VAELIS_AUDIO_HARDWARE_TEST"] == "1"))
    @MainActor func mutedHardwarePassthrough() async throws {
        guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized else {
            print("Muted AUHAL smoke not exercised: microphone access is not already authorized.")
            return
        }
        let devices = try AudioDeviceDiscovery.devices()
        guard let card = AudioDeviceDiscovery.preferredInput(in: devices),
              try AudioDeviceDiscovery.defaultOutputDeviceID() != kAudioObjectUnknown else {
            print("Muted AUHAL smoke not exercised: no console input/output pair.")
            return
        }
        let outputID = try AudioDeviceDiscovery.defaultOutputDeviceID()
        let ids = [card.id, outputID]
        func sizes() throws -> [UInt32] {
            try ids.map { try HAL.scalar($0, kAudioDevicePropertyBufferFrameSize, initial: UInt32(0)) }
        }
        let original = try sizes()
        for preferred: UInt32? in [nil, 256, 128] {
            let engine = CoreAudioPassthroughEngine(preferredIOFrames: preferred)
            engine.isMuted = true
            engine.setVideoTiming(.fps30To60)
            try engine.start(inputUID: card.uid)
            defer { engine.stop() }
            try await Task.sleep(for: .seconds(1))
            for switchIndex in 0..<24 {
                engine.setVideoTiming(switchIndex.isMultiple(of: 2) ? .fps60To120 : .fps30To60)
                try await Task.sleep(for: .milliseconds(50))
            }
            let status = engine.status
            print("Muted AUHAL: \(status.inputDeviceName ?? "?") -> \(status.outputDeviceName ?? "?"), requested \(preferred.map(String.init) ?? "unchanged"), IO \(status.inputIOFrames)/\(status.outputIOFrames), last callbacks \(status.inputCallbackFrames)/\(status.outputCallbackFrames), request codes \(status.inputBufferRequestStatus)/\(status.outputBufferRequestStatus), software delay \(status.measuredDelayMs) ms; underruns/overruns \(status.underruns)/\(status.overruns)")
            #expect(status.inputCallbackFrames > 0 && status.outputCallbackFrames > 0)
            #expect(status.state == .running && abs(status.measuredDelayMs - status.targetDelayMs) < 2 + Double(status.inputCallbackFrames) * 1000 / status.sampleRate)
            #expect(status.lastInputRenderError == noErr && status.lastOutputRenderError == noErr)
            #expect(status.peakLevelL == 0 && status.peakLevelR == 0)
            engine.setVideoTiming(.passthrough)
            try await Task.sleep(for: .milliseconds(500))
            let passthrough = engine.status
            print("Muted passthrough: requested \(preferred.map(String.init) ?? "unchanged"), software delay \(passthrough.measuredDelayMs) ms; cumulative underruns/overruns \(passthrough.underruns)/\(passthrough.overruns)")
            #expect(passthrough.underruns == 0 && passthrough.overruns == 0)
            engine.stop()
            await engine.drainControlQueue()
            #expect(try sizes() == original)
        }
    }
}


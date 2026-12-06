import CoreAudio
import Foundation

public struct ConsoleAudioDevice: Sendable, Equatable {
    public let id: AudioDeviceID
    public let uid: String
    public let name: String
    public let inputChannelCount: Int
    public let outputChannelCount: Int
    public let nominalSampleRate: Double
    public let isUSB: Bool
}

public struct AudioPassthroughError: Error, CustomStringConvertible, Sendable {
    public let operation: String
    public let code: OSStatus
    public var description: String { "\(operation): OSStatus \(code)" }
}

enum HAL {
    static let system = AudioObjectID(kAudioObjectSystemObject)
    static func address(
        _ selector: AudioObjectPropertySelector,
        _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
    ) -> AudioObjectPropertyAddress {
        .init(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    }

    static func check(_ code: OSStatus, _ operation: String) throws {
        guard code == noErr else { throw AudioPassthroughError(operation: operation, code: code) }
    }

    static func scalar<T: BitwiseCopyable>(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector,
                                           initial: T) throws -> T {
        var property = address(selector)
        var size = UInt32(MemoryLayout<T>.size)
        var result = initial
        try check(AudioObjectGetPropertyData(id, &property, 0, nil, &size, &result), "Read device \(id) property \(selector)")
        return result
    }

    static func string(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector) throws -> String {
        var property = address(selector)
        var result: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout.size(ofValue: result))
        try check(AudioObjectGetPropertyData(id, &property, 0, nil, &size, &result), "Read device string \(selector)")
        guard let result else { throw AudioPassthroughError(operation: "Empty device string", code: kAudioHardwareUnspecifiedError) }
        return result.takeRetainedValue() as String
    }

    static func channels(_ id: AudioDeviceID, _ scope: AudioObjectPropertyScope) throws -> Int {
        var property = address(kAudioDevicePropertyStreamConfiguration, scope)
        var size: UInt32 = 0
        try check(AudioObjectGetPropertyDataSize(id, &property, 0, nil, &size), "Size stream configuration")
        guard size >= MemoryLayout<UInt32>.size else { return 0 }
        let allocationSize = size
        let storage = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { storage.deallocate() }
        try check(AudioObjectGetPropertyData(id, &property, 0, nil, &size, storage), "Read stream configuration")
        guard size >= MemoryLayout<UInt32>.size, size <= allocationSize else {
            throw AudioPassthroughError(operation: "Invalid HAL stream configuration size", code: kAudio_ParamError)
        }
        let count = storage.load(as: UInt32.self)
        let header = MemoryLayout<AudioBufferList>.offset(of: \AudioBufferList.mBuffers)!
        guard count == 0 || header + Int(count) * MemoryLayout<AudioBuffer>.stride <= Int(size) else {
            throw AudioPassthroughError(operation: "Incomplete HAL stream configuration", code: kAudio_ParamError)
        }
        if count == 0 { return 0 }
        let buffers = UnsafeMutableAudioBufferListPointer(storage.assumingMemoryBound(to: AudioBufferList.self))
        return buffers.reduce(0) { $0 + Int($1.mNumberChannels) }
    }
}

public enum AudioDeviceDiscovery {
    /// Snapshot of live devices. No input stream is opened; recording consent is not needed.
    public static func devices() throws -> [ConsoleAudioDevice] {
        var property = HAL.address(kAudioHardwarePropertyDevices)
        var size: UInt32 = 0
        try HAL.check(AudioObjectGetPropertyDataSize(HAL.system, &property, 0, nil, &size), "Size device list")
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard !ids.isEmpty else { return [] }
        try HAL.check(AudioObjectGetPropertyData(HAL.system, &property, 0, nil, &size, &ids), "Read device list")
        return try ids.prefix(Int(size) / MemoryLayout<AudioDeviceID>.size).compactMap { id in
            do {
                guard try HAL.scalar(id, kAudioDevicePropertyDeviceIsAlive, initial: UInt32(0)) != 0 else { return nil }
                return try ConsoleAudioDevice(id: id, uid: HAL.string(id, kAudioDevicePropertyDeviceUID),
                    name: HAL.string(id, kAudioObjectPropertyName),
                    inputChannelCount: HAL.channels(id, kAudioDevicePropertyScopeInput),
                    outputChannelCount: HAL.channels(id, kAudioDevicePropertyScopeOutput),
                    nominalSampleRate: HAL.scalar(id, kAudioDevicePropertyNominalSampleRate, initial: Double(0)),
                    isUSB: HAL.scalar(id, kAudioDevicePropertyTransportType, initial: UInt32(0)) == kAudioDeviceTransportTypeUSB)
            } catch let error as AudioPassthroughError where error.code == kAudioHardwareBadObjectError || error.code == kAudioHardwareBadDeviceError {
                return nil // It disappeared between reading the list and querying its properties.
            }
        }
    }

    public static func defaultOutputDeviceID() throws -> AudioDeviceID {
        try HAL.scalar(HAL.system, kAudioHardwarePropertyDefaultOutputDevice, initial: AudioDeviceID(0))
    }

    /// Unknown devices can always be selected by UID. Do not auto-monitor a room microphone to speakers.
    public static func preferredInput(in devices: [ConsoleAudioDevice]) -> ConsoleAudioDevice? {
        let inputs = devices.filter { $0.inputChannelCount > 0 }
        return inputs.first { device in
            let identity = (device.name + device.uid).lowercased()
            return identity.contains("gc553g2") || identity.contains("live gamer ultra 2.1")
        } ?? inputs.first { device in
            let identity = (device.name + device.uid).lowercased()
            return device.isUSB && ["hdmi", "capture", "live gamer", "game capture"].contains(where: identity.contains)
        }
    }
}


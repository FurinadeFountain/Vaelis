import AudioToolbox
import CoreAudio
import Synchronization

/// HAL buffer size is shared with other clients. Only undo a request that actually
/// changed the device and that is still in force when this endpoint is disposed.
private final class DeviceBufferLease {
    let frames: Int
    let status: OSStatus
    let id: AudioDeviceID
    private let original: UInt32
    private var requested: UInt32?

    init(id: AudioDeviceID, preferred: UInt32?) throws {
        self.id = id
        original = try HAL.scalar(id, kAudioDevicePropertyBufferFrameSize, initial: UInt32(0))
        guard original > 0 else {
            throw AudioPassthroughError(operation: "Read nonzero HAL buffer size", code: kAudio_ParamError)
        }
        guard let preferred, preferred > 0, preferred < original else {
            frames = Int(original)
            status = noErr
            return
        }
        var property = HAL.address(kAudioDevicePropertyBufferFrameSize)
        var writable = DarwinBoolean(false)
        let query = AudioObjectIsPropertySettable(id, &property, &writable)
        guard query == noErr && writable.boolValue else {
            frames = Int(original)
            status = query == noErr ? kAudioHardwareUnsupportedOperationError : query
            return
        }
        let range = try HAL.scalar(id, kAudioDevicePropertyBufferFrameSizeRange, initial: AudioValueRange())
        guard range.mMinimum >= 1, range.mMaximum <= Double(UInt32.max),
              ceil(range.mMinimum) <= floor(range.mMaximum) else {
            frames = Int(original)
            status = kAudio_ParamError
            return
        }
        var request = UInt32(min(floor(range.mMaximum), max(ceil(range.mMinimum), Double(preferred))))
        status = AudioObjectSetPropertyData(id, &property, 0, nil, UInt32(MemoryLayout.size(ofValue: request)), &request)
        if status == noErr { requested = request }
        frames = try Int(HAL.scalar(id, kAudioDevicePropertyBufferFrameSize, initial: UInt32(0)))
    }

    deinit {
        // Some drivers apply the write after the immediate readback. Undo our
        // exact preference, never an intervening value selected by another client.
        guard let requested, requested != original,
              let current = try? HAL.scalar(id, kAudioDevicePropertyBufferFrameSize, initial: UInt32(0)),
              current == requested else { return }
        var property = HAL.address(kAudioDevicePropertyBufferFrameSize)
        var restore = original
        AudioObjectSetPropertyData(id, &property, 0, nil, UInt32(MemoryLayout.size(ofValue: restore)), &restore)
    }
}

/// An endpoint lives from before AudioUnitInitialize through AudioOutputUnitStop and
/// AudioComponentInstanceDispose. HAL only borrows its address; no actor/queue enters IO.
protocol AudioEndpoint: AnyObject {
    var device: ConsoleAudioDevice { get }
    var ioFrames: Int { get }
    var lastCallbackFrames: Int { get }
    var bufferRequestStatus: OSStatus { get }
    var lastRenderError: OSStatus { get }
    func start() throws
    func stop()
}

final class HALAudioEndpoint: AudioEndpoint {
    enum Direction { case input, output }
    let device: ConsoleAudioDevice
    let ioFrames: Int
    let bufferRequestStatus: OSStatus
    private let bufferLease: DeviceBufferLease
    let direction: Direction
    let unit: AudioUnit
    let ring: LockFreeAudioRingBuffer
    // ring is retained by this endpoint until AUHAL has stopped and disposed.
    // Borrow this precomputed handle in IO, not an ARC-managed property getter.
    let borrowedRing: Unmanaged<LockFreeAudioRingBuffer>
    let channelCount: Int
    let capacity: Int
    let reserveFrames: Int
    let scratch: UnsafeMutablePointer<Float>
    let inputList: UnsafeMutablePointer<AudioBufferList>
    let renderError = Atomic<OSStatus>(noErr)
    let callbackFrames = Atomic<UInt32>(0)
    var lastCallbackFrames: Int { Int(callbackFrames.load(ordering: .relaxed)) }
    var lastRenderError: OSStatus { renderError.load(ordering: .relaxed) }
    private var started = false
    private var initialized = false
    // Consumer-owned. A new output AUHAL can take hundreds of ms to warm up.
    // Discard capture accumulated during that interval on the first actual render.
    var firstPull = true

    init(device: ConsoleAudioDevice, direction: Direction, ring: LockFreeAudioRingBuffer,
         preferredFrames: UInt32?, inputQuantum: Int = 0) throws {
        self.device = device
        self.direction = direction
        self.ring = ring
        borrowedRing = .passUnretained(ring)
        guard device.nominalSampleRate.isFinite && device.nominalSampleRate > 0 else {
            throw AudioPassthroughError(operation: "Device has no usable clock", code: kAudioDeviceUnsupportedFormatError)
        }
        let input = direction == .input
        channelCount = input ? device.inputChannelCount : min(2, device.outputChannelCount)
        guard channelCount > 0 else {
            throw AudioPassthroughError(operation: "Device has no channels for this direction", code: kAudioDeviceUnsupportedFormatError)
        }
        var description = AudioComponentDescription(componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_HALOutput, componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0, componentFlagsMask: 0)
        guard let component = AudioComponentFindNext(nil, &description) else {
            throw AudioPassthroughError(operation: "Find AUHAL", code: kAudio_UnimplementedError)
        }

        bufferLease = try DeviceBufferLease(id: device.id, preferred: preferredFrames)
        ioFrames = bufferLease.frames
        bufferRequestStatus = bufferLease.status
        capacity = max(4096, ioFrames)
        guard channelCount <= Int(UInt32.max) / capacity / MemoryLayout<Float>.stride else {
            throw AudioPassthroughError(operation: "AUHAL slice exceeds AudioBuffer byte capacity", code: kAudio_ParamError)
        }
        // One period of scheduling headroom across independent devices, not added to a
        // nonzero video delay if the requested delay already provides that headroom.
        reserveFrames = max(inputQuantum, Int((Double(ioFrames) * ring.sampleRate / device.nominalSampleRate).rounded(.up))) + 2

        var instance: AudioUnit?
        try HAL.check(AudioComponentInstanceNew(component, &instance), "Create AUHAL")
        guard let instance else { throw AudioPassthroughError(operation: "Missing AUHAL instance", code: kAudio_ParamError) }
        unit = instance
        scratch = .allocate(capacity: input ? capacity * channelCount : 1)
        inputList = .allocate(capacity: 1)
        inputList.initialize(to: AudioBufferList(mNumberBuffers: 1,
            mBuffers: AudioBuffer(mNumberChannels: UInt32(channelCount), mDataByteSize: 0, mData: scratch)))

        try configure(input: input)
    }

    private func set<T>(_ property: AudioUnitPropertyID, _ scope: AudioUnitScope,
                        _ bus: AudioUnitElement, _ value: inout T) throws {
        let status = withUnsafePointer(to: &value) {
            AudioUnitSetProperty(unit, property, scope, bus, $0, UInt32(MemoryLayout<T>.size))
        }
        try HAL.check(status, "Set AUHAL property \(property) scope \(scope) bus \(bus)")
    }

    private func configure(input: Bool) throws {
        var enabled: UInt32 = input ? 1 : 0
        var outputEnabled: UInt32 = input ? 0 : 1
        try set(kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enabled)
        try set(kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &outputEnabled)
        var id = device.id
        try set(kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &id)
        let bytes = UInt32(channelCount * MemoryLayout<Float>.stride)
        var format = AudioStreamBasicDescription(mSampleRate: device.nominalSampleRate,
            mFormatID: kAudioFormatLinearPCM, mFormatFlags: kAudioFormatFlagsNativeFloatPacked,
            mBytesPerPacket: bytes, mFramesPerPacket: 1, mBytesPerFrame: bytes,
            mChannelsPerFrame: UInt32(channelCount), mBitsPerChannel: 32, mReserved: 0)
        try set(kAudioUnitProperty_StreamFormat, input ? kAudioUnitScope_Output : kAudioUnitScope_Input,
                input ? 1 : 0, &format)
        var maxSlice = UInt32(capacity)
        try set(kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxSlice)
        let context = Unmanaged.passUnretained(self).toOpaque()
        if input {
            var callback = AURenderCallbackStruct(inputProc: captureSamples, inputProcRefCon: context)
            var allocateBuffer: UInt32 = 0
            try set(kAudioUnitProperty_ShouldAllocateBuffer, kAudioUnitScope_Output, 1, &allocateBuffer)
            try set(kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &callback)
        } else {
            var callback = AURenderCallbackStruct(inputProc: playSamples, inputProcRefCon: context)
            try set(kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &callback)
        }
        try HAL.check(AudioUnitInitialize(unit), "Initialize \(direction) AUHAL on \(device.name)")
        initialized = true
    }

    func start() throws {
        try HAL.check(AudioOutputUnitStart(unit), "Start \(direction) AUHAL on \(device.name)")
        started = true
    }

    func stop() {
        if started {
            AudioOutputUnitStop(unit)
            started = false
        }
    }

    deinit {
        stop()
        if initialized { AudioUnitUninitialize(unit) }
        AudioComponentInstanceDispose(unit)
        inputList.deinitialize(count: 1)
        inputList.deallocate()
        scratch.deallocate()
    }
}

private func captureSamples(_ context: UnsafeMutableRawPointer, _ flags: UnsafeMutablePointer<AudioUnitRenderActionFlags>,
                            _ time: UnsafePointer<AudioTimeStamp>, _ bus: UInt32, _ count: UInt32,
                            _: UnsafeMutablePointer<AudioBufferList>?) -> OSStatus {
    Unmanaged<HALAudioEndpoint>.fromOpaque(context)._withUnsafeGuaranteedRef { io in
        guard count != 0 else { return noErr }
        io.callbackFrames.store(count, ordering: .relaxed)
        guard count <= io.capacity else { return io.record(kAudioUnitErr_TooManyFramesToProcess) }
        let bytes = count * UInt32(io.channelCount * MemoryLayout<Float>.stride)
        io.inputList.pointee = AudioBufferList(mNumberBuffers: 1, mBuffers:
            AudioBuffer(mNumberChannels: UInt32(io.channelCount), mDataByteSize: bytes, mData: io.scratch))
        let status = AudioUnitRender(io.unit, flags, time, bus, count, io.inputList)
        guard status == noErr else { return io.record(status) }
        // A silent render must never replay previous scratch contents.
        let source: UnsafeMutablePointer<Float>
        if flags.pointee.contains(.unitRenderAction_OutputIsSilence) {
            io.scratch.update(repeating: 0, count: Int(count) * io.channelCount)
            source = io.scratch
        } else {
            guard let samples = interleavedSamples(io.inputList, frames: count, channels: io.channelCount) else {
                return io.record(kAudio_ParamError)
            }
            source = samples
        }
        _ = io.borrowedRing._withUnsafeGuaranteedRef { $0.write(source, frames: Int(count), channels: io.channelCount) }
        return noErr
    }
}

private func playSamples(_ context: UnsafeMutableRawPointer, _: UnsafeMutablePointer<AudioUnitRenderActionFlags>,
                         _: UnsafePointer<AudioTimeStamp>, _: UInt32, _ count: UInt32,
                         _ data: UnsafeMutablePointer<AudioBufferList>?) -> OSStatus {
    Unmanaged<HALAudioEndpoint>.fromOpaque(context)._withUnsafeGuaranteedRef { io in
        guard count != 0 else { return noErr }
        io.callbackFrames.store(count, ordering: .relaxed)
        guard count <= io.capacity else { return io.record(kAudioUnitErr_TooManyFramesToProcess) }
        guard let samples = interleavedSamples(data, frames: count, channels: io.channelCount) else {
            return io.record(kAudio_ParamError)
        }
        io.borrowedRing._withUnsafeGuaranteedRef { ring in
            if io.firstPull {
                ring.discardQueuedAudio()
                io.firstPull = false
            }
            ring.render(into: samples, frames: Int(count), outputRate: io.device.nominalSampleRate,
                        reserveFrames: io.reserveFrames, mono: io.channelCount == 1)
        }
        return noErr
    }
}

extension HALAudioEndpoint {
    fileprivate func record(_ status: OSStatus) -> OSStatus {
        renderError.store(status, ordering: .relaxed)
        return status
    }
}

/// Both AUHAL client formats are explicitly negotiated as native, packed Float32.
/// The hardware stream layout itself (e.g. two stereo USB streams) is not the client layout.
@inline(__always)
func interleavedSamples(_ list: UnsafeMutablePointer<AudioBufferList>?, frames: UInt32,
                        channels: Int) -> UnsafeMutablePointer<Float>? {
    guard let list, list.pointee.mNumberBuffers == 1 else { return nil }
    let buffer = list.pointee.mBuffers
    guard buffer.mNumberChannels == channels, let data = buffer.mData,
          Int(buffer.mDataByteSize) >= Int(frames) * channels * MemoryLayout<Float>.stride else { return nil }
    return data.assumingMemoryBound(to: Float.self)
}


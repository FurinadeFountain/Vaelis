import Compression
import CoreVideo
import Darwin
import Foundation
import Metal
import Synchronization
import VaelisCore

private let clipMagic = Data("VLCL0001".utf8)
private let packetHeaderSize = 32
private let clipLimit: UInt64 = 2_800_000_000

private struct ClipError: LocalizedError {
    let errorDescription: String?
    init(_ detail: String) { errorDescription = "Raw clip: " + detail }
}

private extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ n: T) {
        Swift.withUnsafeBytes(of: n.littleEndian) { append(contentsOf: $0) }
    }

    func integer<T: FixedWidthInteger>(at offset: Int) -> T {
        withUnsafeBytes { T(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: T.self)) }
    }
}

public struct RawClipHeader: Codable, Equatable, Sendable {
    public let width, height: Int
    public let pixelFormat, colorRange, transport: String
    public let nominalFPS: Double
    public let compression, createdAtISO8601: String

    public init(width: Int, height: Int, pixelFormat: PixelFormatKind, colorRange: ColorRangeMode,
                transport: UVCTransport, nominalFPS: Double) {
        self.width = width
        self.height = height
        self.pixelFormat = pixelFormat.rawValue
        self.colorRange = colorRange.rawValue
        self.transport = transport.label
        self.nominalFPS = nominalFPS
        compression = "lz4"
        createdAtISO8601 = Date().ISO8601Format()
    }
}

/// Only the active rows of a plane are serialized; IOSurface stride is not part of the format.
private struct ClipLayout: Sendable {
    let width, height, count: Int
    let planar: Bool
    let range: ColorRangeMode
    var fourCC: OSType { planar ? kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange : kCVPixelFormatType_422YpCbCr8_yuvs }
    // Room for incompressible blocks and Apple's LZ4 framing.
    var compressedCapacity: Int { count + count / 255 + 256 }

    init(_ header: RawClipHeader) throws {
        width = header.width
        height = header.height
        planar = header.pixelFormat == "420v"
        guard (planar || header.pixelFormat == "yuvs"),
              (1...16384).contains(width), (1...16384).contains(height), width.isMultiple(of: 2),
              !planar || height.isMultiple(of: 2), header.nominalFPS.isFinite, header.nominalFPS > 0,
              header.compression == "lz4", ["raw", "mjpeg/dmb1"].contains(header.transport),
              let range = ColorRangeMode(rawValue: header.colorRange) else { throw ClipError("unsupported header") }
        self.range = range
        count = planar ? width * height * 3 / 2 : width * height * 2
    }

    func copyRows(buffer: CVPixelBuffer, bytes: UnsafeMutableRawPointer, packing: Bool) throws {
        guard CVPixelBufferGetWidth(buffer) == width, CVPixelBufferGetHeight(buffer) == height,
              CVPixelBufferGetPixelFormatType(buffer) == fourCC,
              CVPixelBufferGetPlaneCount(buffer) == (planar ? 2 : 0) else { throw ClipError("sample layout changed") }
        let flags: CVPixelBufferLockFlags = packing ? .readOnly : []
        let status = CVPixelBufferLockBaseAddress(buffer, flags)
        guard status == kCVReturnSuccess else { throw ClipError("pixel buffer lock failed (\(status))") }
        defer { CVPixelBufferUnlockBaseAddress(buffer, flags) }
        var offset = 0
        for plane in 0..<(planar ? 2 : 1) {
            let rowBytes = planar ? width : width * 2
            let rows = plane == 0 ? height : height / 2
            let stride = planar ? CVPixelBufferGetBytesPerRowOfPlane(buffer, plane) : CVPixelBufferGetBytesPerRow(buffer)
            let address = planar ? CVPixelBufferGetBaseAddressOfPlane(buffer, plane) : CVPixelBufferGetBaseAddress(buffer)
            guard let address, stride >= rowBytes,
                  !planar || (CVPixelBufferGetHeightOfPlane(buffer, plane) == rows
                              && CVPixelBufferGetWidthOfPlane(buffer, plane) == (plane == 0 ? width : width / 2))
            else { throw ClipError("missing or short pixel plane") }
            let contiguous = stride == rowBytes
            let length = contiguous ? rows * rowBytes : rowBytes
            for row in 0..<(contiguous ? 1 : rows) {
                let packed = bytes + offset
                let surface = address + row * stride
                if packing { memcpy(packed, surface, length) } else { memcpy(surface, packed, length) }
                offset += length
            }
        }
    }
}

/// Single serial sample producer; disk operations never take the admission lock.
/// Each staging slot has one owner, moving from pool to producer to writer and back.
public final class RawClipRecorder: @unchecked Sendable {
    public static let durationPresets: [Double] = [3, 5, 8]

    public struct RecordingProgress: Sendable {
        public let isRecording: Bool
        public let framesWritten, droppedFrames: Int
        public let bytesWritten: UInt64
        public let elapsedSeconds, targetSeconds: Double
        public let fileURL: URL?
        public let lastError: String?

        static let idle = Self(isRecording: false, framesWritten: 0, droppedFrames: 0, bytesWritten: 0,
                               elapsedSeconds: 0, targetSeconds: 0, fileURL: nil, lastError: nil)
    }

    private final class Slot: @unchecked Sendable {
        var bytes: Data
        init(count: Int) { bytes = Data(count: count) }
    }

    private let writer: DispatchQueue
    private let pending = DispatchGroup(), finished = DispatchGroup()
    private let lock = NSLock()
    private let accepting = Atomic(true)
    var isArmed: Bool { accepting.load(ordering: .acquiring) }
    private var pool: [Slot]
    private var frames = 0, drops = 0
    private var written: UInt64
    private var endedAt: DispatchTime?
    private var closed = false
    private var failure: String?
    private let layout: ClipLayout
    private let handle: FileHandle
    private let url: URL, limit: UInt64, duration: Double
    private let started: DispatchTime, deadline: DispatchTime
    // Writer-only scratch and terminal state.
    private var compressed: Data
    private var hitLimit = false

    public convenience init(to url: URL, header: RawClipHeader, durationSeconds: Double = 5,
                            maxBytes: UInt64 = 2_800_000_000) throws {
        try self.init(to: url, header: header, durationSeconds: durationSeconds, maxBytes: maxBytes,
                      writer: DispatchQueue(label: "Vaelis.rawClip.write", qos: .utility))
    }

    init(to url: URL, header: RawClipHeader, durationSeconds: Double, maxBytes: UInt64,
         writer: DispatchQueue) throws {
        self.writer = writer
        guard durationSeconds.isFinite else { throw ClipError("duration must be finite") }
        layout = try ClipLayout(header)
        duration = min(15, max(1, durationSeconds))
        limit = min(clipLimit, maxBytes)
        self.url = url
        var prefix = clipMagic
        let json = try JSONEncoder().encode(header)
        prefix.appendLE(UInt32(json.count))
        prefix.append(json)
        written = UInt64(prefix.count)
        guard written <= limit else { throw ClipError("size limit is smaller than the header") }
        let attrs = try FileManager.default.attributesOfFileSystem(forPath: url.deletingLastPathComponent().path)
        guard let free = attrs[.systemFreeSize] as? NSNumber, free.uint64Value >= limit + 1_000_000_000 else {
            throw ClipError("need at least \(limit + 1_000_000_000) free bytes on the destination volume")
        }
        // Exclusive creation prevents overwriting an existing clip on a failed or retried start.
        let fd = open(url.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        do { try handle.write(contentsOf: prefix) }
        catch { try? FileManager.default.removeItem(at: url); throw error }
        let count = layout.count
        pool = (0..<6).map { _ in Slot(count: count) }
        compressed = Data(count: layout.compressedCapacity)
        started = .now()
        deadline = started + duration
        finished.enter()
        writer.asyncAfter(deadline: deadline) { [weak self] in self?.finishRecording() }
        if written == limit { finishRecording() }
    }

    public var progress: RecordingProgress {
        lock.withLock {
            RecordingProgress(isRecording: !closed, framesWritten: frames, droppedFrames: drops, bytesWritten: written,
                              elapsedSeconds: Double((endedAt ?? .now()).uptimeNanoseconds - started.uptimeNanoseconds) / 1e9,
                              targetSeconds: duration, fileURL: url, lastError: failure)
        }
    }

    /// Called on the serial AVCapture sample queue, before its GPU admission gate.
    @discardableResult
    public func record(_ image: CVPixelBuffer, frameIndex: UInt64, ptsNs: UInt64, captureHostNs: UInt64) -> Bool {
        guard isArmed else { return false }
        guard DispatchTime.now() < deadline else { finishRecording(); return false }
        let slot: Slot? = lock.withLock {
            guard isArmed else { return nil }
            guard let slot = pool.popLast() else { drops += 1; return nil }
            pending.enter()
            return slot
        }
        guard let slot else { return false }
        do {
            try slot.bytes.withUnsafeMutableBytes { try layout.copyRows(buffer: image, bytes: $0.baseAddress!, packing: true) }
        } catch {
            fail(error)
            pending.leave()
            return false
        }
        writer.async { [self] in
            defer {
                lock.withLock { pool.append(slot) }
                pending.leave()
            }
            guard !hitLimit, lock.withLock({ failure == nil }) else { return }
            do { try write(slot, index: frameIndex, pts: ptsNs, host: captureHostNs) }
            catch { fail(error) }
        }
        return true
    }

    private func write(_ slot: Slot, index: UInt64, pts: UInt64, host: UInt64) throws {
        let size = compressed.withUnsafeMutableBytes { dest in
            slot.bytes.withUnsafeBytes { src in
                compression_encode_buffer(dest.bindMemory(to: UInt8.self).baseAddress!, dest.count,
                                          src.bindMemory(to: UInt8.self).baseAddress!, src.count, nil, COMPRESSION_LZ4)
            }
        }
        guard size > 0 else { throw ClipError("LZ4 encoder failed") }
        let offset = lock.withLock { written }
        let end = offset + UInt64(packetHeaderSize + size)
        guard end <= limit else { hitLimit = true; finishRecording(); return }
        var packet = Data()
        packet.appendLE(index)
        packet.appendLE(pts)
        packet.appendLE(host)
        packet.appendLE(UInt32(layout.count))
        packet.appendLE(UInt32(size))
        do {
            try handle.write(contentsOf: packet)
            try handle.write(contentsOf: compressed.prefix(size))
        } catch {
            try handle.truncate(atOffset: offset)
            throw error
        }
        lock.withLock { frames += 1; written = end }
        if end == limit { hitLimit = true; finishRecording() }
    }

    private func fail(_ error: any Error) {
        lock.withLock { if failure == nil { failure = error.localizedDescription } }
        finishRecording()
    }

    func finishRecording() {
        let first = lock.withLock {
            guard accepting.exchange(false, ordering: .acquiringAndReleasing) else { return false }
            endedAt = min(.now(), deadline)
            return true
        }
        guard first else { return }
        pending.notify(queue: writer) { [self] in
            do { try handle.synchronize() } catch { fail(error) }
            do { try handle.close() } catch { fail(error) }
            compressed = Data()
            lock.withLock { pool.removeAll(); closed = true }
            finished.leave()
        }
    }

    public func stop() async -> RecordingProgress {
        finishRecording()
        await withCheckedContinuation { continuation in
            finished.notify(queue: writer) { continuation.resume() }
        }
        return progress
    }
}

public final class RawClipReader {
    public struct Frame {
        public let pixelBuffer: CVPixelBuffer
        public let frameIndex, ptsNs, captureHostNs: UInt64
    }
    public let header: RawClipHeader
    fileprivate var colorRange: ColorRangeMode { layout.range }
    private let handle: FileHandle
    private let layout: ClipLayout

    public init(url: URL) throws {
        handle = try FileHandle(forReadingFrom: url)
        guard try Self.read(handle, count: 8) == clipMagic else { throw ClipError("incorrect signature") }
        let length: UInt32 = try Self.read(handle, count: 4).integer(at: 0)
        guard length > 0, length <= 65536 else { throw ClipError("invalid JSON header length") }
        header = try JSONDecoder().decode(RawClipHeader.self, from: Self.read(handle, count: Int(length)))
        layout = try ClipLayout(header)
    }

    private static func read(_ handle: FileHandle, count: Int, allowEOF: Bool = false) throws -> Data {
        var bytes = try handle.read(upToCount: count) ?? Data()
        if bytes.isEmpty && allowEOF { return bytes }
        while bytes.count < count {
            guard let chunk = try handle.read(upToCount: count - bytes.count), !chunk.isEmpty else {
                throw ClipError("truncated packet or header")
            }
            bytes.append(chunk)
        }
        return bytes
    }

    public func nextFrame() throws -> Frame? {
        let packet = try Self.read(handle, count: packetHeaderSize, allowEOF: true)
        if packet.isEmpty { return nil }
        let raw: UInt32 = packet.integer(at: 24), size: UInt32 = packet.integer(at: 28)
        guard raw == layout.count, size > 0, size <= layout.compressedCapacity else { throw ClipError("invalid packet sizes") }
        let encoded = try Self.read(handle, count: Int(size))
        var bytes = Data(count: layout.count + 1)
        let n = bytes.withUnsafeMutableBytes { dest in
            encoded.withUnsafeBytes { src in
                compression_decode_buffer(dest.bindMemory(to: UInt8.self).baseAddress!, dest.count,
                                          src.bindMemory(to: UInt8.self).baseAddress!, src.count, nil, COMPRESSION_LZ4)
            }
        }
        guard n == layout.count else { throw ClipError("invalid LZ4 frame") }
        var buffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true, kCVPixelBufferIOSurfacePropertiesKey: [:]]
        let status = CVPixelBufferCreate(nil, layout.width, layout.height, layout.fourCC, attrs as CFDictionary, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw ClipError("pixel buffer allocation failed (\(status))") }
        try bytes.withUnsafeMutableBytes { try layout.copyRows(buffer: buffer, bytes: $0.baseAddress!, packing: false) }
        return Frame(pixelBuffer: buffer, frameIndex: packet.integer(at: 0), ptsNs: packet.integer(at: 8),
                     captureHostNs: packet.integer(at: 16))
    }
}

public actor RawClipFrameSource: FrameSource {
    public nonisolated let header: RawClipHeader
    private let url: URL, bridge: UVCTextureBridge, converter: YCbCrConverter
    private let restoration: CaptureRestorationMode, format: MTLPixelFormat, realtime: Bool
    private var reader: RawClipReader?
    private var origin: (pts: UInt64, clock: ContinuousClock.Instant)?
    private var pacingWait: Task<Void, any Error>?
    private var reading = false

    public init(context: Metal4Context, url: URL, restoration: CaptureRestorationMode = .auto,
                precision: CapturePrecision = .highPrecisionFP16, realtimePacing: Bool = false) throws {
        let reader = try RawClipReader(url: url)
        self.reader = reader
        header = reader.header
        self.url = url
        bridge = try UVCTextureBridge(device: context.device)
        converter = try YCbCrConverter(context: context)
        self.restoration = restoration
        format = precision == .highPrecisionFP16 ? .rgba16Float : .bgra8Unorm
        realtime = realtimePacing
    }

    public func start() throws {
        guard reader == nil else { return }
        let reopened = try RawClipReader(url: url)
        guard reopened.header == header else { throw ClipError("header changed since source creation") }
        reader = reopened
    }

    public func stop() {
        reader = nil
        origin = nil
        pacingWait?.cancel()
    }

    public func nextFrame() async throws -> CapturedFrame? {
        guard let reader else { return nil }
        guard !reading else { throw ClipError("nextFrame already pending") }
        reading = true
        defer { reading = false }
        guard let sample = try reader.nextFrame() else { return nil }
        if realtime {
            let origin = self.origin ?? (pts: sample.ptsNs, clock: ContinuousClock.now)
            self.origin = origin
            if sample.ptsNs > origin.pts {
                let target = origin.clock + .nanoseconds(sample.ptsNs - origin.pts)
                let wait = Task { try await Task.sleep(until: target, clock: .continuous) }
                pacingWait = wait
                defer { pacingWait = nil }
                do {
                    try await withTaskCancellationHandler { try await wait.value } onCancel: { wait.cancel() }
                } catch {
                    if self.reader !== reader { return nil }
                    throw error
                }
            }
        }
        guard self.reader === reader else { return nil }
        let source = try CapturedFrame(pixelBuffer: sample.pixelBuffer, planeViews: bridge.views(for: sample.pixelBuffer),
                                       presentationTimeNs: sample.ptsNs, captureHostTimeNs: sample.captureHostNs,
                                       frameIndex: sample.frameIndex, colorRange: reader.colorRange)
        let frame = try await converter.convert(source, outputFormat: format, restoration: restoration,
                                                isMJPEG: header.transport == "mjpeg/dmb1")
        return self.reader === reader ? frame : nil
    }
}

import AVFoundation
import CoreVideo
import Foundation
import Metal
import OSLog
import VaelisCore

/// USB transport and AVFoundation's output FourCC are independent. A UVC
/// device can advertise raw and decompressed 420v at the very same size/rate.
public enum UVCTransport: String, Sendable, Codable {
    case raw, mjpeg

    public var label: String { self == .raw ? "raw" : "mjpeg/dmb1" }

    init?(format: CMFormatDescription) {
        let key = "com.apple.cmio.format_extension.decompressed_from_format_type" as CFString
        guard let codec = CMFormatDescriptionGetExtension(format, extensionKey: key) else {
            self = .raw
            return
        }
        guard (codec as? NSNumber)?.uint32Value == kCMVideoCodecType_JPEG_OpenDML else { return nil }
        self = .mjpeg
    }
}

public struct UVCCaptureFormat: Sendable {
    public let width, height: Int
    public let pixelFormat: PixelFormatKind
    public let minimumFPS, maximumFPS: Double
    public let transport: UVCTransport

    /// UVC dwFrameInterval has 100 ns ticks. A nominal 60 Hz GC553G2 mode
    /// advertises 166666 ticks (60.000240 Hz); 59.94 Hz is ~167 ticks away.
    public func supports(fps: Double) -> Bool {
        guard fps.isFinite, fps > 0, minimumFPS > 0, maximumFPS > 0 else { return false }
        let period = 1 / fps
        return period >= 1 / maximumFPS - 1e-7 && period <= 1 / minimumFPS + 1e-7
    }
}

public struct UVCCaptureDevice: Sendable {
    public let name, uniqueID: String
    public let formats: [UVCCaptureFormat]
}

private extension PixelFormatKind {
    var uvcFourCC: OSType? {
        switch self {
        case .nv12VideoRange420v: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        case .yuyv422yuvs: kCVPixelFormatType_422YpCbCr8_yuvs
        default: nil
        }
    }
}

struct UVCTextureBridge {
    let cache: CVMetalTextureCache

    init(device: any MTLDevice) throws {
        var cache: CVMetalTextureCache?
        let status = CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
        guard status == kCVReturnSuccess, let cache else {
            throw VaelisError.invalidFrame("CVMetalTextureCacheCreate: \(status)")
        }
        self.cache = cache
    }

    func views(for buffer: CVPixelBuffer) throws -> [CVMetalTexture] {
        func view(_ format: MTLPixelFormat, _ width: Int, _ height: Int, _ plane: Int) throws -> CVMetalTexture {
            var result: CVMetalTexture?
            let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, buffer, nil, format, width, height, plane, &result)
            guard status == kCVReturnSuccess, let result else {
                throw VaelisError.invalidFrame("CVMetalTextureCache view \(format) \(width)x\(height) plane \(plane): \(status)")
            }
            return result
        }
        switch CVPixelBufferGetPixelFormatType(buffer) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
            return try [MTLPixelFormat.r8Unorm, .rg8Unorm].enumerated().map { plane, format in
                try view(format, CVPixelBufferGetWidthOfPlane(buffer, plane), CVPixelBufferGetHeightOfPlane(buffer, plane), plane)
            }
        case kCVPixelFormatType_422YpCbCr8_yuvs:
            return [try view(.gbgr422, CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer), 0)]
        default: throw VaelisError.captureFormatUnavailable("UVC bridge requires native 420v or yuvs input")
        }
    }
}

/// Downstream may hold an RGB frame across inference and presentation, but it
/// must never hold the driver's IOSurface for that long.
actor UVCIngestRing {
    private final class Slot {
        let texture: any MTLTexture
        weak var reader: CapturedFrame?
        var writing = false
        init(_ texture: any MTLTexture) { self.texture = texture }
    }

    private let converter: YCbCrConverter
    private let slots: [Slot]
    private weak var previousRGB: CapturedFrame?
    private var previousInputLayout: UInt32?
    private var cursor = 0
    private var ditherRemoval: Bool
    private var restoration: CaptureRestorationMode
    private let isMJPEG: Bool

    init(context: Metal4Context, width: Int, height: Int, count: Int = 12,
         outputFormat: MTLPixelFormat = .bgra8Unorm,
         restoration: CaptureRestorationMode = .off,
         isMJPEG: Bool = false, ditherRemoval: Bool = false) throws {
        let converter = try YCbCrConverter(context: context, fuseDifference: true)
        self.converter = converter
        self.ditherRemoval = ditherRemoval
        self.restoration = restoration
        self.isMJPEG = isMJPEG
        slots = try (0..<count).map { _ in
            Slot(try converter.makeOutput(width: width, height: height, format: outputFormat))
        }
    }

    func setDitherRemoval(_ enabled: Bool) {
        ditherRemoval = enabled
    }

    func setRestoration(_ mode: CaptureRestorationMode) {
        restoration = mode
    }

    private func freeSlot() -> Slot? {
        for _ in slots.indices {
            let slot = slots[cursor]
            cursor = (cursor + 1) % slots.count
            guard !slot.writing, slot.reader == nil else { continue }
            return slot
        }
        return nil
    }

    func ingest(_ frame: CapturedFrame, reclaimingFrom mailbox: FrameMailbox? = nil) async throws -> CapturedFrame? {
        var available = freeSlot()
        // A large mailbox or long-lived downstream leases can exhaust the ring
        // before publish() gets its chance to evict. Prefer the newest sample
        // only if the oldest queued frame can actually release a slot.
        if available == nil, mailbox?.discardUnobservedOldest() == true {
            available = freeSlot()
        }
        guard let slot = available else { return nil }
        slot.writing = true
        defer { slot.writing = false }
        // Promote the weak lease only after reclamation. The submission holds
        // the previous reader through feedback, never between ingests.
        let previous = previousRGB.flatMap { prior -> CapturedFrame? in
            guard prior.frameIndex < frame.frameIndex, frame.frameIndex - prior.frameIndex == 1,
                  prior.presentationTimeNs < frame.presentationTimeNs,
                  prior.width == frame.width, prior.height == frame.height,
                  prior.colorRange == frame.colorRange, previousInputLayout == frame.captureShaderLayout,
                  prior.textures[0].pixelFormat == slot.texture.pixelFormat,
                  prior.textures[0].device.registryID == slot.texture.device.registryID else { return nil }
            return prior
        }
        let rgb = try await converter.convert(frame, into: slot.texture, restoration: restoration, isMJPEG: isMJPEG,
                                              ditherRemoval: ditherRemoval, differenceFrom: previous)
        slot.reader = rgb
        previousRGB = rgb
        previousInputLayout = frame.captureShaderLayout
        return rgb
    }
}

private final class UVCDelegate: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let samples = DispatchQueue(label: "Vaelis.UVC.samples", qos: .userInteractive)
    // Install/remove only on samples. Inactive capture pays just an optional check.
    var recorder: RawClipRecorder?
    let mailbox: FrameMailbox
    let bridge: UVCTextureBridge
    let ring: UVCIngestRing
    // At most one converting and one waiting source surface. The serial delegate
    // never waits for the GPU, and feedback cannot reorder samples in the mailbox.
    let capacity = DispatchSemaphore(value: 2)
    private var tail: Task<Void, Never>?
    let width: Int, height: Int, fourCC: OSType, colorRange: ColorRangeMode
    // Both delegate callbacks run exclusively on the same serial sample queue.
    private var nextIndex: UInt64 = 0
    private var lowRateHintEnabled: Bool
    private let requestedFPS: Double
    private var probeStart: UInt64?
    private var probeIntervals = 0

    init(mailbox: FrameMailbox, context: Metal4Context, width: Int, height: Int, fourCC: OSType, colorRange: ColorRangeMode,
         fps: Double, transport: UVCTransport, restoration: CaptureRestorationMode, precision: CapturePrecision,
         ditherRemoval: Bool) throws {
        requestedFPS = fps
        lowRateHintEnabled = transport == .raw && width == 3840 && height == 2160 && abs(fps - 60) < 0.1
        self.mailbox = mailbox
        bridge = try UVCTextureBridge(device: context.device)
        let format: MTLPixelFormat = precision == .highPrecisionFP16 ? .rgba16Float : .bgra8Unorm
        ring = try UVCIngestRing(context: context, width: width, height: height,
                                 outputFormat: format, restoration: restoration, isMJPEG: transport == .mjpeg, ditherRemoval: ditherRemoval)
        self.width = width
        self.height = height
        self.fourCC = fourCC
        self.colorRange = colorRange
    }

    // Count actual sample callbacks, independent of inference, display and
    // mailbox losses. Ignore a single late frame; report a sustained 2s window.
    private func checkRawInputRate(_ now: UInt64) {
        guard lowRateHintEnabled else { return }
        guard let start = probeStart else { probeStart = now; return }
        probeIntervals += 1
        let seconds = Double(now - start) / 1e9
        guard seconds >= 2 else { return }
        let measured = Double(probeIntervals) / seconds
        if measured < requestedFPS * 0.85 {
            lowRateHintEnabled = false
            let rate = String(format: "%.1f", measured)
            let hint = "Vaelis: raw 4K capture delivered \(rate) fps. For 60 fps try --uvc-transport mjpeg (lossy), or raw 1440p; transport was not changed.\n"
            FileHandle.standardError.write(Data(hint.utf8))
        }
        probeStart = now
        probeIntervals = 0
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        nextIndex += 1
        mailbox.noteDrop()
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let host = DispatchTime.now().uptimeNanoseconds
        checkRawInputRate(host)
        let index = nextIndex
        nextIndex += 1
        guard let image = CMSampleBufferGetImageBuffer(sampleBuffer),
              CVPixelBufferGetPixelFormatType(image) == fourCC,
              CVPixelBufferGetWidth(image) == width, CVPixelBufferGetHeight(image) == height else {
            mailbox.finish(.captureFormatUnavailable("Capture driver changed the negotiated sample format or dimensions"))
            return
        }
        let pts = CMTimeConvertScale(CMSampleBufferGetPresentationTimeStamp(sampleBuffer), timescale: 1_000_000_000, method: .default)
        guard pts.isNumeric, pts.value >= 0 else {
            mailbox.finish(.invalidFrame("Non-numeric or negative capture PTS"))
            return
        }
        if let recorder {
            recorder.record(image, frameIndex: index, ptsNs: UInt64(pts.value), captureHostNs: host)
            if !recorder.isArmed { self.recorder = nil }
        }
        guard capacity.wait(timeout: .now()) == .success else {
            mailbox.noteDrop()
            return
        }
        // Core Video ages unused textures by default; periodic housekeeping
        // is only needed for admitted samples (never flush on a rejected burst).
        if index.isMultiple(of: 60) { CVMetalTextureCacheFlush(bridge.cache, 0) }
        do {
            let frame = try CapturedFrame(pixelBuffer: image, planeViews: bridge.views(for: image),
                                          presentationTimeNs: UInt64(pts.value), captureHostTimeNs: host,
                                          frameIndex: index, colorRange: colorRange)
            let previous = tail
            tail = Task(priority: .high) { [ring, mailbox, capacity] in
                defer { capacity.signal() }
                await previous?.value
                do {
                    if let rgb = try await ring.ingest(frame, reclaimingFrom: mailbox) {
                        mailbox.publish(rgb)
                    } else {
                        mailbox.noteDrop()
                    }
                } catch {
                    mailbox.finish(.gpuExecutionFailed("UVC ingest: \(error.localizedDescription)"))
                }
            }
        } catch {
            capacity.signal()
            mailbox.finish(.invalidFrame("UVC sample \(index): \(error.localizedDescription)"))
        }
    }
}

public actor UVCFrameSource: FrameSource {
    private let context: Metal4Context
    private let transport: UVCTransport
    private let selector: String, width: Int, height: Int, fps: Double
    private let format: PixelFormatKind, colorRange: ColorRangeMode, queueCapacity: Int
    private var ditherRemoval: Bool
    private var restoration: CaptureRestorationMode
    private let precision: CapturePrecision
    private var session: AVCaptureSession?
    private var delegate: UVCDelegate?
    private var recording: RawClipRecorder?
    private var mailbox: FrameMailbox?
    private var observations: [NSObjectProtocol] = []
    private var finalDrops: UInt64 = 0
    public var droppedFrames: UInt64 { mailbox?.dropped ?? finalDrops }

    public init(context: Metal4Context, deviceNameOrUID: String = "GC553G2", width: Int = 3840, height: Int = 2160,
                fps: Double = 60, pixelFormat: PixelFormatKind = .nv12VideoRange420v,
                colorRange: ColorRangeMode = .videoRange, queueCapacity: Int = 2, transport: UVCTransport = .raw,
                restoration: CaptureRestorationMode = .auto, precision: CapturePrecision = .highPrecisionFP16,
                ditherRemoval: Bool = false) {
        self.transport = transport
        self.context = context
        selector = deviceNameOrUID
        self.width = width
        self.height = height
        self.fps = fps
        format = pixelFormat
        self.colorRange = colorRange
        self.queueCapacity = queueCapacity
        self.ditherRemoval = ditherRemoval
        self.restoration = restoration
        self.precision = precision
    }

    public func setDitherRemoval(_ enabled: Bool) async {
        ditherRemoval = enabled
        await delegate?.ring.setDitherRemoval(enabled)
    }

    public func setRestoration(_ mode: CaptureRestorationMode) async {
        restoration = mode
        await delegate?.ring.setRestoration(mode)
    }

    public func startRecording(to url: URL, durationSeconds: Double = 5.0, maxBytes: UInt64 = 2_800_000_000) async throws {
        guard let delegate, session?.isRunning == true else {
            throw VaelisError.captureFormatUnavailable("Start UVC capture before recording")
        }
        guard recording?.progress.isRecording != true else {
            throw VaelisError.captureFormatUnavailable("A raw recording is already active or finalizing")
        }
        let header = RawClipHeader(width: width, height: height, pixelFormat: format, colorRange: colorRange,
                                   transport: transport, nominalFPS: fps)
        let recorder = try RawClipRecorder(to: url, header: header, durationSeconds: durationSeconds, maxBytes: maxBytes)
        recording = recorder
        delegate.samples.sync { delegate.recorder = recorder }
    }

    public func stopRecording() async -> RawClipRecorder.RecordingProgress {
        guard let recording else { return .idle }
        return await recording.stop()
    }

    public func recordingProgress() async -> RawClipRecorder.RecordingProgress { recording?.progress ?? .idle }

    private static func devices() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.external, .builtInWideAngleCamera], mediaType: .video, position: .unspecified).devices
    }

    public static func discoverDevices() -> [UVCCaptureDevice] {
        devices().map { device in
            let formats = device.formats.flatMap { format -> [UVCCaptureFormat] in
                let description = format.formatDescription
                let code = CMFormatDescriptionGetMediaSubType(description)
                guard let transport = UVCTransport(format: description),
                      let kind = [PixelFormatKind.nv12VideoRange420v, .yuyv422yuvs].first(where: { $0.uvcFourCC == code }) else { return [] }
                let size = CMVideoFormatDescriptionGetDimensions(description)
                return format.videoSupportedFrameRateRanges.map { rate in
                    UVCCaptureFormat(width: Int(size.width), height: Int(size.height), pixelFormat: kind,
                                     minimumFPS: rate.minFrameRate, maximumFPS: rate.maxFrameRate, transport: transport)
                }
            }
            return UVCCaptureDevice(name: device.localizedName, uniqueID: device.uniqueID, formats: formats)
        }
    }

    private func resolveDevice() throws -> AVCaptureDevice {
        let devices = Self.devices()
        if let exact = devices.first(where: { $0.uniqueID == selector || $0.localizedName.caseInsensitiveCompare(selector) == .orderedSame }) {
            return exact
        }
        let isGamerUltra = ["GC553G2", "Live Gamer Ultra 2.1"].contains { selector.caseInsensitiveCompare($0) == .orderedSame }
        if isGamerUltra,
           let card = devices.first(where: {
               $0.localizedName.localizedCaseInsensitiveContains("Live Gamer Ultra 2.1") ||
               $0.localizedName.localizedCaseInsensitiveContains("GC553G2") || $0.uniqueID.lowercased().hasSuffix("07ca2553")
           }) { return card }
        throw VaelisError.captureFormatUnavailable("No capture device matching '\(selector)'")
    }

    public func start() async throws {
        if mailbox != nil {
            guard session != nil else { throw VaelisError.captureFormatUnavailable("UVC start is already pending") }
            return
        }
        let device = try resolveDevice()
        guard width > 0, height > 0, fps.isFinite, fps > 0, queueCapacity > 0, let fourCC = format.uvcFourCC else {
            throw VaelisError.captureFormatUnavailable("Invalid UVC dimensions, frame rate, queue capacity or format")
        }
        let (active, duration) = try selectFormat(device: device, fourCC: fourCC)
        let mailbox = FrameMailbox(capacity: queueCapacity)
        self.mailbox = mailbox
        do {
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized: break
            case .notDetermined:
                guard Bundle.main.object(forInfoDictionaryKey: "NSCameraUsageDescription") != nil,
                      await AVCaptureDevice.requestAccess(for: .video) else {
                    throw VaelisError.captureFormatUnavailable("Camera permission is required for \(device.localizedName); the host needs NSCameraUsageDescription")
                }
            default: throw VaelisError.captureFormatUnavailable("Camera access denied/restricted for \(device.localizedName)")
            }
            guard self.mailbox === mailbox else { throw CancellationError() }
            try startSession(device: device, fourCC: fourCC, active: active, duration: duration, mailbox: mailbox)
        } catch {
            if self.mailbox === mailbox {
                mailbox.finish(.captureFormatUnavailable(error.localizedDescription))
                stop()
            }
            throw error
        }
    }

    private func selectFormat(device: AVCaptureDevice, fourCC: OSType) throws -> (AVCaptureDevice.Format, CMTime) {
        for candidate in device.formats {
            let description = candidate.formatDescription
            let dimensions = CMVideoFormatDescriptionGetDimensions(description)
            guard UVCTransport(format: description) == transport,
                  dimensions.width == width, dimensions.height == height, CMFormatDescriptionGetMediaSubType(description) == fourCC else { continue }
            for range in candidate.videoSupportedFrameRateRanges {
                let reported = UVCCaptureFormat(width: width, height: height, pixelFormat: format, minimumFPS: range.minFrameRate, maximumFPS: range.maxFrameRate, transport: transport)
                if reported.supports(fps: fps) {
                    let duration = CMTime(seconds: 1 / fps, preferredTimescale: 1_000_000_000)
                    return (candidate, max(range.minFrameDuration, min(duration, range.maxFrameDuration)))
                }
            }
        }
        throw VaelisError.captureFormatUnavailable("\(device.localizedName) \(width)x\(height)@\(fps) \(format.rawValue) transport=\(transport.label)")
    }

    private func startSession(device: AVCaptureDevice, fourCC: OSType, active: AVCaptureDevice.Format,
                              duration: CMTime, mailbox: FrameMailbox) throws {
        let requested = "\(device.localizedName) \(width)x\(height)@\(fps) \(format.rawValue) transport=\(transport.label)"
        let session = AVCaptureSession()
        let output = AVCaptureVideoDataOutput()
        let input: AVCaptureDeviceInput
        do { input = try AVCaptureDeviceInput(device: device) }
        catch { throw VaelisError.captureFormatUnavailable("\(requested): \(error.localizedDescription)") }
        let delegate = try UVCDelegate(mailbox: mailbox, context: context, width: width, height: height, fourCC: fourCC, colorRange: colorRange,
                                       fps: fps, transport: transport, restoration: restoration, precision: precision, ditherRemoval: ditherRemoval)
        session.beginConfiguration()
        do {
            guard session.canAddInput(input) else { throw VaelisError.captureFormatUnavailable("\(requested): cannot add input") }
            session.addInput(input)
            guard session.canAddOutput(output) else { throw VaelisError.captureFormatUnavailable("\(requested): cannot add output") }
            session.addOutput(output)
            output.alwaysDiscardsLateVideoFrames = true
            // AVFoundation documents an empty dictionary as device-native output.
            // Validate the actual sample before creating zero-copy Metal views.
            output.videoSettings = [:]
            output.setSampleBufferDelegate(delegate, queue: delegate.samples)
        } catch {
            session.commitConfiguration()
            throw VaelisError.captureFormatUnavailable("\(requested): \(error.localizedDescription)")
        }
        session.commitConfiguration()
        self.session = session
        self.delegate = delegate
        let center = NotificationCenter.default
        observations = [
            center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { notification in
                let error = notification.userInfo?[AVCaptureSessionErrorKey] as? NSError
                mailbox.finish(.captureFormatUnavailable("\(requested): \(error?.localizedDescription ?? "runtime error")"))
            },
            center.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification, object: device, queue: nil) { _ in
                mailbox.finish(.captureFormatUnavailable("\(requested): device disconnected"))
            },
            center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { _ in
                mailbox.finish(.captureFormatUnavailable("\(requested): capture interrupted"))
            }
        ]
        // Hold the device configuration lock across startRunning() so macOS AVCaptureSession
        // does not reset activeFormat/frameDuration back to its default preset on start.
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.activeFormat = active
            device.activeVideoMinFrameDuration = duration
            device.activeVideoMaxFrameDuration = duration
            session.startRunning()
        } catch {
            throw VaelisError.captureFormatUnavailable("\(requested): \(error.localizedDescription)")
        }
        guard session.isRunning, device.activeFormat == active,
              CMTimeCompare(device.activeVideoMinFrameDuration, duration) == 0,
              CMTimeCompare(device.activeVideoMaxFrameDuration, duration) == 0 else {
            let actualSize = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
            throw VaelisError.captureFormatUnavailable(
                "\(requested): session did not start at the negotiated format/rate (running=\(session.isRunning) active=\(actualSize.width)x\(actualSize.height) minDur=\(device.activeVideoMinFrameDuration.seconds)s)"
            )
        }
        let fmtLabel = precision == .highPrecisionFP16 ? "private RGBA16F" : "private BGRA8"
        print("Vaelis: UVC \(requested), \(colorRange.rawValue), restoration=\(restoration.rawValue), ditherRemoval=\(ditherRemoval) → \(fmtLabel)")
        Logger(subsystem: "Vaelis", category: "Capture").info("UVC \(requested, privacy: .public) activeFPS=\(1 / duration.seconds) UID=\(device.uniqueID, privacy: .public) range=\(self.colorRange.rawValue, privacy: .public)")
    }

    public func nextFrame() async throws -> CapturedFrame? { try await mailbox?.next() }

    public func stop() {
        recording?.finishRecording()
        mailbox?.finish()
        finalDrops = droppedFrames
        mailbox = nil
        for observation in observations { NotificationCenter.default.removeObserver(observation) }
        observations.removeAll()
        session?.stopRunning()
        session = nil
        delegate = nil
    }
}


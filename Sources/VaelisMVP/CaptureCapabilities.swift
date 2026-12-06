import Foundation
import VaelisCapture
import VaelisCore

struct CaptureResolution: Hashable {
    let width, height: Int
    var pixels: Int { width * height }

    var label: String {
        let suffix = switch (width, height) {
        case (3840, 2160): " (4K)"
        case (2560, 1440): " (2.5K)"
        case (1920, 1080): " (1080p)"
        case (1280, 720): " (720p)"
        default: ""
        }
        return "\(width) × \(height)\(suffix)"
    }
}

extension Options {
    var captureResolution: CaptureResolution {
        get { CaptureResolution(width: width, height: height) }
        set { width = newValue.width; height = newValue.height }
    }
}

struct CaptureCapabilityFilter {
    let device: UVCCaptureDevice?
    let currentResolution: CaptureResolution
    let currentRate: Double
    private static let ntscRates = [(integer: 30.0, fractional: 29.97), (integer: 60.0, fractional: 59.94)]

    init(device: UVCCaptureDevice?, draft: Options) {
        self.device = device
        currentResolution = draft.captureResolution
        currentRate = draft.fps
    }

    static func selectedDevice(_ selector: String, in devices: [UVCCaptureDevice]) -> UVCCaptureDevice? {
        if let exact = devices.first(where: { $0.uniqueID == selector || $0.name.caseInsensitiveCompare(selector) == .orderedSame }) {
            return exact
        }
        let isCardAlias = ["GC553G2", "Live Gamer Ultra 2.1"].contains { $0.caseInsensitiveCompare(selector) == .orderedSame }
        return devices.first {
            $0.name.localizedCaseInsensitiveContains(selector) ||
                (isCardAlias && ($0.uniqueID.lowercased().hasSuffix("07ca2553") ||
                    $0.name.localizedCaseInsensitiveContains("Live Gamer Ultra 2.1") ||
                    $0.name.localizedCaseInsensitiveContains("GC553G2")))
        }
    }

    var supportedResolutions: [CaptureResolution] {
        let sizes: Set<CaptureResolution>
        if let device {
            let all = Set(device.formats.map { CaptureResolution(width: $0.width, height: $0.height) })
            let hd = all.filter { $0.width >= 1280 && $0.height >= 720 }
            sizes = hd.isEmpty ? all : hd.union(all.intersection([currentResolution]))
        } else {
            sizes = [CaptureResolution(width: 3840, height: 2160), CaptureResolution(width: 2560, height: 1440),
                     CaptureResolution(width: 1920, height: 1080), CaptureResolution(width: 1280, height: 720), currentResolution]
        }
        return sizes.sorted { ($0.pixels, $0.width) > ($1.pixels, $1.width) }
    }

    func supportedTransports(width: Int, height: Int) -> [UVCTransport] {
        let choices: [UVCTransport] = [.raw, .mjpeg]
        guard let device else { return choices }
        return choices.filter { transport in
            device.formats.contains { $0.width == width && $0.height == height && $0.transport == transport }
        }
    }

    func supportedPixelFormats(width: Int, height: Int, transport: UVCTransport) -> [PixelFormatKind] {
        let choices: [PixelFormatKind] = [.nv12VideoRange420v, .yuyv422yuvs]
        guard let device else { return choices }
        return choices.filter { kind in
            device.formats.contains { $0.width == width && $0.height == height && $0.transport == transport && $0.pixelFormat == kind }
        }
    }

    func supportedRates(width: Int, height: Int, transport: UVCTransport, pixelFormat: PixelFormatKind) -> [Double] {
        let standards: [Double] = [30, 50, 60, 120, 144, 240]
        guard let device else { return Set(standards + [currentRate]).sorted() }
        let formats = device.formats.filter {
            $0.width == width && $0.height == height && $0.transport == transport && $0.pixelFormat == pixelFormat
        }
        func supports(_ fps: Double) -> Bool { formats.contains { $0.supports(fps: fps) } }
        var rates = Set(standards.filter(supports))
        for (integer, fractional) in Self.ntscRates where !rates.contains(integer) && supports(fractional) {
            rates.insert(fractional)
        }
        // Preserve a supported custom rate unless it is the NTSC variant of an offered integer.
        let listedNTSC = Self.ntscRates.contains {
            (rates.contains($0.integer) || rates.contains($0.fractional)) && abs(currentRate - $0.fractional) < 0.001
        }
        if supports(currentRate), !listedNTSC { rates.insert(currentRate) }
        // A device may advertise only nonstandard modes (e.g. a fixed 25 Hz).
        if rates.isEmpty { rates.formUnion(formats.map(\.maximumFPS).filter(supports)) }
        return rates.sorted()
    }

    static func reconcile(_ draft: inout Options, device: UVCCaptureDevice?) {
        guard draft.mode == "uvc", let device else { return }
        let filter = Self(device: device, draft: draft)
        let current = draft.captureResolution
        let sizes = filter.supportedResolutions
        if !sizes.contains(current), let closest = sizes.min(by: { abs($0.pixels - current.pixels) < abs($1.pixels - current.pixels) }) {
            draft.captureResolution = closest
        }
        let transports = filter.supportedTransports(width: draft.width, height: draft.height)
        if !transports.contains(draft.transport), let first = transports.first { draft.transport = first }
        let kinds = filter.supportedPixelFormats(width: draft.width, height: draft.height, transport: draft.transport)
        if !kinds.contains(draft.format), let first = kinds.first { draft.format = first }
        let rates = filter.supportedRates(width: draft.width, height: draft.height, transport: draft.transport, pixelFormat: draft.format)
        guard !rates.contains(draft.fps) else { return }
        if let ntsc = ntscRates.first(where: { abs(draft.fps - $0.fractional) < 0.001 }),
           let nominal = [ntsc.integer, ntsc.fractional].first(where: rates.contains) {
            draft.fps = nominal
        } else if let preferred = rates.last(where: { $0 <= draft.fps }) ?? rates.first {
            draft.fps = preferred
        }
    }
}

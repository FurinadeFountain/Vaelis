import Foundation
import VaelisCore
import VaelisCapture
import VaelisFlow
import VaelisDisplay
import VaelisAudio

struct UsageError: LocalizedError {
    var errorDescription: String? { message }
    let message: String
    init(_ message: String) { self.message = message }
}

enum Backend: String, Sendable {
    case aneHybrid = "ane-hybrid", metal4, gpu = "coreml-gpu", ane = "coreml-ane", all = "coreml-all", identity, passthrough
    var units: FlowComputeUnits? {
        switch self {
        case .gpu: .cpuAndGPU
        case .ane: .cpuAndNeuralEngine
        case .all: .all
        default: nil
        }
    }
}

enum HardwareTierPreset: String, CaseIterable, Codable, Sendable {
    case proMaxUltra4K, highFPS1440p, lightweight1080p, zeroLatencyPassthrough

    var title: String { title(in: .en) }

    func title(in language: AppLanguage) -> String {
        switch self {
        case .proMaxUltra4K: language.text("Pro / Max / Ultra — 4K 插帧", "Pro / Max / Ultra — 4K")
        case .highFPS1440p: language.text("高帧率 — 1440p 插帧", "High frame rate — 1440p")
        case .lightweight1080p: language.text("轻量模式 — 1080p", "Lightweight — 1080p")
        case .zeroLatencyPassthrough: language.text("4K 零延迟直通", "4K passthrough")
        }
    }
}

enum DownmixSelection: String, CaseIterable, Codable {
    case auto, ch12, ch34, fourToTwo = "4to2", mono
    func mode(channels: Int) -> AudioDownmixMode {
        switch self {
        // Multi-channel USB HDMI capture cards (e.g. GC553G2 4ch) carry main HDMI stereo on ch 1–2
        // and 3.5 mm party-chat/AUX on ch 3–4; keep ch 1–2 unity gain unless 4to2 is explicitly selected.
        case .auto, .ch12: .stereoCh12
        case .ch34: .stereoCh34
        case .fourToTwo: .downmix4To2
        case .mono: .monoSum
        }
    }
}

struct DesktopControls: Codable, Equatable, Sendable {
    var color = DisplayColorSettings(casStrength: 0.15, scalerMode: .lanczos3AR)
    var split = SplitCompareState()
    var protection = HUDProtectionPreset.actionRPG
    var lastStaticGuard: Bool?
    var lastProtection: HUDProtectionPreset?
    var customHUDRects: [HUDMaskRect] = []
    var ditherRemoval = false
    var fastMotionFallback = true
    var staticGuard = true
    var muted = false
    var syncAudio = true
    var recordTelemetryLog = true
    var language = AppLanguage.system
    var restoration = CaptureRestorationMode.auto
    var precision = CapturePrecision.highPrecisionFP16

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let saved = try c.decodeIfPresent(DisplayColorSettings.self, forKey: .color) { color = saved }
        split = try c.decodeIfPresent(SplitCompareState.self, forKey: .split) ?? SplitCompareState()
        protection = try c.decodeIfPresent(HUDProtectionPreset.self, forKey: .protection) ?? .actionRPG
        lastStaticGuard = try c.decodeIfPresent(Bool.self, forKey: .lastStaticGuard)
        lastProtection = try c.decodeIfPresent(HUDProtectionPreset.self, forKey: .lastProtection)
        customHUDRects = try c.decodeIfPresent([VaelisCore.HUDMaskRect].self, forKey: .customHUDRects) ?? []
        ditherRemoval = try c.decodeIfPresent(Bool.self, forKey: .ditherRemoval) ?? false
        fastMotionFallback = try c.decodeIfPresent(Bool.self, forKey: .fastMotionFallback) ?? true
        staticGuard = try c.decodeIfPresent(Bool.self, forKey: .staticGuard) ?? true
        muted = try c.decodeIfPresent(Bool.self, forKey: .muted) ?? false
        syncAudio = try c.decodeIfPresent(Bool.self, forKey: .syncAudio) ?? true
        recordTelemetryLog = try c.decodeIfPresent(Bool.self, forKey: .recordTelemetryLog) ?? true
        language = try c.decodeIfPresent(AppLanguage.self, forKey: .language) ?? .system
        restoration = try c.decodeIfPresent(CaptureRestorationMode.self, forKey: .restoration) ?? .auto
        precision = try c.decodeIfPresent(CapturePrecision.self, forKey: .precision) ?? .highPrecisionFP16
    }
}

struct StoredPreferences: Codable {
    var arguments: [String]
    var controls: DesktopControls
    var preset: HardwareTierPreset
    static let key = "Vaelis.Settings.v1"
}

struct Options: Sendable {
    static let usage = """
    VaelisMVP [--list-devices | --benchmark | --eval-clip PATH] [options]
      --mode synthetic|uvc    --cadence 30in60|60native    --device NAME-OR-UID
      --width W --height H    --fps HZ --format 420v|yuvs --range video|full
      --uvc-transport raw|mjpeg (default raw; mjpeg is lossy, decoded by macOS)
      --backend ane-hybrid|metal4|coreml-gpu|coreml-ane|coreml-all|identity|passthrough
      --preset proMaxUltra4K|highFPS1440p|lightweight1080p|zeroLatencyPassthrough
      --audio on|off --audio-input NAME-OR-UID --audio-output NAME-OR-UID
      --downmix ch12|ch34|4to2|mono --audio-trim-ms MS --hud-protect [--hud-mask none|actionRPG|openWorld|shooter]
      --multiplier 2|3|4      --scale 0.25|0.33|0.375|0.5        --model PATH
      --target-rate 60|120    (alias: --target)
      --hud on|off            --log-telemetry
      --frames N              --output-width W --output-height H
      --report-json PATH      --report-md PATH
      --eval-out DIR          --eval-mode spatial|vfi-loo|alternating|xdr-pq
      --restoration auto|off|chromaOnly|mjpeg --scaler lanczos3AR|metalFX
      --edr-boost 1...4 --edr-vibrance 0...50 (%) --edr-headroom RATIO --sdr-nits N (xdr-pq only)
      --sharpen PERCENT (0...60) --max-frames N
    Clip export defaults to native dimensions, auto restoration, Lanczos3-AR and 0% sharpening.
    With --benchmark alone, run the L1 matrix; explicitly setting a backend,
    model, scale or cadence benchmarks just that configuration. N counts measured
    midpoint/original pairs (default 120). Synthetic input is always 60 Hz BGRA8 RGB.
    """
    var evalClip: String?, evalOut: String?, maxEvalFrames: Int?
    var evalMode = ClipEvalMode.spatial
    var evalScaler = DisplayScalerMode.lanczos3AR
    var sharpenPercent = 0
    var edrBoost: Float = 1, edrVibrancePercent: Float = 0, edrHeadroom: Float = 4, sdrNits: Float = 400
    var evalNativeSize = true

    var list = false, bench = false, hud = true, log = false, single = false
    var mode = "synthetic", device = "GC553G2", fps = 60.0
    var width = 3840, height = 2160, outputWidth = 5120, outputHeight = 2880, frames = 120
    var format = PixelFormatKind.nv12VideoRange420v, range = ColorRangeMode.videoRange
    var cadence = CadenceMode.fps30In60, backend = Backend.gpu
    private var selectedScale: FlowScale?
    var scale: FlowScale {
        get {
            if let selectedScale { return selectedScale }
            if backend == .aneHybrid { return .threeEighths }
            return preset == .proMaxUltra4K && width == 3840 && height == 2160 && backend.units != nil ? .third : .quarter
        }
        set { selectedScale = newValue }
    }
    var multiplier = InterpolationMultiplier.x2
    var controls = DesktopControls()
    var preset = HardwareTierPreset.proMaxUltra4K
    var enableAudio: Bool?, audioInput: String?, audioOutput: String?
    var audioTrim = 0.0, downmix = DownmixSelection.auto
    var audioEnabled: Bool { enableAudio ?? (!bench && mode == "uvc") }
    var protectionEnabled = true
    var protection: HUDProtectionConfig {
        guard protectionEnabled else { return .disabled }
        return HUDProtectionConfig(preset: controls.protection, customRects: controls.customHUDRects,
                                   staticGuardEnabled: controls.staticGuard)
    }
    var transport = UVCTransport.raw
    var sourceDescription: String {
        mode == "uvc" ? "transport=\(transport.label) sourceFormat=\(format.rawValue)" : "source=synthetic sourceFormat=bgra8Unorm"
    }
    var target: Int?, model: String?, json: String?, md: String?
    func multiplier(for cadence: CadenceMode) -> InterpolationMultiplier {
        switch cadence {
        case .fps40In120: .x3
        case .fps30In60: multiplier
        case .fps60Native, .unknown: .x2
        }
    }

    var fastTransport: Bool { mode == "uvc" && fps >= 119 }

    func displayHz(for cadence: CadenceMode) -> Int {
        if let target { return target }
        // Unique 120 Hz input has no lower cadence to lock onto (.unknown).
        if fastTransport { return 120 }
        if backend == .passthrough { return 60 }
        return multiplier != .x2 || cadence == .fps60Native || cadence == .fps40In120 ? 120 : 60
    }

    func suppressesLiveInterpolation(for cadence: CadenceMode) -> Bool {
        target == 60 && (cadence == .fps60Native || fastTransport)
    }
    var hz: Int { displayHz(for: cadence) }

    mutating func selectPreset(_ value: HardwareTierPreset) {
        preset = value
        width = value == .highFPS1440p ? 2560 : value == .lightweight1080p ? 1920 : 3840
        height = width * 9 / 16
        fps = 60
        format = .nv12VideoRange420v
        range = .videoRange
        backend = switch value {
        case .proMaxUltra4K: .aneHybrid
        case .highFPS1440p: .gpu
        case .lightweight1080p, .zeroLatencyPassthrough: .passthrough
        }
        cadence = value == .highFPS1440p ? .fps60Native : .fps30In60
        target = value == .highFPS1440p ? 120 : nil
        controls.protection = .actionRPG
        let defaults = DesktopControls()
        controls.color.scalerMode = defaults.color.scalerMode
        controls.color.casStrength = defaults.color.casStrength
        controls.restoration = defaults.restoration
        controls.precision = defaults.precision
        protectionEnabled = true
        multiplier = .x2
        selectedScale = nil
        model = nil
    }

    init(_ arguments: [String], restore: Bool = false) throws {
        let args = arguments.filter { !$0.hasPrefix("-psn_") }
        var restored = false
        if restore, let data = UserDefaults.standard.data(forKey: StoredPreferences.key) {
            let saved = try JSONDecoder().decode(StoredPreferences.self, from: data)
            // Older preference records without an explicit engine predate hybrid.
            let legacyEngine = saved.arguments.contains("--backend") ? [] : ["--backend", Backend.gpu.rawValue]
            self = try Options(saved.arguments + legacyEngine)
            restored = true
            controls = saved.controls
            preset = saved.preset
        } else if restore && args.isEmpty {
            mode = "uvc"
        }
        if let index = args.firstIndex(of: "--preset"), args.indices.contains(index + 1),
           let requested = HardwareTierPreset(rawValue: args[index + 1]) { selectPreset(requested) }
        var input = args.makeIterator()
        var seen = Set<String>()
        while let argument = input.next() {
            let key = argument == "--target" ? "--target-rate" : argument
            guard seen.insert(key).inserted else { throw UsageError("Duplicate option: \(key)") }
            switch key {
            case "--hud-protect": protectionEnabled = true; continue
            case "--benchmark": bench = true; continue
            case "--list-devices": list = true; continue
            case "--log-telemetry": log = true; continue
            default: break
            }
            guard let value = input.next(), !value.hasPrefix("--") else { throw UsageError("Missing value or unknown option: \(key)") }
            func choice(_ allowed: String...) throws -> String {
                guard allowed.contains(value) else { throw UsageError("\(key) expects \(allowed.joined(separator: "|"))") }
                return value
            }
            func integer(_ limit: Int) throws -> Int {
                guard let n = Int(value), (1...limit).contains(n) else { throw UsageError("\(key) expects 1...\(limit)") }
                return n
            }
            switch key {
            case "--hud-mask":
                guard let preset = HUDProtectionPreset(rawValue: value), preset != .custom else {
                    throw UsageError("--hud-mask expects none|actionRPG|openWorld|shooter")
                }
                controls.protection = preset
            case "--preset":
                guard HardwareTierPreset(rawValue: value) != nil else { throw UsageError("Unknown preset: \(value)") }
            case "--audio": enableAudio = try choice("on", "off") == "on"
            case "--audio-input": audioInput = value
            case "--audio-output": audioOutput = value
            case "--audio-trim-ms":
                guard let ms = Double(value), ms.isFinite else { throw UsageError("Invalid audio trim") }
                audioTrim = ms
            case "--downmix":
                guard let selected = DownmixSelection(rawValue: value) else { throw UsageError("Unknown downmix: \(value)") }
                downmix = selected
            case "--mode": mode = try choice("synthetic", "uvc")
            case "--device": device = value
            case "--width": width = try integer(16384)
            case "--height": height = try integer(16384)
            case "--fps":
                guard let hz = Double(value), hz.isFinite, hz > 0 else { throw UsageError("Invalid FPS") }
                fps = hz
            case "--format": format = try choice("420v", "yuvs") == "420v" ? .nv12VideoRange420v : .yuyv422yuvs
            case "--uvc-transport":
                guard let selected = UVCTransport(rawValue: ["dmb1", "mjpeg/dmb1"].contains(value) ? "mjpeg" : value) else { throw UsageError("--uvc-transport expects raw|mjpeg") }
                transport = selected
            case "--range": range = try choice("video", "full") == "video" ? .videoRange : .fullRange
            case "--hud": hud = try choice("on", "off") == "on"
            case "--cadence": cadence = try choice("30in60", "60native") == "30in60" ? .fps30In60 : .fps60Native
            case "--multiplier":
                guard let n = Int(value), let m = InterpolationMultiplier(rawValue: n) else { throw UsageError("--multiplier expects 2|3|4") }
                multiplier = m
            case "--scale":
                switch value {
                case "0.25": scale = .quarter
                case "0.33", "1/3": scale = .third
                case "0.375", "3/8": scale = .threeEighths
                case "0.5": scale = .half
                default: throw UsageError("--scale expects 0.25|0.33|0.375|0.5")
                }
            case "--backend":
                guard let b = Backend(rawValue: value) else { throw UsageError("Unknown backend: \(value)") }
                backend = b
            case "--target-rate": target = Int(try choice("60", "120"))
            case "--eval-clip": evalClip = value
            case "--eval-out": evalOut = value
            case "--eval-mode":
                guard let mode = ClipEvalMode(rawValue: value) else { throw UsageError("Unknown eval mode: \(value)") }
                evalMode = mode
            case "--edr-boost":
                guard let n = Float(value), (1...4).contains(n) else { throw UsageError("--edr-boost expects 1...4") }
                edrBoost = n
            case "--edr-vibrance":
                guard let n = Float(value), (0...50).contains(n) else { throw UsageError("--edr-vibrance expects 0...50") }
                edrVibrancePercent = n
            case "--edr-headroom":
                guard let n = Float(value), n.isFinite, n >= 1 else { throw UsageError("--edr-headroom expects >= 1") }
                edrHeadroom = n
            case "--sdr-nits":
                guard let n = Float(value), n > 0, n <= 2000 else { throw UsageError("--sdr-nits expects (0, 2000]") }
                sdrNits = n
            case "--max-frames": maxEvalFrames = try integer(Int.max / 4)
            case "--restoration":
                guard let mode = CaptureRestorationMode(rawValue: value) else { throw UsageError("Unknown restoration: \(value)") }
                controls.restoration = mode
            case "--scaler":
                guard let mode = DisplayScalerMode(rawValue: value) else { throw UsageError("Unknown scaler: \(value)") }
                evalScaler = mode
            case "--sharpen":
                guard let percent = Int(value), (0...60).contains(percent) else { throw UsageError("--sharpen expects 0...60") }
                sharpenPercent = percent
            case "--model": model = value
            case "--frames": frames = try integer(Int.max / 4)
            case "--output-width": outputWidth = try integer(16384)
            case "--output-height": outputHeight = try integer(16384)
            case "--report-json": json = value
            case "--report-md": md = value
            default: throw UsageError("Unknown option: \(key)")
            }
        }
        if seen.contains("--mode"), mode == "synthetic", !seen.contains("--fps") { fps = 60 }
        if seen.contains("--hud-mask") && !seen.contains("--hud-protect") {
            throw UsageError("--hud-mask requires --hud-protect")
        }
        if seen.contains("--backend"), !seen.contains("--model") { model = nil }
        if bench {
            protectionEnabled = seen.contains("--hud-protect")
            if seen.isDisjoint(with: ["--backend", "--preset"]) { backend = .metal4 }
        }
        if bench && (backend == .passthrough || audioEnabled) { throw UsageError("Headless benchmark measures interpolated pairs with audio off") }
        single = !seen.isDisjoint(with: ["--preset", "--backend", "--scale", "--cadence", "--multiplier", "--model", "--target-rate"])
        if list && bench { throw UsageError("Choose device listing or benchmark") }
        if mode == "synthetic", fps != 60 || seen.contains("--range") || seen.contains("--format") || seen.contains("--uvc-transport") {
            throw UsageError("--range/--format/--uvc-transport and non-60 --fps are UVC options; synthetic emits 60 Hz full-range RGB")
        }
        if bench && mode != "synthetic" { throw UsageError("Headless benchmark requires synthetic input") }
        let xdrFlags: Set<String> = ["--edr-boost", "--edr-vibrance", "--edr-headroom", "--sdr-nits"]
        if !seen.isDisjoint(with: xdrFlags), evalClip == nil || evalMode != .xdrPQ {
            throw UsageError("EDR measurements require --eval-clip and --eval-mode xdr-pq")
        }
        if evalClip != nil {
            guard !bench, !list, evalOut != nil else { throw UsageError("--eval-clip requires --eval-out and a dedicated invocation") }
            let allowed: Set<String> = ["--eval-clip", "--eval-out", "--eval-mode", "--restoration", "--scaler", "--sharpen",
                                        "--output-width", "--output-height", "--max-frames", "--backend", "--model", "--scale", "--hud-protect", "--hud-mask"]
            guard seen.isSubset(of: allowed.union(xdrFlags)) else { throw UsageError("Unsupported clip options: \(seen.subtracting(allowed.union(xdrFlags)).sorted())") }
            guard seen.contains("--output-width") == seen.contains("--output-height") else { throw UsageError("Supply both output dimensions") }
            evalNativeSize = !seen.contains("--output-width")
            protectionEnabled = seen.contains("--hud-protect")
            if evalMode.usesFlow && backend == .passthrough { throw UsageError("VFI requires an interpolation backend") }
        } else if !seen.isDisjoint(with: ["--eval-out", "--eval-mode", "--restoration", "--scaler", "--sharpen", "--max-frames"]) {
            throw UsageError("Clip export options require --eval-clip")
        }
        if !bench && evalClip == nil && !seen.isDisjoint(with: ["--report-md","--report-json","--output-width","--output-height","--frames"]) {
            throw UsageError("Benchmark output options require --benchmark")
        }
        if [.identity, .passthrough].contains(backend) && model != nil { throw UsageError("\(backend.rawValue) does not load a model") }
        if !restored, !bench, evalClip == nil, is4K, model == nil,
           seen.isDisjoint(with: ["--backend", "--preset", "--scale"]) {
            backend = .aneHybrid
        }
        try validateHybridSelection()
        if bench, let target, target != (cadence == .fps60Native || multiplier != .x2 ? 120 : 60) { throw UsageError("Benchmark rate must match the track cadence") }
    }

    var is4K: Bool { width == 3840 && height == 2160 }

    private func validateHybridSelection() throws {
        if backend == .aneHybrid, !is4K || scale == .quarter {
            throw UsageError("ane-hybrid supports 3840×2160 at scales 0.33, 0.375 and 0.5")
        }
        if backend != .aneHybrid, scale == .threeEighths {
            throw UsageError("0.375 requires the 4K ane-hybrid backend")
        }
    }

    func savePreferences() throws {
        var args = ["--mode", mode, "--device", device, "--width", String(width), "--height", String(height),
                    "--backend", backend.rawValue, "--multiplier", String(multiplier.rawValue), "--scale", scale.label,
                    "--cadence", cadence == .fps60Native ? "60native" : "30in60",
                    "--hud", hud ? "on" : "off", "--downmix", downmix.rawValue, "--audio-trim-ms", String(audioTrim)]
        if mode == "uvc" {
            args += ["--fps", String(fps), "--uvc-transport", transport.rawValue, "--format", format.rawValue,
                     "--range", range == .videoRange ? "video" : "full"]
        }
        if let target { args += ["--target-rate", String(target)] }
        if let model { args += ["--model", URL(fileURLWithPath: model).standardizedFileURL.path] }
        if let enableAudio { args += ["--audio", enableAudio ? "on" : "off"] }
        if let audioInput { args += ["--audio-input", audioInput] }
        if let audioOutput { args += ["--audio-output", audioOutput] }
        let saved = StoredPreferences(arguments: args, controls: controls, preset: preset)
        UserDefaults.standard.set(try JSONEncoder().encode(saved), forKey: StoredPreferences.key)
    }

    var modelName: String {
        let suffix = backend == .metal4 ? "mtlpackage" : "mlpackage"
        let tag = switch scale {
        case .quarter: "025"
        case .third: "033"
        case .threeEighths: "0375"
        case .half: "05"
        }
        if backend == .aneHybrid { return "rife_v426_scale\(tag)_ane_split" }
        let resolution = switch (width, height) {
        case (3840, 2160): ""
        case (2560, 1440): "_1440p"
        case (1920, 1080): "_1080p"
        default: "_\(width)x\(height)"
        }
        let variant: String
        if backend == .metal4 {
            variant = scale == .quarter ? "_compact_packed" : ""
        } else {
            variant = resolution.isEmpty || scale == .quarter ? "_compact_batch" : ""
        }
        return "rife_v426\(resolution)_scale\(tag)\(variant).\(suffix)"
    }
    var candidates: [URL] {
        if let model { return [URL(fileURLWithPath: model).standardizedFileURL] }
        let relative = "models/weights/" + modelName
        return [URL(fileURLWithPath: relative).standardizedFileURL,
                Bundle.main.resourceURL?.appending(path: relative),
                URL.applicationSupportDirectory.appending(path: "Vaelis/models/" + modelName)].compactMap { $0 }
    }
    var package: URL { candidates.first { FileManager.default.fileExists(atPath: $0.path) } ?? candidates[0] }
    var modelPath: String { package.path }

    func estimator(_ context: Metal4Context) async throws -> any FlowEstimator {
        try validateHybridSelection()
        let label = backend == .identity ? "identity" : package.deletingPathExtension().lastPathComponent
        let spec = try FlowModelSpec(width: width, height: height, scale: scale, modelVersion: label)
        if backend == .identity { return try IdentityFlowEstimator(context: context, spec: spec) }
        if backend == .aneHybrid { return try await ANEHybridFlowEstimator(context: context, spec: spec, package: package) }
        let ext = backend == .metal4 ? "mtlpackage" : "mlpackage"
        guard package.pathExtension == ext, FileManager.default.fileExists(atPath: package.path) else {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: "\(backend.rawValue) requires .\(ext); checked: \(candidates.map(\.path).joined(separator: ", "))")
        }
        if let units = backend.units {
            return try await CoreMLFlowEstimator(context: context, spec: spec, package: package, computeUnits: units)
        }
        return try Metal4MLFlowEstimator(context: context, spec: spec, package: package)
    }
}

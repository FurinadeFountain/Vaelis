import CoreGraphics
import Foundation
import Metal
import VaelisCore

public enum DisplayColorSpace: String, CaseIterable, Sendable, Codable {
    case rec709, sRGB, displayP3

    public var label: String {
        switch self {
        case .rec709: "Rec.709"
        case .sRGB: "sRGB"
        case .displayP3: "Display P3"
        }
    }

    var cgName: CFString {
        switch self {
        case .rec709: CGColorSpace.itur_709
        case .sRGB: CGColorSpace.sRGB
        case .displayP3: CGColorSpace.displayP3
        }
    }
}

public struct EDRSettings: Sendable, Equatable, Codable {
    public static let label = "EDR Auto-HDR (Inverse Tone Mapping)"
    public var isEnabled: Bool
    public var highlightBoost: Float { didSet { highlightBoost = Self.boost(highlightBoost) } }
    public var kneeStart: Float { didSet { kneeStart = Self.knee(kneeStart) } }
    public var maxHeadroomOverride: Float? { didSet { maxHeadroomOverride = maxHeadroomOverride.map(Self.headroom) } }
    /// Constant-luminance Display P3 chroma expansion above the EDR knee.
    public var gamutVibrance: Float { didSet { gamutVibrance = Self.vibrance(gamutVibrance) } }

    public init(isEnabled: Bool = false, highlightBoost: Float = 2.0, kneeStart: Float = 0.70,
                maxHeadroomOverride: Float? = nil, gamutVibrance: Float = 0.0) {
        self.isEnabled = isEnabled
        self.highlightBoost = Self.boost(highlightBoost)
        self.kneeStart = Self.knee(kneeStart)
        self.maxHeadroomOverride = maxHeadroomOverride.map(Self.headroom)
        self.gamutVibrance = Self.vibrance(gamutVibrance)
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(isEnabled: try values.decode(Bool.self, forKey: .isEnabled),
                  highlightBoost: try values.decode(Float.self, forKey: .highlightBoost),
                  kneeStart: try values.decode(Float.self, forKey: .kneeStart),
                  maxHeadroomOverride: try values.decodeIfPresent(Float.self, forKey: .maxHeadroomOverride),
                  gamutVibrance: try values.decodeIfPresent(Float.self, forKey: .gamutVibrance) ?? 0.0)
    }

    func resolvedHeadroom(_ screen: Float) -> Float {
        isEnabled ? (maxHeadroomOverride ?? Self.headroom(screen)) : 1
    }

    private static func boost(_ v: Float) -> Float { v.isFinite ? min(4.0, max(1, v)) : 2.0 }
    private static func knee(_ v: Float) -> Float { v.isFinite ? min(0.999, max(0, v)) : 0.70 }
    private static func headroom(_ v: Float) -> Float { v.isFinite ? max(1, v) : 1 }
    private static func vibrance(_ v: Float) -> Float { v.isFinite ? min(0.5, max(0, v)) : 0.0 }
}

public enum DisplayScalerMode: String, CaseIterable, Codable, Sendable {
    case metalFX, lanczos3AR
}

public struct DisplayColorSettings: Sendable, Equatable, Codable {
    public var colorSpace: DisplayColorSpace
    public var edr: EDRSettings
    public var pacingMode: DisplayPacingMode
    public var scalerMode: DisplayScalerMode
    /// Adaptive luma-only detail enhancement in Rec.709 code space.
    public var casStrength: Float { didSet { casStrength = Self.cas(casStrength) } }

    public init(colorSpace: DisplayColorSpace = .rec709, edr: EDRSettings = .init(), casStrength: Float = 0,
                scalerMode: DisplayScalerMode = .metalFX, pacingMode: DisplayPacingMode = .fixed) {
        self.pacingMode = pacingMode
        self.scalerMode = scalerMode
        self.colorSpace = colorSpace
        self.edr = edr
        self.casStrength = Self.cas(casStrength)
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(colorSpace: try values.decodeIfPresent(DisplayColorSpace.self, forKey: .colorSpace) ?? .rec709,
                  edr: try values.decodeIfPresent(EDRSettings.self, forKey: .edr) ?? .init(),
                  casStrength: try values.decodeIfPresent(Float.self, forKey: .casStrength) ?? 0,
                  scalerMode: try values.decodeIfPresent(DisplayScalerMode.self, forKey: .scalerMode) ?? .metalFX,
                  pacingMode: try values.decodeIfPresent(DisplayPacingMode.self, forKey: .pacingMode) ?? .fixed)
    }

    private static func cas(_ v: Float) -> Float { v.isFinite ? min(0.6, max(0, v)) : 0 }

    var pixelFormat: MTLPixelFormat { edr.isEnabled ? .rgba16Float : .bgra8Unorm }
}

public struct SplitCompareState: Sendable, Equatable, Codable {
    public var isEnabled: Bool
    public var dividerPosition: Float { didSet { dividerPosition = Self.clamp(dividerPosition) } }

    public init(isEnabled: Bool = false, dividerPosition: Float = 0.5) {
        self.isEnabled = isEnabled
        self.dividerPosition = Self.clamp(dividerPosition)
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(isEnabled: try values.decode(Bool.self, forKey: .isEnabled),
                  dividerPosition: try values.decode(Float.self, forKey: .dividerPosition))
    }

    private static func clamp(_ v: Float) -> Float { v.isFinite ? min(0.95, max(0.05, v)) : 0.5 }
}

/// Hints from pre-decode, 8-bit luma statistics only. Excursions can also
/// represent video footroom/headroom; the caller owns explicit range selection.
public enum VideoRangeAnalyzer {
    public static func hint(minLuma: UInt8, maxLuma: UInt8) -> ColorRangeMode {
        minLuma < 16 || maxLuma > 235 ? .fullRange : .videoRange
    }
}

public struct XDRCalibrationRecommendation: Sendable, Equatable {
    public let presetNameZh: String
    public let presetNameEn: String
    public let highlightBoost: Float
    public let gamutVibrance: Float

    /// Computes hardware-aware EDR recommendations from the live display's active headroom.
    public static func presets(activeHeadroom: Float) -> [XDRCalibrationRecommendation] {
        let h = max(1.0, activeHeadroom)
        let dimBoost = min(4.0, max(1.0, (min(1.6, 1.0 + (h - 1.0) * 0.50) * 10).rounded() / 10))
        let balBoost = min(4.0, max(1.0, (min(2.0, 1.0 + (h - 1.0) * 0.75) * 10).rounded() / 10))
        let vivBoost = min(4.0, max(1.0, (min(2.5, 1.0 + (h - 1.0) * 0.90) * 10).rounded() / 10))
        return [
            .init(presetNameZh: "暗室忠实", presetNameEn: "Dim Room", highlightBoost: dimBoost, gamutVibrance: 0.0),
            .init(presetNameZh: "XDR 均衡（推荐）", presetNameEn: "XDR Balanced", highlightBoost: balBoost, gamutVibrance: 0.0),
            .init(presetNameZh: "鲜艳高光", presetNameEn: "Vivid HDR", highlightBoost: vivBoost, gamutVibrance: 0.12),
        ]
    }
}

struct CompositeOptions: Sendable {
    var color = DisplayColorSettings()
    var split = SplitCompareState()
    var screenHeadroom: Float = 1
    var calibrationPattern = false
    var isNeeded: Bool {
        calibrationPattern || split.isEnabled || color.edr.isEnabled ||
        color.colorSpace != .rec709 || color.casStrength > 0
    }
}

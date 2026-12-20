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

public enum EDRDisplayPolicy: String, CaseIterable, Sendable, Codable {
    case auto, forceSDR, forceEDR
}

public enum DisplayScaleMode: String, CaseIterable, Sendable, Codable {
    case fit, fill
}

public struct DisplayScreenProfile: Sendable, Equatable {
    public let displayID: UInt32
    public let localizedName: String
    public let backingScaleFactor: CGFloat
    public let frame: CGRect
    public let visibleFrame: CGRect
    public let potentialEDRHeadroom: Float
    public let activeEDRHeadroom: Float
    public let maxFramesPerSecond: Int
    public let hasScreen: Bool

    public init(displayID: UInt32 = 0, localizedName: String = "Display", backingScaleFactor: CGFloat = 2,
                frame: CGRect = .zero, visibleFrame: CGRect = .zero,
                potentialEDRHeadroom: Float = 1, activeEDRHeadroom: Float = 1,
                maxFramesPerSecond: Int = 120, hasScreen: Bool = false) {
        self.displayID = displayID
        self.localizedName = localizedName
        self.backingScaleFactor = max(1, backingScaleFactor)
        self.frame = frame
        self.visibleFrame = visibleFrame
        self.potentialEDRHeadroom = potentialEDRHeadroom.isFinite ? max(1, potentialEDRHeadroom) : 1
        self.activeEDRHeadroom = activeEDRHeadroom.isFinite ? max(1, activeEDRHeadroom) : 1
        self.maxFramesPerSecond = max(24, maxFramesPerSecond)
        self.hasScreen = hasScreen
    }

    /// Screens with potential headroom > 1.05 expose true macOS EDR compositing.
    /// Sidecar extended displays, SDR monitors, and SDR virtual screens report 1.0.
    public var supportsEDR: Bool { potentialEDRHeadroom > 1.05 }

    public func resolvedEDREnabled(for settings: EDRSettings) -> Bool {
        guard settings.isEnabled else { return false }
        switch settings.policy {
        case .forceSDR: return false
        case .forceEDR: return true
        case .auto:
            if settings.maxHeadroomOverride != nil { return true }
            // Unknown/headless windows without an attached NSScreen keep requested EDR.
            return hasScreen ? supportsEDR : true
        }
    }

    public func resolvedEDRHeadroom(for settings: EDRSettings) -> Float {
        guard resolvedEDREnabled(for: settings) else { return 1 }
        return settings.maxHeadroomOverride ?? max(1, activeEDRHeadroom)
    }

    /// Computes a centered, aspect-preserving rect inside `container` for `.fit` (letterbox/pillarbox)
    /// or `.fill` (aspect-preserving edge crop) with zero distortion.
    public static func fittedContentRect(in container: CGRect, aspectRatio: CGSize?, mode: DisplayScaleMode) -> CGRect {
        guard !container.isEmpty else { return container }
        guard let aspectRatio, aspectRatio.width > 0, aspectRatio.height > 0 else { return container }
        let targetAspect = aspectRatio.width / aspectRatio.height
        let containerAspect = container.width / container.height
        if abs(targetAspect - containerAspect) < 0.0005 { return container }
        let width: CGFloat
        let height: CGFloat
        switch mode {
        case .fit:
            if containerAspect > targetAspect {
                height = container.height
                width = height * targetAspect
            } else {
                width = container.width
                height = width / targetAspect
            }
        case .fill:
            if containerAspect > targetAspect {
                width = container.width
                height = width / targetAspect
            } else {
                height = container.height
                width = height * targetAspect
            }
        }
        return CGRect(x: container.midX - width / 2, y: container.midY - height / 2,
                      width: width, height: height)
    }

    /// When a windowed frame overflows a smaller target display (e.g. Studio Display -> Sidecar iPad / MacBook),
    /// computes the largest aspect-preserving frame that fits cleanly inside `visibleFrame`.
    /// Returns `nil` when `current` already fits within `visibleFrame`.
    public static func fittedWindowFrame(current: CGRect, visibleFrame: CGRect, aspectRatio: CGSize?,
                                         minSize: CGSize = CGSize(width: 480, height: 270)) -> CGRect? {
        guard visibleFrame.width > 100, visibleFrame.height > 100 else { return nil }
        let overflows = current.width > visibleFrame.width + 1 || current.height > visibleFrame.height + 1
        let targetAspect: CGFloat? = aspectRatio.flatMap { ($0.width > 0 && $0.height > 0) ? $0.width / $0.height : nil }
        let ratioBroken: Bool = {
            guard let targetAspect, current.width > 0, current.height > 0 else { return false }
            let actual = current.width / current.height
            return abs(actual - targetAspect) / targetAspect > 0.02
        }()
        guard overflows || ratioBroken else { return nil }
        let maxW = max(min(minSize.width, visibleFrame.width), min(current.width, visibleFrame.width))
        let maxH = max(min(minSize.height, visibleFrame.height), min(current.height, visibleFrame.height))
        let width: CGFloat
        let height: CGFloat
        if let targetAspect {
            if maxW / maxH > targetAspect {
                height = maxH
                width = (height * targetAspect).rounded()
            } else {
                width = maxW
                height = (width / targetAspect).rounded()
            }
        } else {
            width = maxW.rounded()
            height = maxH.rounded()
        }
        let clampedX = min(max(current.midX - width / 2, visibleFrame.minX), visibleFrame.maxX - width)
        let clampedY = min(max(current.midY - height / 2, visibleFrame.minY), visibleFrame.maxY - height)
        return CGRect(x: clampedX.rounded(), y: clampedY.rounded(), width: width, height: height)
    }
}

public struct EDRSettings: Sendable, Equatable, Codable {
    public static let label = "EDR Auto-HDR (Inverse Tone Mapping)"
    public var isEnabled: Bool
    public var policy: EDRDisplayPolicy
    public var highlightBoost: Float { didSet { highlightBoost = Self.boost(highlightBoost) } }
    public var kneeStart: Float { didSet { kneeStart = Self.knee(kneeStart) } }
    public var maxHeadroomOverride: Float? { didSet { maxHeadroomOverride = maxHeadroomOverride.map(Self.headroom) } }
    /// Constant-luminance Display P3 chroma expansion above the EDR knee.
    public var gamutVibrance: Float { didSet { gamutVibrance = Self.vibrance(gamutVibrance) } }

    public init(isEnabled: Bool = false, highlightBoost: Float = 2.0, kneeStart: Float = 0.70,
                maxHeadroomOverride: Float? = nil, gamutVibrance: Float = 0.0,
                policy: EDRDisplayPolicy = .auto) {
        self.isEnabled = isEnabled
        self.policy = policy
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
                  gamutVibrance: try values.decodeIfPresent(Float.self, forKey: .gamutVibrance) ?? 0.0,
                  policy: try values.decodeIfPresent(EDRDisplayPolicy.self, forKey: .policy) ?? .auto)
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
    public var scaleMode: DisplayScaleMode
    /// Adaptive luma-only detail enhancement in Rec.709 code space.
    public var casStrength: Float { didSet { casStrength = Self.cas(casStrength) } }

    public init(colorSpace: DisplayColorSpace = .rec709, edr: EDRSettings = .init(), casStrength: Float = 0,
                scalerMode: DisplayScalerMode = .metalFX, pacingMode: DisplayPacingMode = .fixed,
                scaleMode: DisplayScaleMode = .fit) {
        self.pacingMode = pacingMode
        self.scalerMode = scalerMode
        self.scaleMode = scaleMode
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
                  pacingMode: try values.decodeIfPresent(DisplayPacingMode.self, forKey: .pacingMode) ?? .fixed,
                  scaleMode: try values.decodeIfPresent(DisplayScaleMode.self, forKey: .scaleMode) ?? .fit)
    }

    private static func cas(_ v: Float) -> Float { v.isFinite ? min(0.6, max(0, v)) : 0 }

    public func resolvedForDisplay(effectiveEDR: Bool) -> DisplayColorSettings {
        var copy = self
        copy.edr.isEnabled = effectiveEDR
        return copy
    }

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

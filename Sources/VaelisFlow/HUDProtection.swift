import VaelisCore

public typealias HUDMaskRect = VaelisCore.HUDMaskRect

public enum HUDProtectionPreset: String, Sendable, CaseIterable, Codable {
    case none, actionRPG, openWorld, shooter, custom
}

public struct HUDProtectionConfig: Sendable, Equatable, Codable {
    public static let disabled = Self()
    public static let defaultGameplay = Self(preset: .actionRPG)
    public var isEnabled: Bool
    public var staticGuardEnabled: Bool
    public var staticDiffThreshold: Float {
        didSet { staticDiffThreshold = Self.unit(staticDiffThreshold, fallback: 0.035) }
    }
    public var staticEdgeBoost: Float {
        didSet { staticEdgeBoost = Self.unit(staticEdgeBoost, fallback: 0.5) }
    }
    public var featherPixels: Float {
        didSet { featherPixels = Self.feather(featherPixels) }
    }
    public var rects: [HUDMaskRect] {
        didSet { if rects.count > 8 { rects = Array(rects.prefix(8)) } }
    }

    public init(isEnabled: Bool = false, staticGuardEnabled: Bool = true, staticDiffThreshold: Float = 0.035,
                staticEdgeBoost: Float = 0.5, featherPixels: Float = 6, rects: [HUDMaskRect] = []) {
        self.isEnabled = isEnabled
        self.staticGuardEnabled = staticGuardEnabled
        self.staticDiffThreshold = Self.unit(staticDiffThreshold, fallback: 0.035)
        self.staticEdgeBoost = Self.unit(staticEdgeBoost, fallback: 0.5)
        self.featherPixels = Self.feather(featherPixels)
        self.rects = Array(rects.prefix(8))
    }

    public init(preset: HUDProtectionPreset, customRects: [HUDMaskRect] = [], staticGuardEnabled: Bool = true) {
        let map = HUDMaskRect(x: 0, y: 0, width: 0.19, height: 0.25)
        let crosshair = HUDMaskRect(x: 0.49, y: 0.48, width: 0.02, height: 0.04)
        let bar = HUDMaskRect(x: 0.24, y: 0.91, width: 0.52, height: 0.09)
        let masks: [HUDMaskRect]
        switch preset {
        case .none: masks = []
        case .actionRPG: masks = [map, crosshair, bar]
        case .openWorld: masks = [map, HUDMaskRect(x: 0.77, y: 0, width: 0.23, height: 0.24), bar]
        case .shooter: masks = [crosshair, HUDMaskRect(x: 0, y: 0.88, width: 0.2, height: 0.12),
                               HUDMaskRect(x: 0.8, y: 0.88, width: 0.2, height: 0.12)]
        case .custom: masks = customRects
        }
        self.init(isEnabled: preset != .none || staticGuardEnabled, staticGuardEnabled: staticGuardEnabled, rects: masks)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(isEnabled: c.decode(Bool.self, forKey: .isEnabled),
                      staticGuardEnabled: c.decode(Bool.self, forKey: .staticGuardEnabled),
                      staticDiffThreshold: c.decode(Float.self, forKey: .staticDiffThreshold),
                      staticEdgeBoost: c.decode(Float.self, forKey: .staticEdgeBoost),
                      featherPixels: c.decode(Float.self, forKey: .featherPixels),
                      rects: c.decode([HUDMaskRect].self, forKey: .rects))
    }

    private static func unit(_ v: Float, fallback: Float) -> Float {
        v.isFinite ? min(1, max(0, v)) : fallback
    }

    private static func feather(_ v: Float) -> Float { v.isFinite ? max(0, v) : 6 }
}

/// Mirrors the Metal struct in FlowShaders. Snapshotted once per encoding;
/// there are no arrays, pointers, or separately allocated rectangle buffers.
struct HUDProtectionParams: Sendable {
    var count: UInt32 = 0
    var guardEnabled: UInt32 = 0
    var threshold: Float
    var edgeBoost: Float
    var feather: Float
    var bounds: InlineArray<8, SIMD4<Float>> = .init(repeating: .zero)

    func nativeBounds(width: Int, height: Int) -> Self {
        var pixels = self
        let scale = SIMD4(Float(width),Float(height),Float(width),Float(height))
        for i in 0..<Int(count) { pixels.bounds[i] *= scale }
        return pixels
    }

    init(_ config: HUDProtectionConfig) {
        threshold = config.staticDiffThreshold
        edgeBoost = config.staticEdgeBoost
        feather = config.featherPixels
        guard config.isEnabled else { return }
        guardEnabled = config.staticGuardEnabled && threshold > 0 ? 1 : 0
        for rect in config.rects where rect.width > 0 && rect.height > 0 {
            bounds[Int(count)] = [rect.x, rect.y, rect.x + rect.width, rect.y + rect.height]
            count += 1
        }
    }
}

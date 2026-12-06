import Foundation

/// User-selectable interface language for Vaelis desktop UI and HUD.
public enum AppLanguage: String, CaseIterable, Codable, Sendable {
    case system
    case zhHans = "zh-Hans"
    case en

    /// Resolves `.system` against the host's preferred languages.
    public var isChinese: Bool {
        switch self {
        case .zhHans: return true
        case .en: return false
        case .system:
            return Locale.preferredLanguages.first?.lowercased().hasPrefix("zh") ?? false
        }
    }

    public func text(_ zh: String, _ en: String) -> String {
        isChinese ? zh : en
    }

    public func displayName(in current: AppLanguage) -> String {
        switch self {
        case .system: return current.text("跟随系统 (System)", "System Default")
        case .zhHans: return "简体中文"
        case .en: return "English"
        }
    }
}

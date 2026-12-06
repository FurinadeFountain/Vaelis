import Foundation

/// GPU capture-stage image restoration applied during YCbCr -> RGB ingest.
public enum CaptureRestorationMode: String, CaseIterable, Codable, Sendable {
    /// Automatically selects full MJPEG restoration for `mjpeg/dmb1` and luma-guided chroma reconstruction for `raw`.
    case auto
    /// Full MJPEG/dmb1 restoration: luma-guided 4:2:0 chroma + adaptive 8x8 DCT deblocking + edge-preserving debanding.
    case mjpeg
    /// Luma-guided joint-bilateral chroma reconstruction only (no spatial filtering).
    case chromaOnly
    /// Nearest-neighbor decode matching legacy baseline.
    case off

    /// Numeric kernel mode passed to CaptureShaders (0 = off, 1 = chromaOnly, 2 = mjpeg).
    public func resolvedKernelMode(isMJPEG: Bool) -> UInt32 {
        switch self {
        case .off: return 0
        case .chromaOnly: return 1
        case .mjpeg: return 2
        case .auto: return isMJPEG ? 2 : 1
        }
    }

    public func title(in language: AppLanguage) -> String {
        switch self {
        case .auto:
            return language.text("自动（MJPEG 完整还原 / Raw 色度重建）", "Auto (MJPEG full / Raw chroma)")
        case .mjpeg:
            return language.text("MJPEG 完整还原（色度 + 8×8 去块 + 去色带）", "Full MJPEG (chroma + deblock + deband)")
        case .chromaOnly:
            return language.text("仅亮度引导色度重建（零滤波）", "Luma-guided chroma only")
        case .off:
            return language.text("关闭（原始最近邻解码）", "Off (raw nearest decode)")
        }
    }
}

/// Internal RGB working precision between UVC capture, optical-flow warp, MetalFX and display composite.
public enum CapturePrecision: String, CaseIterable, Codable, Sendable {
    /// Full 16-bit floating point (rgba16Float): preserves fractional YCbCr/deband gradients end-to-end into XDR EDR.
    case highPrecisionFP16
    /// Legacy 8-bit normalized BGRA (bgra8Unorm): half capture-ring memory footprint.
    case standard8Bit

    public func title(in language: AppLanguage) -> String {
        switch self {
        case .highPrecisionFP16:
            return language.text("16-bit FP16 高精度（推荐，适配 XDR）", "16-bit FP16 (recommended for XDR)")
        case .standard8Bit:
            return language.text("8-bit 标准（低显存）", "8-bit standard (lower memory)")
        }
    }
}

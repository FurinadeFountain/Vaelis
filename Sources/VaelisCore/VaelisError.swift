import Foundation

public enum VaelisError: Error, LocalizedError {
    case metal4Unsupported(device: String)
    case metal4SetupFailed(String)
    case shaderCompilationFailed(name: String, diagnostics: String)
    case modelLoadFailed(url: URL, diagnostics: String)
    case captureFormatUnavailable(String)
    case invalidFrame(String)
    case invalidFlowShape(width: Int, height: Int)
    case gpuExecutionFailed(String)

    public var errorDescription: String? {
        switch self {
        case let .metal4Unsupported(device):
            "Metal 4 is required; the selected device (\(device)) does not support it."
        case let .metal4SetupFailed(detail):
            "Could not initialize Metal 4: \(detail)"
        case let .shaderCompilationFailed(name, diagnostics):
            "Could not compile Metal shader '\(name)': \(diagnostics)"
        case let .modelLoadFailed(url, diagnostics):
            "Could not load model at \(url.path): \(diagnostics)"
        case let .captureFormatUnavailable(detail):
            "Requested capture format unavailable: \(detail)"
        case let .invalidFrame(detail):
            "Frame storage or format mismatch: \(detail)"
        case let .invalidFlowShape(width, height):
            "Flow input must have positive dimensions; received \(width)×\(height)."
        case let .gpuExecutionFailed(detail):
            "Metal 4 submission failed: \(detail)"
        }
    }
}

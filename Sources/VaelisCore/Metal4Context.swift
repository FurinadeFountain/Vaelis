import Foundation
import Metal

#if !os(macOS) || !arch(arm64)
#error("Vaelis requires native arm64 macOS.")
#endif

public struct Metal4Context: Sendable {
    public let device: any MTLDevice
    public let commandQueue: any MTL4CommandQueue
    public let compiler: any MTL4Compiler

    public init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) throws {
        guard let device, device.supportsFamily(.metal4) else {
            throw VaelisError.metal4Unsupported(device: device?.name ?? "no system GPU")
        }
        self.device = device
        do {
            commandQueue = try device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
            compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        } catch {
            throw VaelisError.metal4SetupFailed(String(describing: error as NSError))
        }
    }

    public func makeLibrary(source: String, name: String) throws -> any MTLLibrary {
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        let descriptor = MTL4LibraryDescriptor()
        descriptor.name = name
        descriptor.source = source
        descriptor.options = options
        do {
            return try compiler.makeLibrary(descriptor: descriptor)
        } catch {
            throw VaelisError.shaderCompilationFailed(name: name, diagnostics: String(describing: error as NSError))
        }
    }
}

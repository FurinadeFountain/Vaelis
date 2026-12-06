import CoreML
import CryptoKit
import Darwin
import Foundation

/// Startup-only loader. Compiled packages are shared between processes and compute-unit selections.
public struct CoreMLModelCache: Sendable {
    public let directory: URL

    public init(directory: URL = URL.cachesDirectory.appending(path: "Vaelis/CoreML")) {
        self.directory = directory
    }

    public func load(package: URL, computeUnits: FlowComputeUnits) async throws -> MLModel {
        let compiled = try await compiledModel(at: package)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits.mlComputeUnits
        do {
            return try await MLModel.load(contentsOf: compiled, configuration: configuration)
        } catch {
            throw VaelisError.modelLoadFailed(url: compiled, diagnostics: "Selection: \(computeUnits.rawValue). \(error)")
        }
    }

    public func compiledModel(at package: URL) async throws -> URL {
        let fm = FileManager.default
        guard package.pathExtension == "mlpackage" else {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: "Expected a .mlpackage directory")
        }
        do {
            let key = try Self.cacheKey(for: package)
            let destination = directory.appending(path: "\(key).mlmodelc")
            if fm.fileExists(atPath: destination.path) { return destination }
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)

            let compiled = try await MLModel.compileModel(at: package)
            defer { try? fm.removeItem(at: compiled) } // Core ML returns a caller-owned temporary URL.
            let staging = directory.appending(path: ".\(UUID().uuidString).mlmodelc")
            defer { try? fm.removeItem(at: staging) } // Never remove the published package.
            try fm.copyItem(at: compiled, to: staging)
            // The temporary compiler directory can be on a different volume. Publish
            // only the complete, same-volume copy; concurrent compilers never overwrite it.
            if renamex_np(staging.path, destination.path, UInt32(RENAME_EXCL)) != 0 {
                let code = errno
                guard code == EEXIST else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(code)) }
            }
            return destination
        } catch {
            throw VaelisError.modelLoadFailed(url: package, diagnostics: "Compile/cache at \(directory.path): \(error)")
        }
    }

    public static func metalPackage(alongside package: URL) throws -> URL {
        let url = package.deletingPathExtension().appendingPathExtension("mtlpackage")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VaelisError.modelLoadFailed(url: url, diagnostics: "Install the matching Metal ML export beside \(package.lastPathComponent)")
        }
        return url
    }

    private static func cacheKey(for package: URL) throws -> String {
        let fm = FileManager.default
        var hash = SHA256()
        hash.update(data: Data(("Vaelis-arm64-v1:" + ProcessInfo.processInfo.operatingSystemVersionString + "\0").utf8))
        // Delimited relative names plus fixed-size file digests distinguish packages
        // even when nested weights change without touching the root directory's timestamp.
        func visit(_ directory: URL, prefix: String, ancestors: Set<URL>) throws {
            let canonical = directory.resolvingSymlinksInPath().standardizedFileURL
            guard !ancestors.contains(canonical) else {
                throw VaelisError.modelLoadFailed(url: canonical, diagnostics: "Directory cycle inside model package")
            }
            let children = try fm.contentsOfDirectory(at: canonical, includingPropertiesForKeys: [.isDirectoryKey])
            for child in children.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let name = prefix + child.lastPathComponent
                let resolved = child.resolvingSymlinksInPath()
                let values = try resolved.resourceValues(forKeys: [.isDirectoryKey])
                if values.isDirectory == true {
                    try visit(resolved, prefix: name + "/", ancestors: ancestors.union([canonical]))
                } else {
                    hash.update(data: Data((name + "\0").utf8))
                    let content = try Data(contentsOf: resolved, options: .mappedIfSafe)
                    hash.update(data: Data(SHA256.hash(data: content)))
                }
            }
        }
        try visit(package, prefix: "", ancestors: [])
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

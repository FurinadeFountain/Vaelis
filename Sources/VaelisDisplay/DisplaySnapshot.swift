import CoreGraphics
import Foundation
import ImageIO
import Metal
import Synchronization
import UniformTypeIdentifiers
import VaelisCore

public struct DisplaySnapshotResult: Sendable {
    public let url: URL
    public let width: Int
    public let height: Int
    public let isHDRPQ: Bool
}

struct SnapshotState: Sendable {
    let frame: CapturedFrame
    let reference: CapturedFrame
    let options: CompositeOptions
    let width, height: Int
}

private actor SnapshotRenderers {
    private var renderers: [UInt64: Metal4FXUpscaler] = [:]
    private var waiters: [UInt64: [CheckedContinuation<Void, Never>]] = [:]

    func render(_ state: SnapshotState, context: Metal4Context) async throws -> OffscreenDisplayFrame {
        let id = context.device.registryID
        let renderer: Metal4FXUpscaler
        if let cached = renderers[id] {
            renderer = cached
        } else {
            renderer = try Metal4FXUpscaler(context: context)
            renderers[id] = renderer
        }
        // Actor reentrancy alone cannot protect the single GPU slot across await.
        // A non-nil FIFO means this device is busy. Hand the lease to its next save.
        if waiters[id] != nil {
            await withCheckedContinuation { waiters[id]!.append($0) }
        } else {
            waiters[id] = []
        }
        defer {
            if waiters[id]!.isEmpty { waiters[id] = nil }
            else { waiters[id]!.removeFirst().resume() }
        }
        try Task.checkCancellation()
        return try await renderer.renderOffscreen(state.frame, width: state.width, height: state.height,
                                                  originalReference: state.reference, options: state.options,
                                                  storageMode: .shared)
    }
}

enum DisplaySnapshot {
    private static let renderers = SnapshotRenderers()
    private static let pqTables = Mutex<[Int: [UInt16]]>([:])

    @concurrent static func write(_ state: SnapshotState, context: Metal4Context, to url: URL,
                                  sdrNits: Float) async throws -> DisplaySnapshotResult {
        guard url.isFileURL else { throw VaelisError.invalidFrame("Snapshot destination must be a file URL") }
        let rendered = try await renderers.render(state, context: context)
        let color = state.options.color
        let image = try makeImage(texture: rendered.frame.textures[0], color: color, sdrNits: sdrNits)
        let temp = url.deletingLastPathComponent().appendingPathComponent(".vaelis-\(UUID().uuidString).png")
        let files = FileManager.default
        defer { try? files.removeItem(at: temp) }
        guard let destination = CGImageDestinationCreateWithURL(temp as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { throw VaelisError.invalidFrame("Cannot create PNG at \(temp.path)") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw VaelisError.invalidFrame("Cannot finalize snapshot PNG") }
        // Same-directory POSIX rename atomically replaces an existing destination,
        // including when two independent saves race to create the same file.
        guard rename(temp.path, url.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        return .init(url: url, width: state.width, height: state.height, isHDRPQ: color.edr.isEnabled)
    }

    private static func pqCodes(sdrNits: Float) -> [UInt16] {
        let clamped = sdrNits.isNaN ? Float(400) : min(2000, max(0, sdrNits))
        let key = Int((clamped * 10).rounded())
        return pqTables.withLock { tables in
            if let cached = tables[key] { return cached }
            let nits = Double(key) / 10
            let codes = (0...Int(UInt16.max)).map { bits -> UInt16 in
                let linear = Double(Float16(bitPattern: UInt16(bits)))
                let l = min(0.2, max(0, linear * nits / 10000))
                let power = pow(l, 2610 / 16384)
                let pq = pow((3424 / 4096 + 2413 / 128 * power) / (1 + 2392 / 128 * power), 2523 / 32)
                let tenBit = Int((pq * 1023).rounded())
                return UInt16(tenBit << 6).bigEndian
            }
            // Bound the cache even when callers sweep the SDR white level.
            if tables.count == 4 { tables.removeAll(keepingCapacity: true) }
            tables[key] = codes
            return codes
        }
    }

    private static func makeImage(texture: any MTLTexture, color: DisplayColorSettings, sdrNits: Float) throws -> CGImage {
        let hdr = color.edr.isEnabled
        let width = texture.width, height = texture.height
        let rowBytes = width * (hdr ? 6 : 4)
        var pixels = Data(count: rowBytes * height)
        if hdr {
            let codes = pqCodes(sdrNits: sdrNits)
            let rgba = [UInt16](unsafeUninitializedCapacity: width * height * 4) { buffer, count in
                texture.getBytes(buffer.baseAddress!, bytesPerRow: width * 8,
                                 from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
                count = buffer.count
            }
            pixels.withUnsafeMutableBytes { bytes in
                let output = bytes.bindMemory(to: UInt16.self)
                for i in 0..<(width * height) {
                    output[i * 3] = codes[Int(rgba[i * 4])]
                    output[i * 3 + 1] = codes[Int(rgba[i * 4 + 1])]
                    output[i * 3 + 2] = codes[Int(rgba[i * 4 + 2])]
                }
            }
        } else {
            pixels.withUnsafeMutableBytes { bytes in
                texture.getBytes(bytes.baseAddress!, bytesPerRow: rowBytes,
                                 from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
            }
        }
        let info: CGBitmapInfo = hdr ? .byteOrder16Big : [.byteOrder32Little, .init(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue)]
        let name = hdr ? CGColorSpace.displayP3_PQ : color.colorSpace.cgName
        guard let space = CGColorSpace(name: name), let provider = CGDataProvider(data: pixels as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: hdr ? 16 : 8, bitsPerPixel: hdr ? 48 : 32,
                                  bytesPerRow: rowBytes, space: space, bitmapInfo: info, provider: provider, decode: nil,
                                  shouldInterpolate: false, intent: .defaultIntent)
        else { throw VaelisError.invalidFrame("Cannot construct color-managed snapshot") }
        return image
    }
}

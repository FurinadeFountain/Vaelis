import CoreGraphics
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import VaelisCore

public struct DisplaySnapshotResult: Sendable {
    public let url: URL
    public let width: Int
    public let height: Int
    public let isHDRPQ: Bool
}

enum DisplaySnapshot {
    @concurrent static func write(_ frame: CapturedFrame, reference: CapturedFrame, context: Metal4Context,
                                  width: Int, height: Int, options: CompositeOptions, to url: URL,
                                  sdrNits: Float) async throws -> DisplaySnapshotResult {
        guard url.isFileURL else { throw VaelisError.invalidFrame("Snapshot destination must be a file URL") }
        let renderer = try Metal4FXUpscaler(context: context)
        let rendered = try await renderer.renderOffscreen(frame, width: width, height: height, originalReference: reference,
                                                          options: options, storageMode: .shared)
        let hdr = options.color.edr.isEnabled
        let image = try makeImage(texture: rendered.frame.textures[0], color: options.color, sdrNits: sdrNits)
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
        return .init(url: url, width: width, height: height, isHDRPQ: hdr)
    }

    private static func makeImage(texture: any MTLTexture, color: DisplayColorSettings, sdrNits: Float) throws -> CGImage {
        let hdr = color.edr.isEnabled
        let width = texture.width, height = texture.height
        let rowBytes = width * (hdr ? 6 : 4)
        var pixels = Data(count: rowBytes * height)
        if hdr {
            // Lookup once per FP16 code, not three expensive PQ powers per 5K pixel.
            let nits = sdrNits.isNaN ? Float(400) : min(2000, max(0, sdrNits))
            let codes = (0...Int(UInt16.max)).map { bits -> UInt16 in
                let linear = Double(Float16(bitPattern: UInt16(bits)))
                let l = min(0.2, max(0, linear * Double(nits) / 10000))
                let power = pow(l, 2610 / 16384)
                let pq = pow((3424 / 4096 + 2413 / 128 * power) / (1 + 2392 / 128 * power), 2523 / 32)
                let tenBit = Int((pq * 1023).rounded())
                return UInt16(tenBit << 6).bigEndian
            }
            var row = [UInt16](repeating: 0, count: width * 4)
            pixels.withUnsafeMutableBytes { bytes in
                let output = bytes.bindMemory(to: UInt16.self)
                for y in 0..<height {
                    row.withUnsafeMutableBytes { input in
                        texture.getBytes(input.baseAddress!, bytesPerRow: width * 8,
                                         from: MTLRegionMake2D(0, y, width, 1), mipmapLevel: 0)
                    }
                    for x in 0..<width {
                        let index = (y * width + x) * 3
                        for c in 0..<3 { output[index + c] = codes[Int(row[x * 4 + c])] }
                    }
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

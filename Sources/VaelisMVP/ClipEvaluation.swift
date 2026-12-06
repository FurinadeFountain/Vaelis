import Accelerate
import zlib
import CryptoKit
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import VaelisCapture
import VaelisCore
import VaelisDisplay
import VaelisFlow

enum ClipEvalMode: String, Sendable {
    case spatial, alternating, loo = "vfi-loo", xdrPQ = "xdr-pq"

    var usesFlow: Bool { self == .alternating || self == .loo }
}

private func clipFingerprint(_ url: URL) throws -> String {
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    var hash = SHA256()
    while let bytes = try file.read(upToCount: 1 << 20), !bytes.isEmpty { hash.update(data: bytes) }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
}

private func rationalFPS(_ hz: Double) throws -> String {
    for n in [24_000, 30_000, 60_000, 120_000, 240_000] where abs(hz - Double(n) / 1001) < 0.001 {
        return "\(n)/1001"
    }
    guard let numerator = Int(exactly: (hz * 1_000_000).rounded()), numerator > 0 else {
        throw UsageError("Invalid nominal clip frame rate: \(hz)")
    }
    var a = numerator, b = 1_000_000
    while b != 0 { (a, b) = (b, a % b) }
    return "\(numerator / a)/\(1_000_000 / a)"
}

// Offline only: blit the private display texture unchanged (SDR BGRA8 or linear EDR RGBA16F).
private struct ClipPNGWriter {
    let queue: any MTLCommandQueue
    let staging: any MTLBuffer
    let width, height, stride: Int

    let format: MTLPixelFormat

    init(device: any MTLDevice, width: Int, height: Int, format: MTLPixelFormat) throws {
        self.format = format
        self.width = width
        self.height = height
        stride = (width * (format == .rgba16Float ? 8 : 4) + 255) & ~255
        guard let queue = device.makeCommandQueue(),
              let staging = device.makeBuffer(length: stride * height, options: .storageModeShared) else {
            throw UsageError("Could not allocate PNG readback buffer")
        }
        self.queue = queue
        self.staging = staging
    }

    func readback(_ frame: CapturedFrame) throws {
        guard let texture = frame.textures.first, texture.pixelFormat == format,
              texture.width == width, texture.height == height,
              let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() else {
            throw UsageError("Expected a readable \(format) render at \(width)×\(height)")
        }
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
                  sourceSize: .init(width: width, height: height, depth: 1), to: staging,
                  destinationOffset: 0, destinationBytesPerRow: stride, destinationBytesPerImage: stride * height)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { throw command.error ?? UsageError("PNG readback failed") }
    }

    func writeSDR(to url: URL) throws {
        try autoreleasepool {
            // The writer finishes synchronously before this buffer is reused.
            guard let provider = CGDataProvider(dataInfo: nil, data: staging.contents(), size: staging.length,
                                                releaseData: { _, _, _ in }),
                  let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                      bytesPerRow: stride, space: space,
                                      bitmapInfo: [.byteOrder32Little, .init(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue)],
                                      provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
                  let sink = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
                throw UsageError("Could not create RGB8 PNG at \(url.path)")
            }
            CGImageDestinationAddImage(sink, image, nil)
            guard CGImageDestinationFinalize(sink) else { throw UsageError("Could not finish \(url.path)") }
        }
    }
}

func exportClip(_ path: String, to destination: String, options: Options) async throws {
    let fm = FileManager.default, url = URL(fileURLWithPath: path)
    let root = URL(fileURLWithPath: destination, isDirectory: true)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    guard try fm.contentsOfDirectory(atPath: root.path).isEmpty else { throw UsageError("--eval-out must be new or empty") }
    let frames = root.appending(path: "frames", directoryHint: .isDirectory)
    // Exclusive mkdir: two producers must never share the same output sequence.
    guard mkdir(frames.path, 0o755) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    var complete = false
    defer { if !complete { try? fm.removeItem(at: frames) } }

    let digest = try clipFingerprint(url)
    let context = try Metal4Context()
    let source = try RawClipFrameSource(context: context, url: url, restoration: options.controls.restoration,
                                        realtimePacing: false)
    try await source.start()
    let header = source.header
    let width = options.evalNativeSize ? header.width : options.outputWidth
    let height = options.evalNativeSize ? header.height : options.outputHeight
    let fps = try rationalFPS(header.nominalFPS)
    let display = try Metal4FXUpscaler(context: context)
    let xdr = options.evalMode == .xdrPQ
    let edr = EDRSettings(isEnabled: xdr, highlightBoost: options.edrBoost, kneeStart: 0.70,
                          maxHeadroomOverride: options.edrHeadroom, gamutVibrance: options.edrVibrancePercent / 100)
    let settings = DisplayColorSettings(colorSpace: xdr ? .displayP3 : .sRGB, edr: edr,
                                        casStrength: Float(options.sharpenPercent) / 100, scalerMode: options.evalScaler)
    let writer = try ClipPNGWriter(device: context.device, width: width, height: height, format: xdr ? .rgba16Float : .bgra8Unorm)
    let pq = xdr ? PQEncoder(sdrNits: Double(options.sdrNits), headroom: Double(options.edrHeadroom)) : nil
    var stats = [[String: Double?]]()
    var index = 0, paths = Set<String>()
    func render(_ frame: CapturedFrame) async throws {
        let result = try await display.renderOffscreen(frame, width: width, height: height, colorSettings: settings)
        try writer.readback(result.frame)
        let url = frames.appending(path: String(format: "%06d.png", index))
        if let pq { stats.append(try pq.write(writer, to: url)) }
        else { try writer.writeSDR(to: url) }
        paths.insert(result.measurement.scalerPath)
        index += 1
    }

    var config = options
    config.width = header.width
    config.height = header.height
    var pipeline: AsyncFlowPipeline?
    if options.evalMode.usesFlow {
        let flow = try await AsyncFlowPipeline(estimator: config.estimator(context),
                                               warper: Metal4FrameWarper(context: context), slotCount: 1)
        await flow.setHUDProtection(config.protection)
        pipeline = flow
    }
    // LOO must keep its held-out reference untouched. Alternating exports
    // mirror live cut handling while retaining the original/midpoint slot count.
    let cutDetector = options.evalMode == .alternating ? try GPUCadenceDetector(context: context) : nil
    var cutCount = 0
    var previous: CapturedFrame?
    var count = 0
    while count < (options.maxEvalFrames ?? Int.max), let frame = try await source.nextFrame() {
        let ordinal = count
        count += 1
        // Omitted frames are decoded by the stateless capture converter, but
        // never reach the flow estimator, its input cache, or the warper.
        if options.evalMode == .loo && !ordinal.isMultiple(of: 2) { continue }
        if let pipeline {
            let decision = try await cutDetector?.evaluate(previous: previous, current: frame)
            if let previous {
                if decision?.isSceneCut == true {
                    cutCount += 1
                    try await render(frame)
                } else {
                    try await render(pipeline.midpoint(previous: previous, current: frame).frame)
                }
            }
            previous = frame
        }
        if options.evalMode != .loo { try await render(frame) }
    }
    await source.stop()
    guard index > 0 else { throw UsageError("Not enough source frames for \(options.evalMode.rawValue)") }

    let restoration = config.controls.restoration == .auto
        ? (header.transport == "mjpeg/dmb1" ? CaptureRestorationMode.mjpeg : .chromaOnly) : config.controls.restoration
    var strategy: [String: Any] = ["restoration": restoration.rawValue, "scaler": config.evalScaler.rawValue,
                                   "scalerPaths": paths.sorted(), "sharpenPercent": config.sharpenPercent,
                                   "vfi": "off", "outputWidth": width, "outputHeight": height]
    if cutDetector != nil { strategy["sceneCuts"] = cutCount }
    if pipeline != nil {
        let model = config.package.deletingPathExtension().lastPathComponent
        strategy["vfi"] = config.backend == .identity ? "identity" : model.hasPrefix("rife_v426_") ? "RIFE-v4.26" : model
        if config.backend != .identity { strategy["model"] = config.package.lastPathComponent }
        strategy["backend"] = config.backend.rawValue
        strategy["scale"] = config.scale.rawValue
        let hud = config.protection
        strategy["hudProtection"] = hud.isEnabled
        strategy["hudMask"] = hud.isEnabled ? config.controls.protection.rawValue : HUDProtectionPreset.none.rawValue
        strategy["staticGuard"] = hud.isEnabled && hud.staticGuardEnabled
    }
    var manifest: [String: Any] = ["schema": 1, "sourceID": "sha256:\(digest):0+\(count)", "sourceFrames": count,
                                   "sourceFPS": fps, "mode": config.evalMode.rawValue, "strategy": strategy]
    if xdr {
        manifest["xdr"] = ["encoding": "DisplayP3-D65-ST2084-code10<<6", "sdrNits": config.sdrNits,
                           "headroom": config.edrHeadroom, "boost": config.edrBoost,
                           "vibrancePercent": config.edrVibrancePercent, "peakNits": 2000, "knee": 0.70] as [String: Any]
        manifest["linearStats"] = stats
    }
    let json = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
    try json.write(to: root.appending(path: "eval.json"), options: .atomic)
    complete = true
    print("\(config.evalMode.rawValue): \(count) source frames → \(index) \(xdr ? "P3 PQ10" : "RGB8 sRGB") PNGs at \(width)×\(height); \(root.path)")
}

// Index by the exact FP16 bit pattern: no interpolation, per-channel color conversion,
// or intermediate 8-bit representation. The alpha channel is intentionally omitted.
private struct PQEncoder {
    let nits: [Double]
    let words: [UInt16]
    let sdrNits, limit: Double
    init(sdrNits: Double, headroom: Double) {
        self.sdrNits = sdrNits
        self.limit = min(2000, headroom * sdrNits)
        nits = (0...Int(UInt16.max)).map {
            let value = Double(Float16(bitPattern: UInt16($0))) * sdrNits
            return value.isFinite ? min(2000, max(0, value)) : .nan
        }
        words = nits.map {
            guard $0.isFinite else { return 0 }
            let y = pow($0 / 10000, 2610.0 / 16384)
            let pq = pow((3424.0 / 4096 + (2413.0 / 128) * y) / (1 + (2392.0 / 128) * y), 2523.0 / 32)
            return UInt16((pq * 1023).rounded()) << 6
        }
    }

    func write(_ buffer: ClipPNGWriter, to url: URL) throws -> [String: Double?] {
        let w = buffer.width, h = buffer.height, count = w * h
        let raw = buffer.staging.contents().assumingMemoryBound(to: UInt16.self)
        var scanlines = [UInt8](repeating: 0, count: (1 + 6 * w) * h)
        var luma = [Double](repeating: 0, count: count)
        var midSum = 0.0, midCount = 0, bright = 0, atLimit = 0
        for y in 0..<h {
            var src = y * (buffer.stride / 2), dst = y * (1 + 6 * w) + 1
            for x in 0..<w {
                let r = Int(raw[src]), g = Int(raw[src+1]), b = Int(raw[src+2])
                // Difference form preserves neutral thresholds exactly (800 is not >800).
                let luminance = nits[g] + 0.2289745640697488 * (nits[r] - nits[g])
                                        + 0.0792869140937450 * (nits[b] - nits[g])
                guard luminance.isFinite else { throw UsageError("Nonfinite FP16 channel at (\(x), \(y))") }
                luma[y*w+x] = luminance
                if luminance <= 0.45 * sdrNits { midSum += luminance; midCount += 1 }
                if luminance > 800 { bright += 1 }
                if max(nits[r], nits[g], nits[b]) >= limit { atLimit += 1 }
                for c in 0..<3 {
                    let code = words[Int(raw[src+c])]
                    scanlines[dst] = UInt8(code >> 8)
                    scanlines[dst+1] = UInt8(truncatingIfNeeded: code)
                    dst += 2
                }
                src += 4
            }
        }
        vDSP_vsortD(&luma, vDSP_Length(count), 1)
        try writePQPNG(width: w, height: h, scanlines: scanlines, to: url)
        return ["midtoneMeanNits": midCount > 0 ? midSum / Double(midCount) : nil,
                "p90Nits": luma[Int(ceil(0.90 * Double(count))) - 1],
                "p99Nits": luma[Int(ceil(0.99 * Double(count))) - 1], "maxNits": luma[count-1],
                "pctAbove800Nits": 100 * Double(bright) / Double(count),
                "pctHeadroomClamped": 100 * Double(atLimit) / Double(count)]
    }
}

// PNG is a lossless data interchange here: network-order RGB16, filter None,
// full-range P3-D65 / PQ / RGB cICP, with the low six bits always zero.
private func writePQPNG(width: Int, height: Int, scanlines: [UInt8], to url: URL) throws {
    func bigEndian(_ value: Int) -> Data {
        withUnsafeBytes(of: UInt32(value).bigEndian) { Data($0) }
    }
    var png = Data([137,80,78,71,13,10,26,10])
    func appendChunk(_ name: String, _ content: Data) {
        let tag = Data(name.utf8)
        let seed = tag.withUnsafeBytes { crc32(0, $0.bindMemory(to: UInt8.self).baseAddress, UInt32(tag.count)) }
        let crc = content.isEmpty ? seed : content.withUnsafeBytes {
            crc32(seed, $0.bindMemory(to: UInt8.self).baseAddress, UInt32(content.count))
        }
        png.append(bigEndian(content.count))
        png.append(tag)
        png.append(content)
        png.append(bigEndian(Int(crc)))
    }
    appendChunk("IHDR", bigEndian(width) + bigEndian(height) + Data([16,2,0,0,0]))
    appendChunk("cICP", Data([12,16,0,1]))
    var length = compressBound(UInt(scanlines.count))
    var compressed = Data(count: Int(length))
    let status = compressed.withUnsafeMutableBytes {
        compress2($0.bindMemory(to: UInt8.self).baseAddress, &length, scanlines, UInt(scanlines.count), Z_BEST_SPEED)
    }
    guard status == Z_OK else { throw UsageError("PQ PNG compression error: \(status)") }
    compressed.count = Int(length)
    appendChunk("IDAT", compressed)
    appendChunk("IEND", Data())
    try png.write(to: url)
}

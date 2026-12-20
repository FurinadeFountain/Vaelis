import Foundation
import VaelisCore
import VaelisDisplay

struct Percentiles: Codable {
    let p50, p95, p99: Double
    init(_ samples: [Double]) {
        let ordered = samples.sorted()
        func rank(_ q: Double) -> Double { ordered[Int(ceil(q * Double(ordered.count))) - 1] }
        (p50, p95, p99) = (rank(0.5), rank(0.95), rank(0.99))
    }
    var triple: String { String(format: "%.2f/%.2f/%.2f", p50, p95, p99) }
}

struct Metrics: Codable {
    let flowMs, warpMs, metalFXMs, totalWallMs, pairFlowWarpWallMs, originalMetalFXMs: Percentiles
    let presentationFPS: Double
    let droppedFrames: UInt64
    let measuredPairs, warmupPairs, maxAdmittedPairs: Int
    let measuredSeconds: Double
    let scalerPath: String
    let timePass, stretchTargetMet, ratePass: Bool
}

private actor OffscreenSink {
    struct Sample {
        let flow, warp, fx, wall, pipeline, originalFX: Double
    }
    let renderer: Metal4FXUpscaler
    let options: Options
    let warmup = 4
    var seen = 0
    var samples: [Sample] = []
    var start: UInt64 = 0, end: UInt64 = 0, initialIndex: UInt64 = 0, lastIndex: UInt64 = 0
    var path = ""

    init(context: Metal4Context, options: Options) throws {
        self.options = options
        renderer = try Metal4FXUpscaler(context: context)
    }

    func render(_ batch: PresentationBatch) async throws {
        guard let first = batch.generated.first else { throw VaelisError.invalidFrame("Benchmark batch has no generated frame") }
        let mid = try await renderer.measureOffscreen(first, width: options.outputWidth, height: options.outputHeight)
        let wall = elapsedMS(batch.admissionNS)
        for frame in batch.generated.dropFirst() {
            _ = try await renderer.measureOffscreen(frame, width: options.outputWidth, height: options.outputHeight)
        }
        let real = try await renderer.measureOffscreen(batch.original, width: options.outputWidth, height: options.outputHeight)
        let finished = nowNS()
        seen += 1
        if seen == warmup {
            start = finished
            initialIndex = batch.original.frameIndex
        }
        if seen > warmup {
            let t = batch.timings
            samples.append(Sample(flow: t.flowMs, warp: t.warpMs, fx: mid.metalFXMs, wall: wall,
                                  pipeline: t.totalMs, originalFX: real.metalFXMs))
            end = finished
            lastIndex = batch.original.frameIndex
            path = mid.scalerPath
        }
    }

    func metrics(depth: Int) throws -> Metrics {
        guard samples.count == options.frames, end > start else { throw UsageError("Incomplete benchmark window") }
        let seconds = Double(end - start) / 1e9
        let trackB = options.cadence == .fps60Native
        let multiplier = options.multiplier(for: options.cadence).rawValue
        let expectedSlots = (lastIndex - initialIndex) * UInt64(multiplier) / (trackB ? 1 : 2)
        let rendered = UInt64(samples.count * multiplier)
        let wall = Percentiles(samples.map(\.wall)), pipeline = Percentiles(samples.map(\.pipeline))
        let gateTime = trackB ? pipeline.p95 : wall.p95
        return Metrics(flowMs: Percentiles(samples.map(\.flow)), warpMs: Percentiles(samples.map(\.warp)),
                       metalFXMs: Percentiles(samples.map(\.fx)), totalWallMs: wall, pairFlowWarpWallMs: pipeline,
                       originalMetalFXMs: Percentiles(samples.map(\.originalFX)), presentationFPS: Double(rendered) / seconds,
                       droppedFrames: expectedSlots > rendered ? expectedSlots - rendered : 0, measuredPairs: samples.count,
                       warmupPairs: warmup, maxAdmittedPairs: depth, measuredSeconds: seconds, scalerPath: path,
                       timePass: gateTime < (trackB ? 10 : 20), stretchTargetMet: gateTime < (trackB ? 7 : 12),
                       ratePass: Double(rendered) / seconds >= Double((trackB ? 60 : 30) * multiplier) * 0.99)
    }
}

struct BenchRow: Codable {
    var track, backend, model, input, output: String
    var scale: Double
    var metrics: Metrics?
    var error: String?
    var status: String {
        guard let metrics else { return "ERROR" }
        if !metrics.timePass || !metrics.ratePass || metrics.droppedFrames > 0 { return "FAIL" }
        return "UNVERIFIED"
    }
    var l1Status: String
}

struct BenchReport: Encodable {
    let device, os, date: String
    var rows: [BenchRow]
    let method = """
    Live 60 Hz synthetic BGRA8/full-range input; GPU cadence detection; at most two active compute pairs and four total outstanding batches; ordered offscreen MetalFX on every generated phase and original. Four completed warmup pairs excluded per configuration. Nearest-rank p50/p95/p99. For fused runs, warp is the GPU timestamp interval around native warp. Metal flow is commit GPU duration minus warp; Core ML flow includes host-observed prediction plus GPU prep and pack. Hybrid flow is wall time across preprocess, cached frame encoding, the five ANE/Metal stages and final field readiness. Core ML settings name allowed devices, not measured placement. Midpoint wall is admission to the first scaled generated frame (the midpoint at 2×) (includes FIFO wait); pair flow+warp wall covers admission through compute return, before FIFO delivery. FPS counts all generated and original completions per measured interval over elapsed monotonic time. Drops are missing output opportunities across the measured source-index span, including capture gaps, loss of cadence lock and admission drops. Real and midpoint are rendered back-to-back offscreen, not physical VSync presentations.
    """
    var markdown: String {
        var lines = ["# Vaelis Stage 1 hardware falsification", "", "\(device) | \(os) | \(date)", "", method, "",
                     "Times in ms (p50/p95/p99). A tests midpoint wall p95 <20 (target <12); B tests pair flow+warp wall p95 <10 (target <7). Required throughput: at least 99% of nominal 60/120 FPS over the finite sample, with zero missing output slots. Any missed output or failed time/rate budget falsifies a pass. Queue bound: two computing, four outstanding including delivery. A headless run alone cannot pass physical pacing or visual quality.", "",
                     "|Track / input → output|Backend / scale|Pairs|Flow|Warp|First generated MetalFX|First generated wall|Flow+warp wall|Offscreen FPS|Drops|Peak pairs|Budget / target|L1|",
                     "|---|---|---:|---|---|---|---|---|---:|---:|---:|---|---|"]
        for row in rows {
            let prefix = "|\(row.track) \(row.input) → \(row.output)|\(row.backend) / \(row.scale)|"
            if let m = row.metrics {
                lines.append(prefix + "\(m.measuredPairs)|\(m.flowMs.triple)|\(m.warpMs.triple)|\(m.metalFXMs.triple)|\(m.totalWallMs.triple)|\(m.pairFlowWarpWallMs.triple)|\(String(format: "%.2f", m.presentationFPS))|\(m.droppedFrames)|\(m.maxAdmittedPairs)|\(m.timePass ? "PASS" : "FAIL") / \(m.stretchTargetMet ? "met" : "miss")|\(row.l1Status)|")
            } else { lines.append(prefix + "–|–|–|–|–|–|–|–|–|–|ERROR: \(row.error ?? "unknown")|") }
        }
        lines += ["", "Physical 16.67/8.33 ms pacing, input-to-photon latency, HUD/motion-edge stability and blinded visual comparison against 1080p VT / tiled VT: **not measured**. No Stage 2 clearance.", ""]
        return lines.joined(separator: "\n")
    }
}

func benchmark(_ options: Options, _ context: Metal4Context) async throws {
    // Match LiveApp's latency-critical QoS policy so macOS does not step down
    // P-core/ANE clocks mid-benchmark during 30 Hz inter-frame idle windows.
    let activity = ProcessInfo.processInfo.beginActivity(options: [.idleSystemSleepDisabled, .latencyCritical],
                                                         reason: "Vaelis hardware latency benchmark")
    defer { ProcessInfo.processInfo.endActivity(activity) }
    var matrix: [Options] = []
    if options.single { matrix = [options] }
    else {
        for cadence in [CadenceMode.fps30In60, .fps60Native] {
            for scale in (cadence == .fps30In60 ? [FlowScale.quarter, .half] : [.quarter]) {
                let backends: [Backend] = cadence == .fps30In60 && scale == .quarter ? [.metal4, .gpu, .ane, .all] : [.metal4, .gpu]
                for backend in backends {
                    var row = options
                    row.cadence = cadence; row.backend = backend; row.scale = scale
                    if backend == .ane || backend == .all { row.frames = min(row.frames, 12) }
                    matrix.append(row)
                }
            }
        }
    }
    if !options.single, options.width == 3840, options.height == 2160 {
        var antiJello = options
        antiJello.backend = .gpu
        antiJello.scale = .third
        antiJello.cadence = .fps60Native
        matrix.append(antiJello)
        var maxQuality = options
        maxQuality.backend = .gpu
        maxQuality.scale = .half
        maxQuality.cadence = .fps30In60
        maxQuality.multiplier = .x4
        matrix.append(maxQuality)

        // An explicitly labelled comparison, never a replacement for the 4K rows.
        for backend in [Backend.metal4, .gpu] {
            var comparison = options
            comparison.width = 2560
            comparison.height = 1440
            comparison.cadence = .fps60Native
            comparison.backend = backend
            if FileManager.default.fileExists(atPath: comparison.package.path) { matrix.append(comparison) }
        }
    }
    var report = BenchReport(device: context.device.name, os: ProcessInfo.processInfo.operatingSystemVersionString,
                             date: ISO8601DateFormatter().string(from: Date()), rows: [])
    for opt in matrix {
        var row = BenchRow(track: opt.cadence == .fps30In60 ? "A" : "B", backend: opt.backend == .aneHybrid ? "ANE+Metal" : opt.backend.rawValue,
                           model: opt.backend == .identity ? "identity" : opt.modelPath, input: "\(opt.width)x\(opt.height)",
                           output: "\(opt.outputWidth)x\(opt.outputHeight)", scale: opt.scale.rawValue, l1Status: "ERROR")
        if opt.multiplier != .x2 { row.track += " (\(opt.multiplier(for: opt.cadence).rawValue)×)" }
        print("Running \(row.track) \(row.backend) \(row.scale), \(opt.frames) pairs")
        do {
            let runner = try await VaelisPipelineRunner(context: context, options: opt)
            let sink = try OffscreenSink(context: context, options: opt)
            try await runner.run(pairLimit: opt.frames + sink.warmup) { try await sink.render($0) }
            row.metrics = try await sink.metrics(depth: runner.maximumDepth)
        } catch {
            row.error = error.localizedDescription
        }
        row.l1Status = row.status
        report.rows.append(row)
        // Checkpoint each completed configuration, including explicit load failures.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        if let path = options.json { try encoder.encode(report).write(to: URL(fileURLWithPath: path), options: .atomic) }
        if let path = options.md { try report.markdown.write(toFile: path, atomically: true, encoding: .utf8) }
    }
    print(report.markdown)
    if report.rows.contains(where: { $0.error != nil }) { throw UsageError("One or more benchmark configurations failed to execute") }
}

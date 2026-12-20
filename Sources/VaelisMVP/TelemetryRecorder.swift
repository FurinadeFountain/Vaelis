import Foundation
import Synchronization
import VaelisCore
import VaelisDisplay

/// Lightweight asynchronous JSONL telemetry recorder for live Vaelis sessions.
/// Writes off the main/render thread at a bounded cadence (~2 Hz) into
/// `~/Library/Logs/Vaelis/session-<timestamp>.jsonl` with a `latest.jsonl` symlink.
final class TelemetryRecorder: @unchecked Sendable {
    struct SessionMeta: Encodable, Sendable {
        let type: String
        let startedAt: String
        let mode: String
        let device: String
        let transport: String
        let requestedWidth: Int
        let requestedHeight: Int
        let requestedFPS: Double
        let pixelFormat: String
        let colorRange: String
        let backend: String
        let preset: String
        let hudProtection: String
        let audioEnabled: Bool
    }

    struct UpstreamSample: Sendable {
        let captureDrops: UInt64
        let admissionDrops: UInt64
        let lumaDiff: Double?
    }

    struct CallbackFrames: Encodable, Sendable {
        let input: Int
        let output: Int
    }

    struct PacingRecord: Encodable, Sendable {
        let pendingDiscarded: UInt64
        let notPresented: UInt64
        let deferredSubmissions: UInt64
        let expiredFrames: UInt64
    }

    struct SampleRecord: Encodable, Sendable {
        let type: String
        let ts: String
        let elapsedSec: Double
        let captureFPS: Double
        let sourceContentFPS: Double
        let interpolatedFPS: Double
        let presentationFPS: Double
        let targetFPS: Int
        let cadence: String
        let flowMs: Double
        let warpMs: Double
        let metalFXMs: Double
        let displayGpuMs: Double?
        let queueAgeMs: Double?
        let captureToPresentedMs: Double?
        let computeMs: Double
        let totalMs: Double
        let budgetMs: Double
        let budgetLoadPct: Double
        let droppedFrames: UInt64
        let captureDrops: UInt64
        let admissionDrops: UInt64
        let lumaDiff: Double?
        let pacingCounters: PacingRecord
        let queueDepth: Int
        let inputWidth: Int
        let inputHeight: Int
        let drawableWidth: Int
        let drawableHeight: Int
        let sourceFourCC: String?
        let pixelFormat: String
        let colorRange: String
        let backend: String
        let modelVersion: String
        let flowScale: Double
        let scalerPath: String
        let edrEnabled: Bool
        let splitEnabled: Bool
        let audioDelayMs: Double?
        let audioCallbackFrames: CallbackFrames?
        let windowUnoccluded: Bool
    }

    static let defaultLogDirectory: URL = {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/Vaelis", isDirectory: true)
    }()

    private let logDirectory: URL
    private let maxSessionFiles: Int
    private let minIntervalSec: Double
    private let queue = DispatchQueue(label: "io.vaelis.telemetry-recorder", qos: .utility)
    private let encoder: JSONEncoder = {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        return enc
    }()

    private var fileHandle: FileHandle?
    private var currentFileURL: URL?
    private var sessionStartNS: UInt64 = 0
    private var writerGeneration: UInt64 = 0

    // Serialize admission and enqueue together, never file IO. Failed writes
    // from an old session must not disarm a newer, already queued start.
    private struct Gate {
        var generation: UInt64 = 0
        var active = false
        var lastWriteNS: UInt64 = 0
    }
    private let gate = Mutex(Gate())

    init(directory: URL = TelemetryRecorder.defaultLogDirectory,
         maxSessionFiles: Int = 20,
         minIntervalSec: Double = 0.5) {
        self.logDirectory = directory
        self.maxSessionFiles = max(1, maxSessionFiles)
        self.minIntervalSec = max(0.05, minIntervalSec)
    }

    deinit {
        // Queued work retains self; its final release can be on the writer queue.
        closeLocked()
    }

    var directoryURL: URL { logDirectory }

    func startSession(meta: SessionMeta) {
        gate.withLock { state in
            state.generation &+= 1
            state.active = true
            state.lastWriteNS = 0
            let generation = state.generation
            let startNS = DispatchTime.now().uptimeNanoseconds
            queue.async { [self] in
                openLocked(meta: meta, startNS: startNS, generation: generation)
            }
        }
    }

    private func openLocked(meta: SessionMeta, startNS: UInt64, generation: UInt64) {
        closeLocked()
        writerGeneration = generation
        do {
            try FileManager.default.createDirectory(at: logDirectory, withIntermediateDirectories: true)
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyyMMdd-HHmmss"
            let stamp = formatter.string(from: Date())
            let filename = "session-\(stamp).jsonl"
            let fileURL = logDirectory.appendingPathComponent(filename)
            if !FileManager.default.fileExists(atPath: fileURL.path) {
                FileManager.default.createFile(atPath: fileURL.path, contents: nil)
            }
            let handle = try FileHandle(forWritingTo: fileURL)
            try handle.seekToEnd()
            fileHandle = handle
            currentFileURL = fileURL
            sessionStartNS = startNS

            // Refresh `latest.jsonl` symlink atomically
            let latestURL = logDirectory.appendingPathComponent("latest.jsonl")
            try? FileManager.default.removeItem(at: latestURL)
            try? FileManager.default.createSymbolicLink(at: latestURL, withDestinationURL: fileURL)

            writeJSONLineLocked(meta)
            pruneOldSessionsLocked()
        } catch {
            FileHandle.standardError.write(Data("Vaelis: telemetry log init failed: \(error)\n".utf8))
            disableFailedSessionLocked()
        }
    }

    func record(snapshot: PipelineTelemetrySnapshot,
                upstream: UpstreamSample,
                displayGpuMs: Double?,
                sourceFourCC: String? = nil,
                queueAgeMs: Double? = nil,
                captureToPresentedMs: Double? = nil,
                pacingCounters: DisplayPacingCounters,
                edrEnabled: Bool,
                splitEnabled: Bool,
                audioDelayMs: Double?,
                audioCallbackFrames: CallbackFrames?,
                windowUnoccluded: Bool) {
        gate.withLock { state in
            guard state.active else { return }
            let nowNS = DispatchTime.now().uptimeNanoseconds
            if state.lastWriteNS != 0, Double(nowNS - state.lastWriteNS) / 1e9 < minIntervalSec { return }
            state.lastWriteNS = nowNS
            queue.async { [self] in
                guard fileHandle != nil else { return }
                let elapsed = sessionStartNS > 0 ? Double(nowNS - sessionStartNS) / 1e9 : 0
                let backendName: String
                switch snapshot.flowBackend {
                case .aneHybrid: backendName = "ANE+Metal"
                case .metal4ML: backendName = "metal4ML/GPU"
                case .coreMLANE(let u): backendName = "coreMLANE/\(u.rawValue)"
                case .identitySynthetic: backendName = "identitySynthetic"
                case .passthrough: backendName = "passthrough"
                }
                let record = SampleRecord(
                    type: "sample",
                    ts: ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withInternetDateTime, .withFractionalSeconds]),
                    elapsedSec: (elapsed * 1000).rounded() / 1000,
                    captureFPS: round2(snapshot.captureFPS),
                    sourceContentFPS: round2(snapshot.sourceContentFPS),
                    interpolatedFPS: round2(snapshot.interpolatedFPS),
                    presentationFPS: round2(snapshot.presentationFPS),
                    targetFPS: snapshot.targetFPS,
                    cadence: snapshot.detectedCadence.rawValue,
                    flowMs: round2(snapshot.timings.flowMs),
                    warpMs: round2(snapshot.timings.warpMs),
                    metalFXMs: round2(snapshot.timings.metalFXMs),
                    displayGpuMs: displayGpuMs.map(round2),
                    queueAgeMs: queueAgeMs.map(round2),
                    captureToPresentedMs: captureToPresentedMs.map(round2),
                    computeMs: round2(snapshot.timings.computeMs),
                    totalMs: round2(snapshot.timings.totalMs),
                    budgetMs: round2(snapshot.budgetMs),
                    budgetLoadPct: round2(snapshot.budgetLoad * 100),
                    droppedFrames: snapshot.droppedFrames,
                    captureDrops: upstream.captureDrops,
                    admissionDrops: upstream.admissionDrops,
                    lumaDiff: upstream.lumaDiff,
                    pacingCounters: PacingRecord(pendingDiscarded: pacingCounters.pendingDiscarded,
                                                notPresented: pacingCounters.notPresented,
                                                deferredSubmissions: pacingCounters.deferredSubmissions,
                                                expiredFrames: pacingCounters.expiredFrames),
                    queueDepth: snapshot.queueDepth,
                    inputWidth: snapshot.width,
                    inputHeight: snapshot.height,
                    drawableWidth: snapshot.drawableWidth,
                    drawableHeight: snapshot.drawableHeight,
                    sourceFourCC: sourceFourCC,
                    pixelFormat: snapshot.pixelFormat.rawValue,
                    colorRange: snapshot.colorRange.rawValue,
                    backend: backendName,
                    modelVersion: snapshot.modelVersion,
                    flowScale: snapshot.flowScale.rawValue,
                    scalerPath: snapshot.scalerPath,
                    edrEnabled: edrEnabled,
                    splitEnabled: splitEnabled,
                    audioDelayMs: audioDelayMs.map(round2),
                    audioCallbackFrames: audioCallbackFrames,
                    windowUnoccluded: windowUnoccluded
                )
                writeJSONLineLocked(record)
            }
        }
    }

    func stop() {
        gate.withLock { state in
            state.active = false
            queue.async { [self] in closeLocked() }
        }
        // Drain outside the mutex: a pending writer may need to report failure.
        queue.sync {}
    }

    private func disableFailedSessionLocked() {
        gate.withLock { state in
            if state.generation == writerGeneration { state.active = false }
        }
    }

    private func writeJSONLineLocked<T: Encodable>(_ value: T) {
        guard let fileHandle else { return }
        do {
            var data = try encoder.encode(value)
            data.append(0x0A)
            try fileHandle.write(contentsOf: data)
        } catch {
            FileHandle.standardError.write(Data("Vaelis: telemetry log write failed: \(error)\n".utf8))
            disableFailedSessionLocked()
            closeLocked()
        }
    }

    private func closeLocked() {
        if let handle = fileHandle {
            try? handle.synchronize()
            try? handle.close()
        }
        fileHandle = nil
    }

    private func pruneOldSessionsLocked() {
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: logDirectory,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else { return }
        let sessions = urls.filter { $0.lastPathComponent.hasPrefix("session-") && $0.pathExtension == "jsonl" }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
        if sessions.count > maxSessionFiles {
            for obsolete in sessions.dropFirst(maxSessionFiles) {
                try? FileManager.default.removeItem(at: obsolete)
            }
        }
    }

    private func round2(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        return (value * 100).rounded() / 100
    }
}

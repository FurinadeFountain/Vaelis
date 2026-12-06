import Foundation
import Metal
import OSLog
import VaelisCore

public actor Synthetic4KFrameSource: FrameSource {
    private final class Slot {
        let texture: any MTLTexture
        weak var reader: CapturedFrame?
        var writing = false
        init(texture: any MTLTexture) { self.texture = texture }
    }

    private let gpu: CaptureGPU
    private let width: Int, height: Int
    private let cadence: CadenceMode
    private let slots: [Slot]
    private var cursor = 0
    private var mailbox: FrameMailbox?
    private var producer: Task<Void, Never>?
    private var finalDrops: UInt64 = 0
    public var droppedFrames: UInt64 { mailbox?.dropped ?? finalDrops }

    public init(context: Metal4Context, cadence: CadenceMode = .fps30In60,
                width: Int = 3840, height: Int = 2160, ringSize: Int = 6) throws {
        guard cadence != .unknown, width > 0, height > 0, ringSize >= 2 else {
            throw VaelisError.captureFormatUnavailable("Expected positive dimensions, a known synthetic cadence, and at least two slots")
        }
        self.width = width
        self.height = height
        self.cadence = cadence
        let gpu = try CaptureGPU(context: context, kernel: "capturePattern")
        self.gpu = gpu
        slots = try (0..<ringSize).map { _ in Slot(texture: try gpu.texture(width: width, height: height, format: .bgra8Unorm)) }
    }

    public func start() {
        guard producer == nil else { return }
        let mailbox = FrameMailbox(capacity: 1)
        self.mailbox = mailbox
        let origin = DispatchTime.now().uptimeNanoseconds
        Logger(subsystem: "Vaelis", category: "Capture").info("Synthetic \(self.width)x\(self.height) BGRA8 fullRange 60 Hz, \(self.cadence.rawValue, privacy: .public)")
        producer = Task { [weak self] in
            var next: UInt64 = 0
            do {
                while !Task.isCancelled {
                    let deadline = origin + Self.slotTime(next)
                    let now = DispatchTime.now().uptimeNanoseconds
                    if deadline > now { try await Task.sleep(for: .nanoseconds(deadline - now)) }
                    try Task.checkCancellation()
                    let hostTime = DispatchTime.now().uptimeNanoseconds
                    let elapsed = hostTime - origin
                    let due = elapsed / 1_000_000_000 * 60 + (elapsed % 1_000_000_000) * 60 / 1_000_000_000
                    if due > next { mailbox.noteDrop(due - next); next = due }
                    guard let self else { break }
                    try await self.generate(index: next, hostTime: hostTime, mailbox: mailbox)
                    next += 1
                }
            } catch is CancellationError {
                // stop() ends the mailbox before cancelling the producer.
            } catch {
                mailbox.finish(.gpuExecutionFailed("Synthetic source: \(error.localizedDescription)"))
            }
            mailbox.finish()
        }
    }

    private static func slotTime(_ index: UInt64) -> UInt64 {
        index / 60 * 1_000_000_000 + (index % 60) * 1_000_000_000 / 60
    }

    private func generate(index: UInt64, hostTime: UInt64, mailbox: FrameMailbox) async throws {
        guard self.mailbox === mailbox else { return }
        for _ in slots.indices {
            let slot = slots[cursor]
            cursor = (cursor + 1) % slots.count
            guard slot.reader == nil, !slot.writing else { continue }
            slot.writing = true
            defer { slot.writing = false }
            let phase = UInt32(truncatingIfNeeded: cadence == .fps30In60 ? index / 2 : index)
            let ready = try await gpu.dispatch(textures: [slot.texture], parameters: SIMD4(phase, 0, 0, 0), inputs: [],
                                               grid: .init(width: width, height: height, depth: 1),
                                               group: .init(width: 16, height: 16, depth: 1))
            let frame = try CapturedFrame(texture: slot.texture, presentationTimeNs: Self.slotTime(index),
                                          captureHostTimeNs: hostTime, frameIndex: index, colorRange: .fullRange, readyPoint: ready.point)
            slot.reader = frame
            mailbox.publish(frame)
            return
        }
        // The consumer or an in-flight submission still owns every slot.
        mailbox.noteDrop()
    }

    public func nextFrame() async throws -> CapturedFrame? { try await mailbox?.next() }

    public func stop() {
        mailbox?.finish()
        finalDrops = droppedFrames
        mailbox = nil
        producer?.cancel()
        producer = nil
    }
}

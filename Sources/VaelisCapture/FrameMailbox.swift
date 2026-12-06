import Foundation
import Synchronization
import VaelisCore

/// Synchronous capture delegates must never spawn an unbounded backlog of Tasks.
final class FrameMailbox: Sendable {
    private struct State {
        var frames: [CapturedFrame] = []
        var waiter: CheckedContinuation<CapturedFrame?, any Error>?
        var ended = false
        var failure: VaelisError?
        var dropped: UInt64 = 0
    }
    private let state = Mutex(State())
    private let capacity: Int

    init(capacity: Int) { self.capacity = capacity }
    var dropped: UInt64 { state.withLock { $0.dropped } }

    func noteDrop(_ count: UInt64 = 1) {
        state.withLock { $0.dropped += count }
    }

    func discardUnobservedOldest() -> Bool {
        state.withLock { state in
            guard !state.frames.isEmpty, isKnownUniquelyReferenced(&state.frames[0]) else { return false }
            state.frames.removeFirst()
            state.dropped += 1
            return true
        }
    }

    func publish(_ frame: CapturedFrame) {
        state.withLock { state in
            guard !state.ended else { return }
            if let waiter = state.waiter {
                state.waiter = nil
                waiter.resume(returning: frame)
            } else {
                if state.frames.count == capacity {
                    state.frames.removeFirst()
                    state.dropped += 1
                }
                state.frames.append(frame)
            }
        }
    }

    func finish(_ error: VaelisError? = nil) {
        state.withLock { state in
            guard !state.ended else { return }
            state.ended = true
            state.failure = error
            state.frames.removeAll()
            if let error { state.waiter?.resume(throwing: error) }
            else { state.waiter?.resume(returning: nil) }
            state.waiter = nil
        }
    }

    func next() async throws -> CapturedFrame? {
        try await withCheckedThrowingContinuation { continuation in
            state.withLock { state in
                if let failure = state.failure { continuation.resume(throwing: failure) }
                else if state.ended { continuation.resume(returning: nil) }
                else if !state.frames.isEmpty { continuation.resume(returning: state.frames.removeFirst()) }
                else if state.waiter != nil {
                    continuation.resume(throwing: VaelisError.invalidFrame("FrameSource supports a single consumer"))
                } else { state.waiter = continuation }
            }
        }
    }
}

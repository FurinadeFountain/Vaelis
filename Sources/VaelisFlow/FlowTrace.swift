import Foundation

/// Optional profiling (VAELIS_TRACE=1). Timestamps share Metal feedback's host uptime clock.
public enum FlowTrace {
    public static let enabled = ProcessInfo.processInfo.environment["VAELIS_TRACE"] == "1"
    @TaskLocal public static var index: UInt64 = 0
    public static var now: Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    public static func mark(_ phase: String, _ time: Double = now) {
        print("phase,\(index),\(phase),\(time)")
    }

    private static func counters() -> rusage_info_v6? {
        var info = rusage_info_v6()
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { storage in
                proc_pid_rusage(getpid(), RUSAGE_INFO_V6, storage)
            }
        }
        return status == 0 ? info : nil
    }

    /// Thread CPU separates host work in the driver from descheduling. Process
    /// counters include other threads and are diagnostic, not per-kernel counters.
    static func measureCommit(_ commit: () -> Void) {
        let before = counters()
        let cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
        let start = now
        commit()
        let end = now
        let threadMs = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu) / 1e6
        let after = counters()
        mark("commit", start)
        mark("submitted", end)
        print("commitCPU,\(index),\(threadMs)")
        if let a = before, let b = after {
            let instructions = b.ri_instructions - a.ri_instructions
            let cycles = b.ri_cycles - a.ri_cycles
            let perfInstructions = b.ri_pinstructions - a.ri_pinstructions
            let perfCycles = b.ri_pcycles - a.ri_pcycles
            let cpuTicks = (b.ri_user_time - a.ri_user_time) + (b.ri_system_time - a.ri_system_time)
            print("counter,\(index),\(instructions),\(cycles),\(perfInstructions),\(perfCycles),\(cpuTicks)")
        }
    }
}

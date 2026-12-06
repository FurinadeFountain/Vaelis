import AppKit
import AVFoundation
import CoreAudio
import VaelisCore
import VaelisCapture
import VaelisDisplay
import VaelisFlow

func diagnose(_ error: any Error) {
    FileHandle.standardError.write(Data("VaelisMVP: \(error.localizedDescription)\n".utf8))
}

func listDevices() {
    for device in UVCFrameSource.discoverDevices() {
        // AVCaptureDiscoverySession also includes virtual and Continuity
        // cameras. This command lists USB hardware, not unrelated endpoints.
        guard let transport = AVCaptureDevice(uniqueID: device.uniqueID)?.transportType,
              UInt32(bitPattern: transport) == kAudioDeviceTransportTypeUSB else { continue }
        let alias = device.uniqueID.lowercased().hasSuffix("07ca2553") || device.name.localizedCaseInsensitiveContains("Live Gamer ULTRA 2.1") ? " [GC553G2]" : ""
        print("\(device.name)\(alias) uid=\(device.uniqueID)")
        let groups = Dictionary(grouping: device.formats) { "\($0.width)x\($0.height) \($0.pixelFormat.rawValue) transport=\($0.transport.label)" }
        for key in groups.keys.sorted() {
            let formats = groups[key, default: []].sorted { ($0.minimumFPS, $0.maximumFPS) < ($1.minimumFPS, $1.maximumFPS) }
            var printed = Set<String>()
            let rates = formats.compactMap { mode -> String? in
                let rate = mode.minimumFPS == mode.maximumFPS ? String(format: "%.3f", mode.maximumFPS)
                    : String(format: "%.3f–%.3f", mode.minimumFPS, mode.maximumFPS)
                return printed.insert(rate).inserted ? rate : nil
            }
            print("  \(key): \(rates.joined(separator: ", ")) Hz")
        }
    }
}

do {
    let args = CommandLine.arguments.dropFirst().filter { !$0.hasPrefix("-psn_") }
    if args == ["--help"] || args == ["-h"] { print(Options.usage); exit(0) }
    let headless = args.contains("--benchmark") || args.contains("--list-devices") || args.contains("--eval-clip")
    let options = try Options(args, restore: !headless)
    if let clip = options.evalClip, let out = options.evalOut { try await exportClip(clip, to: out, options: options) }
    else if options.list { listDevices() }
    else if options.bench { try await benchmark(options, Metal4Context()) }
    else {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = LiveApp(options, finder: args.isEmpty)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
        exit(delegate.exitCode)
    }
} catch {
    diagnose(error)
    exit(1)
}

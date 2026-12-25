import AppKit
import AVFoundation
import SwiftUI
import VaelisAudio
import VaelisCapture
import VaelisCore
import VaelisDisplay
import VaelisFlow

@MainActor
final class LiveApp: NSObject, NSApplicationDelegate, ObservableObject {
    @Published var options: Options
    @Published var banner = ""
    @Published var audioStatus = "Audio off"
    @Published var rangeHint = "Waiting for source"
    @Published var cameras: [UVCCaptureDevice] = []
    @Published var endpoints: [ConsoleAudioDevice] = []
    @Published var displayName = "Display"
    @Published var screenActiveHeadroom: Float = 1.0
    @Published var screenPotentialHeadroom: Float = 1.0
    @Published var screenMaxFPS: Int = 120
    @Published var screenSupportsEDR = true
    @Published var isEDRFallbackToSDR = false
    @Published var showsCalibrationPattern = false {
        didSet { display?.showsCalibrationPattern = showsCalibrationPattern }
    }
    @Published var clipDuration = 5.0
    @Published private(set) var liveUVC: UVCFrameSource?
    @Published private(set) var clipActive = false
    @Published private(set) var clipStopping = false
    @Published private var clipProgress: RawClipRecorder.RecordingProgress?
    @Published private var clipError: String?
    private var clipTask: Task<Void, Never>?

    var canToggleClip: Bool { !clipStopping && (clipActive || liveUVC != nil) }
    var clipActionTitle: String {
        clipActive ? lang.text("停止录制", "Stop Recording") : lang.text("开始录制实机原始片段", "Start Raw Clip Recording")
    }
    var clipStatus: String {
        if let error = clipError ?? clipProgress?.lastError { return lang.text("录制错误：", "Recording error: ") + error }
        guard let progress = clipProgress else { return "" }
        let counts = String(format: lang.text("%d 帧，%.1f / %.0f 秒，%.1f MB，丢帧 %d", "%d frames, %.1f / %.0f s, %.1f MB, %d dropped"),
                            progress.framesWritten, progress.elapsedSeconds, progress.targetSeconds,
                            Double(progress.bytesWritten) / 1e6, progress.droppedFrames)
        guard !progress.isRecording, let file = progress.fileURL else { return counts }
        return counts + "\n" + file.path
    }

    private func clipsFolder() throws -> URL {
        let dir = URL.moviesDirectory.appending(path: "Vaelis", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @objc func openClipsFolder() {
        do {
            guard NSWorkspace.shared.open(try clipsFolder()) else { throw UsageError(lang.text("无法打开录制目录", "Cannot open clips folder")) }
        } catch { banner = error.localizedDescription }
    }

    @objc func toggleClipRecording() {
        guard canToggleClip else { return }
        if let clipTask {
            clipStopping = true
            clipTask.cancel()
            return
        }
        guard let source = liveUVC else { return }
        clipActive = true
        clipError = nil
        clipProgress = nil
        let duration = clipDuration
        clipTask = Task {
            defer { clipActive = false; clipStopping = false; clipTask = nil }
            do {
                let formatter = DateFormatter()
                formatter.locale = Locale(identifier: "en_US_POSIX")
                formatter.dateFormat = "yyyyMMdd-HHmmss"
                let file = try clipsFolder().appending(path: "raw-\(formatter.string(from: Date())).vaelisclip")
                try await source.startRecording(to: file, durationSeconds: duration, maxBytes: 2_800_000_000)
                while !Task.isCancelled {
                    let progress = await source.recordingProgress()
                    clipProgress = progress
                    if !progress.isRecording { return }
                    try? await Task.sleep(for: .milliseconds(250))
                }
                clipProgress = await source.stopRecording()
            } catch { clipError = error.localizedDescription }
        }
    }

    @Published private(set) var profiles: [GameProfile] = []
    @Published private(set) var profileRevision = 0
    @Published private(set) var isEditingMasks = false
    @Published private(set) var videoRecording = false
    @Published private(set) var videoFinishing = false
    @Published private(set) var videoStatus = ""
    @Published private(set) var sourceConnected = false
    private var videoRecorder: LiveVideoRecorder?
    private var videoFinishTask: Task<Void, Never>?
    private var snapshotTask: Task<Void, Never>?
    private var noticeLabel: NSTextField?
    private var activity: NSObjectProtocol?
    private var measuredPipelineMs = 0.0
    private var confirmedPresentationMs: Double?
    private var cadenceStartCaptureNS: UInt64 = 0
    private var settingsCloseObserver: NSObjectProtocol?
    let finder: Bool
    var exitCode: Int32 = 0
    var display: Metal4DisplayPresenter?
    private var settings: NSWindow?
    private var runTask: Task<Void, Never>?
    private var runner: VaelisPipelineRunner?
    private var audioTask: Task<Void, Never>?
    private var statusTask: Task<Void, Never>?
    private let audio = CoreAudioPassthroughEngine()
    private let telemetryRecorder = TelemetryRecorder()
    // Display feedback is asynchronous. Sample the latest input counters at that
    // instant without retaining a capture texture while waiting for the drawable.
    private var latestUpstream: TelemetryRecorder.UpstreamSample?
    private var telemetrySessionOpen = false
    private var previewSource: Options?
    private var generation = 0
    private var rate = 60
    private var cadence = CadenceMode.unknown
    private var lowRawFPSSinceNS: UInt64?
    private var rawFPSWarning: Int?
    private var lastLog: UInt64 = 0
    private var audioDiagnostic: String?

    init(_ options: Options, finder: Bool) {
        self.options = options
        self.finder = finder
    }

    private var lang: AppLanguage { options.controls.language }

    func applicationDidFinishLaunching(_ notification: Notification) {
        audioStatus = lang.text("音频已关闭", "Audio off")
        rangeHint = lang.text("等待信号输入", "Waiting for source")
        if let data = UserDefaults.standard.data(forKey: GameProfile.key) {
            do { profiles = try JSONDecoder().decode([GameProfile].self, from: data) }
            catch { banner = error.localizedDescription; diagnose(error) }
        }
        installMenus()
        refreshDevices()
        if finder, options.mode == "uvc" {
            let match = CaptureCapabilityFilter.selectedDevice(options.device, in: cameras)
            let auth = AVCaptureDevice.authorizationStatus(for: .video)
            if match == nil {
                banner = lang.text(
                    "未检测到采集卡（\(options.device)），请连接采集卡后点击重试或在设置中选择设备。",
                    "Capture device (\(options.device)) not detected. Connect it and retry, or select another device in Settings."
                )
                openIdleWindow(
                    title: lang.text("未检测到采集卡", "Capture Device Not Found"),
                    detail: lang.text("请连接 USB HDMI 采集卡后点击「重试连接」，或在设置中选择采集设备。",
                                      "Connect your USB HDMI capture card and click Retry, or open Settings to select a device.")
                )
                return
            }
            if auth == .denied || auth == .restricted {
                banner = lang.text(
                    "视频采集权限被拒绝，请在「系统设置 → 隐私与安全性 → 相机」中允许 Vaelis。",
                    "Video capture access denied. Allow Vaelis in System Settings → Privacy & Security → Camera."
                )
                openIdleWindow(
                    title: lang.text("需要视频采集权限", "Camera Permission Required"),
                    detail: lang.text("macOS 将采集卡归类为相机设备。请在「系统设置 → 隐私与安全性 → 相机」勾选 Vaelis 后点击「重试连接」。",
                                      "macOS treats USB capture cards as cameras. Enable Vaelis under Privacy & Security → Camera, then click Retry.")
                )
                return
            }
            // When auth is .authorized or .notDetermined, proceed directly to live UVC capture:
            // UVCFrameSource.start() requests Camera permission cleanly without showing synthetic test video.
        }
        restart()
        startStatusPolling()
    }

    private func startStatusPolling() {
        statusTask?.cancel()
        statusTask = Task {
            while !Task.isCancelled {
                updateAudioStatus()
                refreshDisplayHeadroom()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    func refreshDisplayHeadroom() {
        guard let display else { return }
        display.refreshScreenProfile()
        syncPublishedDisplayState(from: display)
    }

    private func syncPublishedDisplayState(from display: Metal4DisplayPresenter) {
        let name = display.screenDisplayName
        let active = display.screenActiveEDRHeadroom
        let potential = display.screenPotentialEDRHeadroom
        let maxFPS = display.screenMaxFPS
        let supportsEDR = !display.screenProfile.hasScreen || display.screenProfile.supportsEDR
        let fallback = display.isEDRFallbackToSDR
        if name != displayName { displayName = name }
        if abs(active - screenActiveHeadroom) > 0.02 { screenActiveHeadroom = active }
        if abs(potential - screenPotentialHeadroom) > 0.02 { screenPotentialHeadroom = potential }
        if maxFPS != screenMaxFPS { screenMaxFPS = maxFPS }
        if supportsEDR != screenSupportsEDR { screenSupportsEDR = supportsEDR }
        if fallback != isEDRFallbackToSDR { isEDRFallbackToSDR = fallback }
    }

    private func effectiveDisplayHz(for cadence: CadenceMode) -> Int {
        let requested = options.displayHz(for: cadence)
        let cap = screenMaxFPS >= 119 ? 120 : 60
        return min(requested, cap)
    }

    private func handleScreenProfileChanged(_ profile: DisplayScreenProfile) {
        guard let display else { return }
        syncPublishedDisplayState(from: display)
        let effectiveRate = effectiveDisplayHz(for: cadence)
        if effectiveRate != rate {
            rate = effectiveRate
            display.setRate(rate == 120 ? .hz120 : .hz60)
        }
        let maxHz = profile.maxFramesPerSecond
        if let runner { Task { await runner.setMaxDisplayHz(maxHz) } }
        syncTiming()
        updateSourceDescription()
    }

    func applyXDRPreset(_ rec: XDRCalibrationRecommendation) {
        options.controls.color.edr.isEnabled = true
        options.controls.color.edr.highlightBoost = rec.highlightBoost
        options.controls.color.edr.gamutVibrance = rec.gamutVibrance
        applyDisplayControls()
        save()
    }

    private func openIdleWindow(title: String, detail: String) {
        do {
            let context = try Metal4Context()
            let view = try Metal4DisplayPresenter(context: context, rate: .hz60, showsHUD: false,
                                                  aspectRatio: CGSize(width: options.width, height: options.height),
                                                  persistsWindowFrame: true)
            display?.onError = nil
            display?.close()
            display = view
            view.language = lang
            view.onScreenProfileChanged = { [weak self] profile in self?.handleScreenProfileChanged(profile) }
            view.onCommand = { [weak self] in self?.handle($0) }
            syncPublishedDisplayState(from: view)
            view.onRetryCapture = { [weak self] in
                guard let self else { return }
                self.refreshDevices()
                self.restart()
            }
            view.setStatusOverlay(title: title, detail: detail)
            startStatusPolling()
        } catch {
            diagnose(error)
            showSettings()
        }
    }

    func refreshDevices() {
        cameras = UVCFrameSource.discoverDevices()
        do { endpoints = try AudioDeviceDiscovery.devices() }
        catch { audioDiagnostic = "Audio device discovery: \(error)"; updateAudioStatus() }
    }

    func showSettings() {
        refreshDevices()
        refreshDisplayHeadroom()
        if settings == nil {
            let panel = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 590, height: 650),
                                 styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
            panel.title = lang.text("Vaelis 设置", "Vaelis Settings")
            panel.contentViewController = NSHostingController(rootView: VaelisSettingsView(app: self))
            panel.collectionBehavior.formUnion([.fullScreenAuxiliary, .moveToActiveSpace])
            panel.isReleasedWhenClosed = false
            panel.center()
            settings = panel
            settingsCloseObserver = NotificationCenter.default.addObserver(
                forName: NSWindow.willCloseNotification, object: panel, queue: .main
            ) { [weak self] _ in
                Task { @MainActor in
                    self?.showsCalibrationPattern = false
                    self?.display?.focusViewport()
                }
            }
        } else {
            settings?.title = lang.text("Vaelis 设置", "Vaelis Settings")
        }
        settings?.makeKeyAndOrderFront(nil)
    }

    func applyLanguage() {
        display?.language = lang
        settings?.title = lang.text("Vaelis 设置", "Vaelis Settings")
        installMenus()
        if rangeHint != "" {
            rangeHint = sourceConnected ? currentRangeHint() : lang.text("等待信号输入", "Waiting for source")
        }
        updateAudioStatus()
        updateSourceDescription()
    }

    func save(captureApplied: Bool = false) {
        if captureApplied { previewSource = nil }
        var stored = options
        if let previewSource {
            stored.mode = previewSource.mode
            stored.fps = previewSource.fps
        }
        do { try stored.savePreferences() }
        catch { diagnose(error); banner = error.localizedDescription }
    }

    private func storeProfiles(_ updated: [GameProfile]) {
        do {
            UserDefaults.standard.set(try JSONEncoder().encode(updated), forKey: GameProfile.key)
            profiles = updated
            installMenus()
        } catch { banner = error.localizedDescription }
    }

    func saveProfile(_ name: String) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return }
        storeProfiles(profiles + [GameProfile(name: name, options: options)])
    }

    func deleteProfile(_ profile: GameProfile) { storeProfiles(profiles.filter { $0.id != profile.id }) }

    func applyProfile(_ profile: GameProfile) {
        do {
            options = try profile.applying(to: options)
            profileRevision += 1
            applyLanguage()
            save(captureApplied: true)
            restart()
        } catch { banner = error.localizedDescription }
    }

    func changeMasks(_ rects: [HUDMaskRect]) {
        options.controls.customHUDRects = rects
        if !rects.isEmpty { options.controls.protection = .custom }
        display?.hudMaskRects = rects
        updateProtection()
        save()
    }

    func updateDitherRemoval() {
        let enabled = options.controls.ditherRemoval, source = liveUVC
        Task { await source?.setDitherRemoval(enabled) }
    }

    private func endActivity() {
        if let activity { ProcessInfo.processInfo.endActivity(activity); self.activity = nil }
    }

    private func outputFile(in directory: URL, prefix: String, suffix: String) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let date = DateFormatter()
        date.locale = Locale(identifier: "en_US_POSIX")
        date.dateFormat = "yyyyMMdd-HHmmss"
        let stem = prefix + date.string(from: Date())
        let file = directory.appending(path: stem + suffix)
        return FileManager.default.fileExists(atPath: file.path)
            ? directory.appending(path: stem + "-" + UUID().uuidString.prefix(8) + suffix) : file
    }

    private func notice(_ message: String) {
        banner = message
        noticeLabel?.removeFromSuperview()
        guard let view = display?.window.contentView else { return }
        let label = NSTextField(wrappingLabelWithString: message)
        label.textColor = .white
        label.drawsBackground = true
        label.backgroundColor = .black.withAlphaComponent(0.8)
        label.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(label)
        NSLayoutConstraint.activate([label.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            label.widthAnchor.constraint(lessThanOrEqualTo: view.widthAnchor, multiplier: 0.9),
            label.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -32)])
        noticeLabel = label
        Task { [weak label] in
            try? await Task.sleep(for: .seconds(4))
            label?.removeFromSuperview()
        }
    }

    private func snapshot() {
        guard let display, snapshotTask == nil else { return }
        snapshotTask = Task {
            defer { snapshotTask = nil }
            do {
                let url = try outputFile(in: URL.picturesDirectory.appending(path: "Vaelis"), prefix: "vaelis-",
                                         suffix: display.effectiveEDREnabled ? "-hdr-pq.png" : ".png")
                let result = try await display.captureSnapshot(to: url, sdrNits: 400)
                let label = "\(result.width)×\(result.height) " + (result.isHDRPQ ? "HDR PQ" : "SDR")
                notice(lang.text("已保存 \(label) 截图：", "Saved \(label) snapshot: ") + url.path)
            } catch { notice(error.localizedDescription) }
        }
    }

    var videoActionTitle: String {
        videoRecording ? lang.text("停止 HEVC 录制", "Stop HEVC Recording") : lang.text("录制 HEVC 视频", "Record HEVC Video")
    }

    @objc func toggleVideoRecording() {
        if videoRecording { finishVideo(); return }
        guard sourceConnected, !videoFinishing else { return }
        do {
            let url = try outputFile(in: clipsFolder(), prefix: "video-", suffix: ".mov")
            videoRecorder = LiveVideoRecorder(url: url) { [weak self] in
                Task { @MainActor in
                    guard self?.videoRecorder?.url == url else { return }
                    self?.finishVideo()
                }
            }
            videoRecording = true
            videoStatus = lang.text("正在录制：", "Recording: ") + url.lastPathComponent
            notice(videoStatus)
        } catch { notice(error.localizedDescription) }
    }

    private func finishVideo() {
        guard let recorder = videoRecorder else { return }
        videoRecorder = nil
        videoRecording = false
        videoFinishing = true
        videoFinishTask = Task {
            do {
                let drops = try await recorder.finish()
                videoStatus = lang.text("已保存（丢帧 \(drops)）：", "Saved (\(drops) skipped): ") + recorder.url.path
            } catch { videoStatus = error.localizedDescription }
            notice(videoStatus)
            videoFinishing = false
            videoFinishTask = nil
        }
    }

    // Stop the old producer (including a suspended nextFrame) and drain its
    // GPU completions before reacquiring the same device. Ignore stale sinks.
    func restart() {
        finishVideo()
        endActivity()
        isEditingMasks = false
        measuredPipelineMs = 0
        confirmedPresentationMs = nil
        cadenceStartCaptureNS = 0
        generation += 1
        let revision = generation, prior = runTask, old = runner
        prior?.cancel()
        runner = nil
        audioTask?.cancel()
        audio.stop()
        audioDiagnostic = nil
        cadence = .unknown
        // stop() releases the route but retains the timing filter across sessions.
        syncTiming()
        lowRawFPSSinceNS = nil
        rawFPSWarning = nil
        latestUpstream = nil
        sourceConnected = false
        liveUVC = nil
        rangeHint = lang.text("等待信号输入", "Waiting for source")
        runTask = Task { [self] in
            await old?.source.stop()
            await prior?.value
            guard revision == generation, !Task.isCancelled else { return }
            activity = ProcessInfo.processInfo.beginActivity(options: [.idleDisplaySleepDisabled, .idleSystemSleepDisabled, .latencyCritical],
                reason: "Vaelis live console gameplay capture and presentation")
            defer { if revision == generation { endActivity() } }
            do {
                let selected = options
                let context = try Metal4Context()
                let wasShowingSettings = settings?.isKeyWindow == true
                let oldDisplay = display
                rate = selected.hz
                let view = try Metal4DisplayPresenter(context: context, rate: rate == 120 ? .hz120 : .hz60,
                    showsHUD: selected.hud, aspectRatio: CGSize(width: selected.width, height: selected.height),
                    persistsWindowFrame: true)
                display = view
                syncPublishedDisplayState(from: view)
                let cappedInitialRate = effectiveDisplayHz(for: selected.cadence)
                if cappedInitialRate != rate {
                    rate = cappedInitialRate
                    view.setRate(rate == 120 ? .hz120 : .hz60)
                }
                view.onScreenProfileChanged = { [weak self] profile in self?.handleScreenProfileChanged(profile) }
                view.hudMaskRects = options.controls.customHUDRects
                view.onHUDMasksChanged = { [weak self] rects in self?.changeMasks(rects) }
                oldDisplay?.onError = nil
                oldDisplay?.close()
                if wasShowingSettings { settings?.makeKeyAndOrderFront(nil) }
                syncTelemetryRecorder(for: selected, forceNewSession: true)
                applyDisplayControls()
                view.onCommand = { [weak self] in self?.handle($0) }
                view.onConfirmedPresentationLatency = { [weak self] ageMs in
                    guard let self, revision == self.generation, self.sourceConnected,
                          ageMs.isFinite, ageMs > 0, ageMs < 150 else { return }
                    // Same-Hz cadence changes can leave an old original in flight.
                    // Reject ages older than the first capture of the new cadence.
                    if self.confirmedPresentationMs == nil,
                       ageMs * 1e6 > Double(nowNS()) - Double(self.cadenceStartCaptureNS) { return }
                    self.confirmedPresentationMs = ageMs
                    if self.options.audioEnabled { self.syncTiming() }
                }
                view.onTelemetry = { [weak self, weak view] snapshot in
                    guard let self, let view, revision == self.generation,
                          self.options.controls.recordTelemetryLog, let upstream = self.latestUpstream else { return }
                    let audio = self.audio.state == .running ? self.audio.status : nil
                    let unoccluded = view.window.occlusionState.contains(.visible)
                    self.telemetryRecorder.record(
                        snapshot: snapshot,
                        upstream: upstream,
                        displayGpuMs: view.latestDisplayMeasurement?.gpuMs,
                        sourceFourCC: self.options.mode == "uvc" ? self.options.format.rawValue : "bgra8Unorm",
                        queueAgeMs: view.latestQueueAgeMs,
                        captureToPresentedMs: view.latestConfirmedPresentationLatencyMs,
                        pacingCounters: view.pacingCounters,
                        edrEnabled: view.effectiveEDREnabled,
                        splitEnabled: self.options.controls.split.isEnabled,
                        audioDelayMs: audio?.targetDelayMs,
                        audioCallbackFrames: audio.map { .init(input: $0.inputCallbackFrames, output: $0.outputCallbackFrames) },
                        windowUnoccluded: unoccluded
                    )
                }
                view.onRetryCapture = { [weak self] in
                    guard let self else { return }
                    self.refreshDevices()
                    self.restart()
                }
                view.onError = { [weak self] error in self?.videoFailure(error, revision: revision) }
                if selected.mode == "uvc" {
                    view.setStatusOverlay(
                        title: lang.text("正在连接采集卡…", "Connecting to capture card…"),
                        detail: "\(selected.device) · \(selected.width)×\(selected.height) @ \(Int(selected.fps))Hz"
                    )
                }
                let current = try await VaelisPipelineRunner(context: context, options: selected)
                guard revision == generation, !Task.isCancelled else { return }
                runner = current
                await current.setMaxDisplayHz(view.screenMaxFPS)
                await current.setFastMotionFallback(options.controls.fastMotionFallback)
                await current.pipeline?.setHUDProtection(options.protection)
                let estimator = await current.pipeline?.estimator
                guard revision == generation, !Task.isCancelled else { return }
                try await current.run { [weak self] batch in
                    try await self?.present(batch, estimator: estimator, revision: revision)
                }
                if !Task.isCancelled, revision == generation {
                    finishVideo()
                    sourceConnected = false
                    audioTask?.cancel()
                    audio.stop()
                    liveUVC = nil
                    banner = lang.text("采集已结束，请重新连接采集卡并应用设置。", "Capture ended. Reconnect and apply capture settings.")
                    showSettings()
                }
            } catch {
                if !Task.isCancelled { videoFailure(error, revision: revision) }
            }
        }
    }

    private func videoFailure(_ error: any Error, revision: Int) {
        guard revision == generation else { return }
        generation += 1
        endActivity()
        finishVideo()
        sourceConnected = false
        liveUVC = nil
        runTask?.cancel()
        if let runner { Task { await runner.source.stop() } }
        audioTask?.cancel()
        audio.stop()
        diagnose(error)
        banner = error.localizedDescription
        display?.setStatusOverlay(title: lang.text("无法启动采集", "Capture Failed"), detail: error.localizedDescription)
        showSettings()
    }

    func applyDisplayControls() {
        guard let display else { return }
        display.language = lang
        display.colorSettings = options.controls.color
        display.setSplitCompare(options.controls.split)
        display.showsHUD = options.hud
        display.showsCalibrationPattern = showsCalibrationPattern
        audio.isMuted = options.controls.muted
        display.isAudioMuted = audio.isMuted
        refreshDisplayHeadroom()
        syncTelemetryRecorder(for: options, forceNewSession: false)
        updateSourceDescription()
    }

    func syncTelemetryRecorder(for selected: Options? = nil, forceNewSession: Bool = false) {
        let opt = selected ?? options
        if opt.controls.recordTelemetryLog {
            guard forceNewSession || !telemetrySessionOpen else { return }
            telemetrySessionOpen = true
            let meta = TelemetryRecorder.SessionMeta(
                type: "session_start",
                startedAt: ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withInternetDateTime]),
                mode: opt.mode,
                device: opt.device,
                transport: opt.transport.label,
                requestedWidth: opt.width,
                requestedHeight: opt.height,
                requestedFPS: opt.fps,
                pixelFormat: opt.format.rawValue,
                colorRange: opt.range.rawValue,
                backend: opt.backend.rawValue,
                preset: opt.preset.rawValue,
                hudProtection: opt.controls.protection.rawValue,
                audioEnabled: opt.audioEnabled
            )
            telemetryRecorder.startSession(meta: meta)
        } else if telemetrySessionOpen {
            telemetrySessionOpen = false
            telemetryRecorder.stop()
        }
    }

    func openTelemetryLogsFolder() {
        let dir = telemetryRecorder.directoryURL
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }

    func updateFastMotionFallback() {
        let enabled = options.controls.fastMotionFallback
        if let runner { Task { await runner.setFastMotionFallback(enabled) } }
    }

    func updateProtection() {
        let config = options.protection
        if let runner { Task { await runner.pipeline?.setHUDProtection(config) } }
        updateSourceDescription()
    }

    func updateRestoration() {
        let mode = options.controls.restoration
        if let uvc = runner?.source as? UVCFrameSource {
            Task { await uvc.setRestoration(mode) }
        }
        updateSourceDescription()
    }

    func handle(_ command: DisplayCommand) {
        guard let display else { return }
        switch command {
        case .toggleHUD: options.hud = display.showsHUD
        case .toggleSplitCompare, .moveDividerLeft, .moveDividerRight, .setDivider: options.controls.split = display.splitCompare
        case .toggleEDR, .cycleColorSpace: options.controls.color = display.colorSettings
        case .toggleHUDMaskEditor:
            isEditingMasks = display.isEditingHUDMasks
            if isEditingMasks {
                display.hudMaskRects = options.controls.customHUDRects.isEmpty ? options.protection.rects : options.controls.customHUDRects
                display.window.makeKeyAndOrderFront(nil)
            }
            return
        case .captureSnapshot: snapshot(); return
        case .toggleFullscreen: return
        case .showSettings: showSettings(); return
        case .toggleColorRange:
            guard options.mode == "uvc" else { return }
            options.range = options.range == .videoRange ? .fullRange : .videoRange
            restart()
        case .toggleHUDProtection:
            if options.protection.isEnabled {
                options.controls.lastProtection = options.controls.protection
                options.controls.lastStaticGuard = options.controls.staticGuard
                options.controls.protection = .none
                options.controls.staticGuard = false
            } else {
                options.protectionEnabled = true
                options.controls.protection = options.controls.lastProtection ?? .actionRPG
                options.controls.staticGuard = options.controls.lastStaticGuard ?? true
            }
            updateProtection()
        case .toggleAudioMute:
            options.controls.muted.toggle()
            audio.isMuted = options.controls.muted
            display.isAudioMuted = audio.isMuted
        }
        updateSourceDescription()
        save()
    }

    func configureAudio() {
        audioTask?.cancel()
        audio.stop()
        audioDiagnostic = nil
        guard options.audioEnabled else { updateAudioStatus(); return }
        audioTask = Task {
            do {
                if AVCaptureDevice.authorizationStatus(for: .audio) != .authorized {
                    guard AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined,
                          Bundle.main.object(forInfoDictionaryKey: "NSMicrophoneUsageDescription") != nil,
                          await AVCaptureDevice.requestAccess(for: .audio) else {
                        throw UsageError(lang.text("请在「系统设置 → 隐私与安全性 → 麦克风」中允许 Vaelis，然后重新启用音频。",
                                                   "Allow Vaelis under Privacy & Security → Microphone, then enable audio again."))
                    }
                }
                try Task.checkCancellation()
                let devices = try AudioDeviceDiscovery.devices()
                func uid(_ selector: String?, input: Bool) throws -> String? {
                    guard let selector else { return nil }
                    guard !selector.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                        throw UsageError("Audio device name or UID cannot be empty.")
                    }
                    let eligible = devices.filter { input ? $0.inputChannelCount > 0 : $0.outputChannelCount > 0 }
                    if let exact = eligible.first(where: { $0.uid == selector }) { return exact.uid }
                    let matches = eligible.filter { $0.name.localizedCaseInsensitiveContains(selector) }
                    guard matches.count <= 1 else { throw UsageError("Ambiguous audio device '\(selector)'. Select by UID.") }
                    // Picker UIDs and CLI names share one field. An unmatched UID
                    // is opaque; keep it pinned so HAL can reconnect it later.
                    return matches.first?.uid ?? selector
                }
                audio.isMuted = options.controls.muted
                syncTiming()
                let input = try uid(options.audioInput, input: true)
                let selected = input == nil ? AudioDeviceDiscovery.preferredInput(in: devices) : devices.first { $0.uid == input }
                audio.downmixMode = options.downmix.mode(channels: selected?.inputChannelCount ?? 0)
                try audio.start(inputUID: input, outputUID: uid(options.audioOutput, input: false))
            } catch {
                guard !Task.isCancelled else { return }
                audioDiagnostic = error is UsageError ? error.localizedDescription : String(describing: error)
                if case .failed = audio.state { audioDiagnostic = nil } // Engine retries and publishes status.
            }
            updateAudioStatus()
        }
    }

    func syncTiming() {
        let cappedTo60 = screenMaxFPS < 119
        let screenSuppresses = cappedTo60 && (cadence == .fps60Native || cadence == .fps40In120 || options.fastTransport)
        let timing: AudioVideoTiming
        if !options.controls.syncAudio || options.backend == .passthrough ||
           options.suppressesLiveInterpolation(for: cadence) || screenSuppresses {
            timing = .passthrough
        }
        else {
            timing = switch cadence {
            case .fps30In60: (cappedTo60 || options.multiplier == .x2) ? .fps30To60 : .fps30To120
            case .fps40In120: .fps40To120
            case .fps60Native: .fps60To120
            case .unknown: .passthrough
            }
        }
        // Confirmed original-frame age already includes the lookahead that audio adds.
        let pipelineLatencyMs = confirmedPresentationMs.map { ageMs in
            let baseMs = timing.delayMs(pipelineLatencyMs: 0, manualTrimMs: 0)
            return max(0, ageMs - baseMs)
        } ?? measuredPipelineMs
        audio.setVideoTiming(timing, pipelineLatencyMs: timing == .passthrough ? 0 : pipelineLatencyMs,
                             manualTrimMs: options.audioTrim)
    }

    func updateAudioStatus() {
        let status = audio.status
        let line: String
        if let audioDiagnostic { line = audioDiagnostic }
        else {
            switch status.state {
            case .stopped: line = options.audioEnabled ? lang.text("音频未运行", "Audio not running") : lang.text("音频已关闭", "Audio off")
            case .waitingForDevice(let name): line = lang.text("等待音频设备 \(name)… 请连接或更换路由。", "Waiting for \(name). Connect it or select another audio route.")
            case .failed(let message): line = lang.text("音频异常：\(message)", "Audio: \(message)")
            case .running:
                audio.downmixMode = options.downmix.mode(channels: status.inputChannels)
                let delayStr = String(format: "%.1f", status.targetDelayMs)
                let quantum = "\(status.inputCallbackFrames)/\(status.outputCallbackFrames)f"
                line = lang.text(
                    "\(status.inputDeviceName ?? "输入") → \(status.outputDeviceName ?? "输出") · \(status.inputChannels)声道 · 输入/输出回调 \(quantum) · 同步目标 \(delayStr) ms" + (status.isMuted ? " · 已静音" : ""),
                    "\(status.inputDeviceName ?? "Input") → \(status.outputDeviceName ?? "Output") · \(status.inputChannels)ch · I/O callbacks \(quantum) · sync target \(delayStr) ms" + (status.isMuted ? " · muted" : "")
                )
            }
        }
        if line != audioStatus {
            audioStatus = line
            FileHandle.standardError.write(Data(("Vaelis: " + line + "\n").utf8))
            updateSourceDescription()
        }
    }

    private func updateSourceDescription() {
        let config = options.protection
        let mask = config.isEnabled ? options.controls.protection.rawValue : HUDProtectionPreset.none.rawValue
        let staticGuard = config.isEnabled && config.staticGuardEnabled
        display?.sourceDescription = "\(options.sourceDescription) requested=\(options.fps)Hz backend=\(options.backend.rawValue) HUD mask=\(mask) staticGuard=\(staticGuard)\n\(audioStatus)"
        let sourceName = options.mode == "uvc" ? options.device : lang.text("合成测试源", "Synthetic")
        var transportParts: [String] = []
        if options.mode == "uvc" {
            transportParts.append(options.transport == .mjpeg ? "mjpeg" : "raw")
            if options.transport == .raw, let rawFPSWarning { transportParts.append("\(rawFPSWarning)fps⚠") }
            let kMode = options.controls.restoration.resolvedKernelMode(isMJPEG: options.transport == .mjpeg)
            if kMode == 2 { transportParts.append(lang.text("画质还原", "Restore")) }
            else if kMode == 1 { transportParts.append(lang.text("色度重建", "Chroma")) }
        }
        let transportLabel: String? = transportParts.isEmpty ? nil : transportParts.joined(separator: "·")
        let hudProtLabel: String?
        if !config.rects.isEmpty {
            hudProtLabel = lang.text("HUD 保护", "HUD Guard")
        } else {
            hudProtLabel = staticGuard ? lang.text("静态保护", "Static Guard") : nil
        }
        let compactAudio: String?
        if !options.audioEnabled {
            compactAudio = lang.text("音频关", "Audio off")
        } else if options.controls.muted {
            compactAudio = lang.text("音频静音", "Muted")
        } else if case .running = audio.state {
            let st = audio.status
            let mix = st.inputChannels >= 4 ? "4ch→2ch" : "\(st.inputChannels)ch"
            let frames = st.inputCallbackFrames == st.outputCallbackFrames
                ? "\(st.inputCallbackFrames)f" : "\(st.inputCallbackFrames)/\(st.outputCallbackFrames)f"
            compactAudio = String(format: lang.text("音频 %@ %@ · 同步 %.0fms", "Audio %@ %@ · sync %.0fms"), mix, frames, st.targetDelayMs)
        } else {
            compactAudio = lang.text("音频等待", "Audio wait")
        }
        let screenNotice: String? = (options.displayHz(for: cadence) > effectiveDisplayHz(for: cadence))
            ? lang.text("\(screenMaxFPS)Hz屏限速", "\(screenMaxFPS)Hz cap") : nil
        display?.hudContext = HUDContext(sourceName: sourceName, transportLabel: transportLabel,
                                         hudProtectionLabel: hudProtLabel, audioLabel: compactAudio,
                                         screenNotice: screenNotice,
                                         isRecordingLog: options.controls.recordTelemetryLog)
    }

    private func currentRangeHint() -> String {
        guard options.mode == "uvc" else { return lang.text("合成测试 RGB：全范围 (0–255)。", "Synthetic RGB: full range.") }
        let card = CaptureCapabilityFilter.selectedDevice(options.device, in: cameras)
        if let card, let format = AVCaptureDevice(uniqueID: card.uniqueID)?.activeFormat.formatDescription,
           let full = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_FullRangeVideo) as? Bool {
            return full
                ? lang.text("设备元数据指示为全范围 Full (0–255)。", "Device metadata indicates full range (0–255).")
                : lang.text("设备元数据指示为电视范围 Limited (16–235)。", "Device metadata indicates limited range (16–235).")
        }
        return lang.text(
            "实时 \(options.format.rawValue) 输入默认按 Limited (16–235) 解码，仅在确认主机输出 Full 时手动切换。",
            "Live \(options.format.rawValue) input: nominal limited luma 16–235. Override only for a known full-range source."
        )
    }

    private func updateTransportWarning(_ batch: PresentationBatch) {
        var warning: Int?
        if options.mode == "uvc", options.transport == .raw, options.width == 3840, options.fps >= 59,
           batch.captureFPS > 1, batch.captureFPS < options.fps * 0.85 {
            // Admission timestamps are monotonic in sink order, independent of display stalls.
            let since = lowRawFPSSinceNS ?? batch.admissionNS
            lowRawFPSSinceNS = since
            if batch.admissionNS - since >= 2_000_000_000 { warning = Int(batch.captureFPS.rounded()) }
        } else {
            lowRawFPSSinceNS = nil
        }
        guard warning != rawFPSWarning else { return }
        rawFPSWarning = warning
        updateSourceDescription()
    }

    private func present(_ batch: PresentationBatch, estimator: (any FlowEstimator)?, revision: Int) async throws {
        guard revision == generation, let display else { return }
        if cadence != batch.cadence {
            confirmedPresentationMs = nil
            cadenceStartCaptureNS = batch.original.captureHostTimeNs
            cadence = batch.cadence
            let requested = effectiveDisplayHz(for: cadence)
            if cadence != .unknown, requested != rate {
                rate = requested
                display.setRate(rate == 120 ? .hz120 : .hz60)
            }
            updateSourceDescription()
        }
        updateTransportWarning(batch)
        let frame = batch.original
        // UVCFrameSource publishes decoded RGB. Report the negotiated source
        // format's range, not invented pre-decode extrema from clipped RGB.
        if !sourceConnected {
            sourceConnected = true
            liveUVC = runner?.source as? UVCFrameSource
            rangeHint = currentRangeHint()
            updateDitherRemoval()
            configureAudio()
        }
        let timings = FrameTimings(flowMs: batch.timings.flowMs, warpMs: batch.timings.warpMs, metalFXMs: 0,
                                   totalMs: elapsedMS(batch.admissionNS))
        let telemetry = PipelineTelemetrySnapshot(captureFPS: batch.captureFPS, detectedCadence: batch.cadence,
            presentationFPS: 0, timings: timings, droppedFrames: batch.drops, width: frame.width, height: frame.height,
            drawableWidth: 0, drawableHeight: 0, pixelFormat: frame.pixelFormat, colorRange: frame.colorRange,
            flowBackend: estimator?.backend ?? .passthrough, modelVersion: estimator?.spec.modelVersion ?? "none",
            flowScale: estimator?.spec.scale ?? .quarter, scalerPath: "awaiting drawable",
            sourceContentFPS: batch.sourceContentFPS, interpolatedFPS: batch.interpolatedFPS, targetFPS: rate)
        latestUpstream = .init(captureDrops: batch.captureDrops, admissionDrops: batch.admissionDrops,
                               lumaDiff: batch.lumaMeanAbsDiff)
        // A suppressed midpoint still incurred compute latency before presentation.
        measuredPipelineMs = batch.timings.warpMs == 0 ? 0 :
            timings.flowMs + timings.warpMs + (display.latestDisplayMeasurement?.gpuMs ?? 0)
        // Once confirmed, only feed the engine's EMA on new presentation feedback.
        if options.audioEnabled, confirmedPresentationMs == nil { syncTiming() }
        try display.present(frame, generated: batch.generated, telemetry: telemetry)
        videoRecorder?.offer(batch)
        if options.log, elapsedMS(lastLog) >= 1000 {
            let visible = display.window.occlusionState.contains(.visible)
            print("\(display.latestTelemetry ?? telemetry) targetRate=\(rate) \(options.sourceDescription) windowUnoccluded=\(visible)")
            lastLog = nowNS()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        finishVideo()
        let finishing = videoFinishTask, capturing = snapshotTask
        guard clipTask != nil || finishing != nil || capturing != nil else { return .terminateNow }
        let clip = clipTask
        clipStopping = clip != nil
        clip?.cancel()
        Task { await clip?.value; await finishing?.value; await capturing?.value; sender.reply(toApplicationShouldTerminate: true) }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) {
        endActivity()
        runTask?.cancel()
        statusTask?.cancel()
        audioTask?.cancel()
        audio.stop()
        telemetryRecorder.stop()
    }
}

import AppKit
import os
import QuartzCore
import VaelisCore

public enum DrawableSizing {
    public static func pixels(bounds: CGSize, backingScaleFactor: CGFloat) -> CGSize {
        CGSize(width: (bounds.width * backingScaleFactor).rounded(),
               height: (bounds.height * backingScaleFactor).rounded())
    }
}

public struct HUDContext: Sendable, Equatable {
    public var sourceName: String
    public var transportLabel: String?
    public var hudProtectionLabel: String?
    public var audioLabel: String?
    public var screenNotice: String?
    public var isRecordingLog: Bool

    public init(sourceName: String = "UVC", transportLabel: String? = nil,
                hudProtectionLabel: String? = nil, audioLabel: String? = nil,
                screenNotice: String? = nil, isRecordingLog: Bool = false) {
        self.sourceName = sourceName
        self.transportLabel = transportLabel
        self.hudProtectionLabel = hudProtectionLabel
        self.audioLabel = audioLabel
        self.screenNotice = screenNotice
        self.isRecordingLog = isRecordingLog
    }
}

@MainActor
public final class Metal4DisplayPresenter: NSObject, DisplayPresenter, NSWindowDelegate {
    public let window: NSWindow
    private let viewport: MetalViewport
    private let context: Metal4Context
    let pacer: DisplayLinkPacer
    private let logger = Logger(subsystem: "Vaelis", category: "Display")
    enum FullScreenState: Equatable {
        case windowed, entering, fullScreen, exiting
        var isTransitioning: Bool { self == .entering || self == .exiting }
        var isActiveOrTransitioning: Bool { self != .windowed }
    }

    private let aspectRatio: CGSize?
    private let framePersistenceKey: String?
    private(set) var fullScreenState: FullScreenState = .windowed
    private var fittingWindow = false
    private var screenParamsObserver: NSObjectProtocol?
    private var appliedPixelFormat: MTLPixelFormat = .bgra8Unorm
    var screenProfileOverride: DisplayScreenProfile? {
        didSet { handleScreenEnvironmentChange(fitWindow: false) }
    }
    public private(set) var screenProfile = DisplayScreenProfile()
    public var onScreenProfileChanged: ((DisplayScreenProfile) -> Void)?
    public var onCommand: ((DisplayCommand) -> Void)?
    public var colorSettings = DisplayColorSettings() {
        didSet {
            guard colorSettings != oldValue else { return }
            if colorSettings.pacingMode != oldValue.pacingMode { pacer.setMode(colorSettings.pacingMode) }
            if colorSettings.scaleMode != oldValue.scaleMode { viewport.scaleMode = colorSettings.scaleMode }
            reconfigureDisplayLayer(notifyTransitionIfFormatChanged: true)
            if let latestTelemetry, viewport.showsHUD { applyHUDText(latestTelemetry) }
            logger.info("\(self.colorStatus, privacy: .public)")
        }
    }
    public private(set) var splitCompare = SplitCompareState()
    public var screenDisplayName: String { screenProfile.localizedName }
    public var screenActiveEDRHeadroom: Float { screenProfile.activeEDRHeadroom }
    public var screenPotentialEDRHeadroom: Float { screenProfile.potentialEDRHeadroom }
    public var screenMaxFPS: Int { screenProfile.maxFramesPerSecond }
    public var effectiveEDREnabled: Bool { screenProfile.resolvedEDREnabled(for: colorSettings.edr) }
    public var isEDRFallbackToSDR: Bool { colorSettings.edr.isEnabled && !effectiveEDREnabled }
    public var effectiveColorSettings: DisplayColorSettings {
        colorSettings.resolvedForDisplay(effectiveEDR: effectiveEDREnabled)
    }
    public var activeEDRHeadroom: Float {
        screenProfile.resolvedEDRHeadroom(for: colorSettings.edr)
    }
    public var showsCalibrationPattern: Bool = false {
        didSet { viewport.setCalibrationBanner(visible: showsCalibrationPattern) }
    }
    private var colorStatus: String {
        let space = effectiveEDREnabled ? "Linear Display P3" : colorSettings.colorSpace.label
        let mode: String
        if effectiveEDREnabled { mode = EDRSettings.label }
        else if isEDRFallbackToSDR { mode = "SDR (EDR fallback on \(screenDisplayName))" }
        else { mode = "SDR" }
        return String(format: "%@ | %@ | EDR %.1fx | %@ %dHz | Split %@", space, mode, activeEDRHeadroom,
                      screenDisplayName, screenMaxFPS, splitCompare.isEnabled ? "on" : "off")
    }
    private var lastHUDUpdate = -Double.infinity
    public private(set) var latestTelemetry: PipelineTelemetrySnapshot?
    public private(set) var lastError: (any Error)?
    /// Updated by the audio owner after it handles a mute request.
    public var isAudioMuted: Bool = false {
        didSet { viewport.setControl(.toggleAudioMute, active: isAudioMuted) }
    }
    public var sourceDescription: String?
    public var language: AppLanguage = .system {
        didSet {
            viewport.language = language
            if let latestTelemetry, viewport.showsHUD {
                applyHUDText(latestTelemetry)
            }
        }
    }
    public var hudContext = HUDContext() {
        didSet {
            if let latestTelemetry, viewport.showsHUD {
                applyHUDText(latestTelemetry)
            }
        }
    }
    public var onTelemetry: ((PipelineTelemetrySnapshot) -> Void)?
    public var onRetryCapture: (() -> Void)? {
        get { viewport.onRetry }
        set { viewport.onRetry = newValue }
    }
    public var isEditingHUDMasks: Bool {
        get { viewport.isEditingHUDMasks }
        set { viewport.isEditingHUDMasks = newValue }
    }
    public var hudMaskRects: [HUDMaskRect] {
        get { viewport.hudMaskRects }
        set { viewport.hudMaskRects = newValue }
    }
    public var onHUDMasksChanged: (([HUDMaskRect]) -> Void)? {
        get { viewport.onHUDMasksChanged }
        set { viewport.onHUDMasksChanged = newValue }
    }
    public var onError: ((any Error) -> Void)?
    /// Same completed submission as the snapshot delivered to onTelemetry.
    public var latestDisplayMeasurement: DisplayMeasurement? { pacer.latestMeasurement }
    /// Capture to WindowServer presentation, for confirmed originals with a valid host timestamp.
    public var latestConfirmedPresentationLatencyMs: Double? { pacer.latestConfirmedPresentationLatencyMs }
    /// Time spent waiting for submission, excluding GPU execution.
    public var latestQueueAgeMs: Double { pacer.latestQueueAgeMs }
    public var onConfirmedPresentationLatency: ((Double) -> Void)? {
        get { pacer.onConfirmedPresentationLatency }
        set { pacer.onConfirmedPresentationLatency = newValue }
    }
    public var pacingCounters: DisplayPacingCounters { pacer.counters }
    public var droppedFrames: UInt64 { pacer.droppedFrames }
    public var showsHUD: Bool {
        get { viewport.showsHUD }
        set { viewport.showsHUD = newValue }
    }

    public init(context: Metal4Context, rate: DisplayRate = .hz60, showsHUD: Bool = true,
                contentSize: CGSize = CGSize(width: 1280, height: 720),
                aspectRatio: CGSize? = CGSize(width: 16, height: 9),
                persistsWindowFrame: Bool = false, showsWindow: Bool = true) throws {
        if let aspectRatio, !(aspectRatio.width.isFinite && aspectRatio.height.isFinite &&
                              aspectRatio.width > 0 && aspectRatio.height > 0) {
            throw VaelisError.invalidFrame("Display aspect ratio must have finite positive dimensions")
        }
        self.context = context
        self.aspectRatio = aspectRatio
        framePersistenceKey = persistsWindowFrame && showsWindow ? "Vaelis.MainWindowFrame" : nil
        let renderer = try DisplayRenderSlot(context: context)
        _ = NSApplication.shared
        viewport = MetalViewport(size: contentSize, context: context, aspectRatio: aspectRatio)
        let nativeWindow = ViewportWindow(contentRect: CGRect(origin: .zero, size: contentSize),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window = nativeWindow
        window.title = "Vaelis"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.acceptsMouseMovedEvents = true
        window.collectionBehavior.insert(.fullScreenPrimary)
        window.backgroundColor = .black
        let canvas = NSView(frame: CGRect(origin: .zero, size: contentSize))
        canvas.wantsLayer = true
        canvas.layer?.backgroundColor = NSColor.black.cgColor
        window.contentView = canvas
        canvas.addSubview(viewport)
        viewport.translatesAutoresizingMaskIntoConstraints = false
        if let aspectRatio {
            window.contentAspectRatio = aspectRatio
        }
        NSLayoutConstraint.activate([
            viewport.leadingAnchor.constraint(equalTo: canvas.leadingAnchor),
            viewport.trailingAnchor.constraint(equalTo: canvas.trailingAnchor),
            viewport.topAnchor.constraint(equalTo: canvas.topAnchor),
            viewport.bottomAnchor.constraint(equalTo: canvas.bottomAnchor),
        ])
        window.isReleasedWhenClosed = false
        viewport.showsHUD = showsHUD
        pacer = DisplayLinkPacer(layer: viewport.metal, renderer: renderer, rate: rate)
        super.init()
        pacer.compositeOptions = { [weak self] in
            guard let self else { return .init() }
            return CompositeOptions(color: effectiveColorSettings, split: splitCompare,
                                    screenHeadroom: activeEDRHeadroom,
                                    calibrationPattern: showsCalibrationPattern)
        }
        viewport.moveDivider = { [weak self] x in self?.perform(.setDivider(x)) }
        viewport.command = { [weak self] in self?.perform($0) }
        nativeWindow.command = viewport.command
        nativeWindow.keyFallbackTarget = viewport
        pacer.didRender = { [weak self] snapshot in self?.update(snapshot) }
        pacer.didFail = { [weak self] error in
            guard let self else { return }
            lastError = error
            viewport.setStatus(title: language.text("画面输出中断", "Display Interrupted"), detail: error.localizedDescription)
            logger.error("\(error.localizedDescription, privacy: .public)")
            onError?(error)
        }
        if let framePersistenceKey, let descriptor = UserDefaults.standard.string(forKey: framePersistenceKey) {
            window.setFrame(from: descriptor)
        } else {
            window.center()
        }
        window.delegate = self
        screenProfile = captureCurrentScreenProfile()
        if showsWindow { fitWindowToCurrentScreenIfNeeded() }
        reconfigureDisplayLayer(notifyTransitionIfFormatChanged: false)
        screenParamsObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor in self?.handleScreenEnvironmentChange(fitWindow: true) }
        }
        window.makeFirstResponder(viewport)
        if showsWindow {
            window.makeKeyAndOrderFront(nil)
            viewport.touchControls()
        } else {
            pacer.setVisible(false)
        }
    }

    isolated deinit {
        if let screenParamsObserver { NotificationCenter.default.removeObserver(screenParamsObserver) }
        pacer.stop()
    }

    public func setRate(_ rate: DisplayRate) { pacer.setRate(rate) }
    public func setStatusOverlay(title: String?, detail: String?) { viewport.setStatus(title: title, detail: detail) }
    public func close() {
        if let screenParamsObserver {
            NotificationCenter.default.removeObserver(screenParamsObserver)
            self.screenParamsObserver = nil
        }
        window.close()
    }
    public func windowWillClose(_ notification: Notification) { persistFrame(); pacer.stop() }
    public func windowDidChangeOcclusionState(_ notification: Notification) {
        pacer.setVisible(window.occlusionState.contains(.visible))
    }
    public func windowDidMove(_ notification: Notification) { persistFrame() }
    public func windowDidResize(_ notification: Notification) { persistFrame() }
    public func focusViewport() {
        window.makeFirstResponder(viewport)
        if window.isVisible { window.makeKeyAndOrderFront(nil) }
    }

    public func windowWillEnterFullScreen(_ notification: Notification) {
        persistFrame()
        fullScreenState = .entering
        viewport.setFullScreenState(active: false, transitioning: true)
        // Unlock window aspect ratio using contentResizeIncrements=(1, 1) — never
        // contentAspectRatio = .zero, which leaves AppKit in aspect-ratio mode with a
        // 0:0 ratio and throws NSInternalInconsistencyException (NaN frame) on exit.
        window.contentResizeIncrements = NSSize(width: 1, height: 1)
        pacer.notifyScreenTransition()
    }
    public func windowDidEnterFullScreen(_ notification: Notification) {
        fullScreenState = .fullScreen
        viewport.setFullScreenState(active: true, transitioning: false)
        handleScreenEnvironmentChange(fitWindow: false)
        window.makeFirstResponder(viewport)
    }
    public func window(_ window: NSWindow, willUseFullScreenContentSize proposedSize: NSSize) -> NSSize {
        proposedSize
    }
    public func windowWillExitFullScreen(_ notification: Notification) {
        fullScreenState = .exiting
        viewport.setFullScreenState(active: true, transitioning: true)
        pacer.notifyScreenTransition()
    }
    public func windowDidExitFullScreen(_ notification: Notification) {
        fullScreenState = .windowed
        if let aspectRatio { window.contentAspectRatio = aspectRatio }
        // Refresh the live screen profile before fitting so desktop visibleFrame is current.
        handleScreenEnvironmentChange(fitWindow: true)
        viewport.setFullScreenState(active: false, transitioning: false)
        focusViewport()
        persistFrame()
    }
    public func windowDidFailToEnterFullScreen(_ window: NSWindow) {
        fullScreenState = .windowed
        if let aspectRatio { window.contentAspectRatio = aspectRatio }
        viewport.setFullScreenState(active: false, transitioning: false)
        focusViewport()
    }
    public func windowDidFailToExitFullScreen(_ window: NSWindow) {
        fullScreenState = .fullScreen
        viewport.setFullScreenState(active: true, transitioning: false)
        window.makeFirstResponder(viewport)
    }
    public func windowDidChangeScreen(_ notification: Notification) {
        handleScreenEnvironmentChange(fitWindow: true)
    }
    public func windowDidChangeScreenProfile(_ notification: Notification) {
        handleScreenEnvironmentChange(fitWindow: false)
    }
    public func windowDidChangeBackingProperties(_ notification: Notification) {
        viewport.updateSurface()
        handleScreenEnvironmentChange(fitWindow: false)
    }

    /// Re-reads the live NSScreen capabilities (headroom, refresh cap, backing scale, display ID)
    /// and updates the Metal layer whenever effective EDR or screen geometry changes.
    public func refreshScreenProfile() {
        handleScreenEnvironmentChange(fitWindow: false)
    }

    private func captureCurrentScreenProfile() -> DisplayScreenProfile {
        if let screenProfileOverride { return screenProfileOverride }
        guard let screen = window.screen else {
            return DisplayScreenProfile(hasScreen: false)
        }
        let number = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? 0
        return DisplayScreenProfile(
            displayID: number,
            localizedName: screen.localizedName,
            backingScaleFactor: screen.backingScaleFactor,
            frame: screen.frame,
            visibleFrame: screen.visibleFrame,
            potentialEDRHeadroom: Float(screen.maximumPotentialExtendedDynamicRangeColorComponentValue),
            activeEDRHeadroom: Float(screen.maximumExtendedDynamicRangeColorComponentValue),
            maxFramesPerSecond: screen.maximumFramesPerSecond,
            hasScreen: true
        )
    }

    private func handleScreenEnvironmentChange(fitWindow: Bool) {
        let previous = screenProfile
        let updated = captureCurrentScreenProfile()
        let screenChanged = updated.displayID != previous.displayID ||
            updated.backingScaleFactor != previous.backingScaleFactor ||
            updated.maxFramesPerSecond != previous.maxFramesPerSecond
        let headroomChanged = abs(updated.activeEDRHeadroom - previous.activeEDRHeadroom) > 0.02 ||
            abs(updated.potentialEDRHeadroom - previous.potentialEDRHeadroom) > 0.02
        screenProfile = updated
        if fitWindow { fitWindowToCurrentScreenIfNeeded() }
        let formatChanged = reconfigureDisplayLayer(notifyTransitionIfFormatChanged: false)
        viewport.updateSurface()
        if screenChanged || formatChanged {
            pacer.notifyScreenTransition()
            logger.info("\(self.colorStatus, privacy: .public)")
        }
        if screenChanged || headroomChanged || formatChanged {
            if let latestTelemetry, viewport.showsHUD { applyHUDText(latestTelemetry) }
            onScreenProfileChanged?(updated)
        }
    }

    @discardableResult
    private func reconfigureDisplayLayer(notifyTransitionIfFormatChanged: Bool) -> Bool {
        let effective = effectiveColorSettings
        let formatChanged = effective.pixelFormat != appliedPixelFormat
        appliedPixelFormat = effective.pixelFormat
        viewport.configure(color: effective, requestedEDR: colorSettings.edr.isEnabled)
        if formatChanged && notifyTransitionIfFormatChanged {
            pacer.notifyScreenTransition()
        }
        return formatChanged
    }

    private func fitWindowToCurrentScreenIfNeeded() {
        guard !fittingWindow, !fullScreenState.isActiveOrTransitioning, !window.styleMask.contains(.fullScreen),
              screenProfile.hasScreen else { return }
        guard let fitted = DisplayScreenProfile.fittedWindowFrame(
            current: window.frame, visibleFrame: screenProfile.visibleFrame, aspectRatio: aspectRatio
        ) else { return }
        fittingWindow = true
        defer { fittingWindow = false }
        window.setFrame(fitted, display: true)
    }

    private func persistFrame() {
        guard let framePersistenceKey, !fittingWindow, !fullScreenState.isActiveOrTransitioning, !window.styleMask.contains(.fullScreen) else { return }
        UserDefaults.standard.set(window.frameDescriptor, forKey: framePersistenceKey)
    }

    public func setSplitCompare(_ state: SplitCompareState) {
        splitCompare = state
        viewport.split = state
    }

    /// Keyboard and pill commands have the same path. Display-owned changes
    /// are applied first; capture/audio/settings requests belong to the app.
    public func perform(_ command: DisplayCommand) {
        switch command {
        case .toggleHUDMaskEditor: isEditingHUDMasks.toggle()
        case .captureSnapshot: break // The app owns destination selection.
        case .toggleHUD: showsHUD.toggle()
        case .toggleSplitCompare: setSplitCompare(.init(isEnabled: !splitCompare.isEnabled,
                                                        dividerPosition: splitCompare.dividerPosition))
        case .toggleEDR: colorSettings.edr.isEnabled.toggle()
        case .cycleColorSpace:
            switch colorSettings.colorSpace {
            case .rec709: colorSettings.colorSpace = .sRGB
            case .sRGB: colorSettings.colorSpace = .displayP3
            case .displayP3: colorSettings.colorSpace = .rec709
            }
        case .toggleFullscreen:
            guard !fullScreenState.isTransitioning else { return }
            window.toggleFullScreen(nil)
        case .moveDividerLeft, .moveDividerRight:
            guard splitCompare.isEnabled else { return }
            setSplitCompare(.init(isEnabled: true, dividerPosition: splitCompare.dividerPosition +
                                  (command == .moveDividerLeft ? -0.01 : 0.01)))
        case .setDivider(let position):
            setSplitCompare(.init(isEnabled: splitCompare.isEnabled, dividerPosition: position))
        case .toggleColorRange, .toggleHUDProtection, .toggleAudioMute, .showSettings: break
        }
        onCommand?(command)
    }

    public func present(_ frame: CapturedFrame, telemetry: PipelineTelemetrySnapshot) async throws {
        try await present(frame: frame, telemetry: telemetry)
    }

    /// Standalone originals compare against themselves before scaling and tone mapping.
    /// Supply the raw lease for a generated frame; presentPair associates it automatically.
    public func present(frame: CapturedFrame, originalReference: CapturedFrame? = nil,
                        telemetry: PipelineTelemetrySnapshot) async throws {
        try present(frame, generated: [], originalReference: originalReference, telemetry: telemetry)
    }

    public func present(_ frame: CapturedFrame, generated: [CapturedFrame], originalReference: CapturedFrame? = nil,
                        telemetry: PipelineTelemetrySnapshot) throws {
        try pacer.enqueue(frame, generated: generated, originalReference: originalReference, telemetry: telemetry)
    }

    public func present(_ frame: CapturedFrame, midpoint: CapturedFrame?, originalReference: CapturedFrame? = nil,
                        telemetry: PipelineTelemetrySnapshot) throws {
        try present(frame, generated: midpoint.map { [$0] } ?? [], originalReference: originalReference, telemetry: telemetry)
    }

    public func captureSnapshot(to url: URL, sdrNits: Float = 400) async throws -> DisplaySnapshotResult {
        window.contentView?.layoutSubtreeIfNeeded()
        guard let state = pacer.snapshotState else { throw VaelisError.invalidFrame("No display frame for snapshot") }
        return try await DisplaySnapshot.write(state, context: context, to: url, sdrNits: sdrNits)
    }

    public func presentPair(midpoint: CapturedFrame, original: CapturedFrame, telemetry: PipelineTelemetrySnapshot) throws {
        try present(original, midpoint: midpoint, telemetry: telemetry)
    }

    private func update(_ snapshot: PipelineTelemetrySnapshot) {
        if latestTelemetry?.scalerPath != snapshot.scalerPath || latestTelemetry?.pixelFormat != snapshot.pixelFormat ||
            latestTelemetry?.colorRange != snapshot.colorRange || latestTelemetry?.flowBackend != snapshot.flowBackend {
            logger.info("\(snapshot.description, privacy: .public)")
        }
        if latestTelemetry == nil { viewport.setStatus(title: nil, detail: nil) }
        latestTelemetry = snapshot
        onTelemetry?(snapshot)
        let now = CACurrentMediaTime()
        guard now - lastHUDUpdate >= 0.25 else { return }
        lastHUDUpdate = now
        viewport.hudGraph.append(snapshot)
        guard viewport.showsHUD else { return }
        applyHUDText(snapshot)
    }

    private func applyHUDText(_ snapshot: PipelineTelemetrySnapshot) {
        viewport.hud.attributedStringValue = formatHUDHeader(snapshot)
        viewport.hudDetails.attributedStringValue = formatHUDDetails(snapshot)
    }

    private func formatHUDHeader(_ s: PipelineTelemetrySnapshot) -> NSAttributedString {
        let out = NSMutableAttributedString()
        let para = NSMutableParagraphStyle()
        para.lineSpacing = 3.5

        let titleFont = NSFont.monospacedDigitSystemFont(ofSize: 12.5, weight: .semibold)
        let bodyFont = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        let badgeFont = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .medium)
        let primary = NSColor.white
        let secondary = NSColor.white.withAlphaComponent(0.84)
        let mint = NSColor(calibratedRed: 0.35, green: 0.92, blue: 0.80, alpha: 1.0)
        let amber = NSColor(calibratedRed: 1.0, green: 0.78, blue: 0.32, alpha: 1.0)
        let red = NSColor(calibratedRed: 1.0, green: 0.42, blue: 0.36, alpha: 1.0)

        let load = s.budgetLoad
        let loadColor: NSColor = load >= 0.95 ? red : (load >= 0.72 ? amber : mint)
        let dotColor: NSColor
        if load >= 0.95 { dotColor = red }
        else if s.droppedFrames > 0 || load >= 0.72 { dotColor = amber }
        else { dotColor = .systemGreen }

        func append(_ text: String, font: NSFont, color: NSColor) {
            out.append(NSAttributedString(string: text, attributes: [
                .font: font, .foregroundColor: color, .paragraphStyle: para
            ]))
        }

        // Line 1: Real-time measured FPS transition + target & pressure %
        append("● ", font: titleFont, color: dotColor)
        let presentStr = String(format: "%.1f", s.presentationFPS)
        let srcStr = String(format: "%.1f", s.sourceContentFPS)
        switch s.flowBackend {
        case .passthrough:
            append(language.text("直通输出 \(presentStr) fps", "Passthrough \(presentStr) fps"), font: titleFont, color: primary)
        case .identitySynthetic:
            append(language.text("测试直通 \(presentStr) fps", "Identity \(presentStr) fps"), font: titleFont, color: primary)
        case .metal4ML, .coreMLANE, .aneHybrid:
            if s.interpolatedFPS >= 0.5 {
                append(language.text("实时 \(srcStr) → \(presentStr) fps", "Live \(srcStr) → \(presentStr) fps"), font: titleFont, color: primary)
            } else if s.captureFPS >= 1.0 {
                append(language.text("静态直通 \(presentStr) fps", "Static \(presentStr) fps"), font: titleFont, color: primary)
            } else {
                append(language.text("连接信号中…", "Waiting for signal…"), font: titleFont, color: secondary)
            }
        }
        let loadPct = Int((load * 100).rounded())
        append(language.text("   目标 \(s.targetFPS)Hz", "   Target \(s.targetFPS)Hz"), font: badgeFont, color: secondary)
        append(language.text(" · 压力 \(loadPct)%\n", " · Load \(loadPct)%\n"), font: badgeFont, color: loadColor)

        // Line 2: Explicit 4-metric real-time rates
        let capStr = String(format: "%.1f", s.captureFPS)
        let interpStr = String(format: "+%.1f", s.interpolatedFPS)
        append(language.text("采入 ", "In "), font: badgeFont, color: secondary)
        append(capStr, font: bodyFont, color: primary)
        append(language.text("  ·  有效源帧 ", "  ·  Src "), font: badgeFont, color: secondary)
        append(srcStr, font: bodyFont, color: amber)
        append(language.text("  ·  实补 ", "  ·  Gen "), font: badgeFont, color: secondary)
        append(interpStr, font: bodyFont, color: s.interpolatedFPS >= 0.5 ? mint : secondary)
        append(language.text("  ·  丢帧 ", "  ·  Drop "), font: badgeFont, color: secondary)
        append("\(s.droppedFrames)", font: bodyFont, color: s.droppedFrames == 0 ? primary : amber)
        return out
    }

    private func formatHUDDetails(_ s: PipelineTelemetrySnapshot) -> NSAttributedString {
        let out = NSMutableAttributedString()
        let para = NSMutableParagraphStyle()
        para.lineSpacing = 3.2

        let bodyFont = NSFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        let labelFont = NSFont.systemFont(ofSize: 10, weight: .medium)
        let secondary = NSColor.white.withAlphaComponent(0.84)
        let muted = NSColor.white.withAlphaComponent(0.58)
        let recColor = NSColor(calibratedRed: 0.42, green: 0.90, blue: 0.62, alpha: 0.92)

        func append(_ text: String, font: NSFont, color: NSColor) {
            out.append(NSAttributedString(string: text, attributes: [
                .font: font, .foregroundColor: color, .paragraphStyle: para
            ]))
        }

        // Line 3: Timing breakdown (compute stages + end-to-end + queue)
        append(language.text("耗时  ", "Time  "), font: labelFont, color: muted)
        if s.flowBackend == .passthrough {
            let fmt = language.text("缩放 %.1f ms · 端到端 %.1f ms · 队列 %d\n",
                                    "Scale %.1f ms · E2E %.1f ms · Q %d\n")
            append(String(format: fmt, s.timings.metalFXMs, s.timings.totalMs, s.queueDepth),
                   font: bodyFont, color: secondary)
        } else {
            let fmt = language.text("光流 %.1f · Warp %.1f · 缩放 %.1f · 端到端 %.1f ms · 队列 %d\n",
                                    "Flow %.1f · Warp %.1f · Scale %.1f · E2E %.1f ms · Q %d\n")
            append(String(format: fmt, s.timings.flowMs, s.timings.warpMs, s.timings.metalFXMs, s.timings.totalMs, s.queueDepth),
                   font: bodyFont, color: secondary)
        }

        // Line 4: Signal, cadence & scaling
        func resTag(_ w: Int, _ h: Int) -> String {
            switch (w, h) {
            case (5120, 2880): return "5K"
            case (3840, 2160): return "4K"
            case (2560, 1440): return "2.5K"
            case (1920, 1080): return "1080p"
            default: return "\(w)×\(h)"
            }
        }
        let inTag = resTag(s.width, s.height)
        let outTag = s.drawableWidth > 0 ? resTag(s.drawableWidth, s.drawableHeight) : "…"
        let rangeTag = s.colorRange == .videoRange ? "Limited" : "Full"
        var sourceParts = ["\(inTag) \(s.pixelFormat.rawValue)", rangeTag]
        if let tr = hudContext.transportLabel, !tr.isEmpty { sourceParts.append(tr) }
        let scalerTag = s.scalerPath.split(separator: "(").first.map(String.init) ?? s.scalerPath
        let cadenceTag: String
        switch s.detectedCadence {
        case .fps30In60: cadenceTag = "30in60"
        case .fps40In120: cadenceTag = "40in120"
        case .fps60Native: cadenceTag = language.text("60原生", "60 native")
        case .unknown: cadenceTag = s.flowBackend == .passthrough ? language.text("直通", "Pass") : language.text("侦测中", "Detecting")
        }
        append(language.text("信号  ", "Feed  "), font: labelFont, color: muted)
        append("\(hudContext.sourceName) · \(sourceParts.joined(separator: " ")) → \(outTag) \(scalerTag) · \(cadenceTag)\n",
               font: bodyFont, color: secondary)

        // Line 5: Engine, features & telemetry recording indicator
        let engineTag: String
        switch s.flowBackend {
        case .aneHybrid: engineTag = "ANE+Metal"
        case .metal4ML: engineTag = "Metal 4"
        case .coreMLANE(.cpuAndGPU): engineTag = "CoreML GPU"
        case .coreMLANE(.cpuAndNeuralEngine): engineTag = "CoreML ANE"
        case .coreMLANE(.all): engineTag = "CoreML All"
        case .identitySynthetic: engineTag = "Identity"
        case .passthrough: engineTag = language.text("无插帧", "Passthrough")
        }
        var badges = [engineTag]
        if s.flowBackend != .passthrough && s.flowBackend != .identitySynthetic {
            let ver = (s.modelVersion.contains("v426") || s.modelVersion.contains("4.26")) ? "RIFE v4.26" : s.modelVersion
            badges.append("\(ver) (\(s.flowScale.label)×)")
        }
        if let hudProt = hudContext.hudProtectionLabel, !hudProt.isEmpty { badges.append(hudProt) }
        if effectiveEDREnabled {
            badges.append(String(format: "EDR %.1f×", activeEDRHeadroom))
        } else if isEDRFallbackToSDR {
            badges.append(language.text("EDR→SDR (非XDR屏)", "EDR→SDR (SDR screen)"))
        } else {
            badges.append(colorSettings.colorSpace.label)
        }
        if let screenNotice = hudContext.screenNotice, !screenNotice.isEmpty { badges.append(screenNotice) }
        if splitCompare.isEnabled { badges.append(language.text("分屏", "Split")) }
        if let aud = hudContext.audioLabel, !aud.isEmpty { badges.append(aud) }
        append(language.text("引擎  ", "Mode  "), font: labelFont, color: muted)
        append(badges.joined(separator: " · "), font: labelFont, color: muted)
        if hudContext.isRecordingLog {
            append(language.text(" · 日志●", " · Log●"), font: labelFont, color: recColor)
        }
        return out
    }
}

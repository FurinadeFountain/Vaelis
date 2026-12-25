import AppKit
import QuartzCore
import VaelisCore

@MainActor
final class MetalViewport: NSView {
    let metal = CAMetalLayer()
    let hud = NSTextField(wrappingLabelWithString: "")
    let hudGraph = HUDTelemetryGraphView()
    let hudDetails = NSTextField(wrappingLabelWithString: "")
    private let plate = NSVisualEffectView()
    private let calibrationBanner = NSVisualEffectView()
    private let calibrationLabel = NSTextField(wrappingLabelWithString: "")
    private let statusCard = NSVisualEffectView()
    private let statusIcon = NSImageView()
    private let statusTitle = NSTextField(labelWithString: "")
    private let statusDetail = NSTextField(wrappingLabelWithString: "")
    private let retryButton = NSButton()
    private let openSettingsButton = NSButton()

    private let maskOverlay = HUDMaskOverlay()
    var onHUDMasksChanged: (([HUDMaskRect]) -> Void)?
    var hudMaskRects: [HUDMaskRect] {
        get { maskOverlay.masks }
        set { maskOverlay.masks = Array(newValue.prefix(8)) }
    }
    var isEditingHUDMasks = false {
        didSet {
            maskOverlay.cancelGesture()
            maskOverlay.isHidden = !isEditingHUDMasks
            setControl(.toggleHUDMaskEditor, active: isEditingHUDMasks)
            window?.invalidateCursorRects(for: self)
            if isEditingHUDMasks {
                draggingDivider = false
                window?.isMovableByWindowBackground = true
                window?.makeFirstResponder(self)
            }
            touchControls()
        }
    }

    nonisolated static func normalizedRect(from viewRect: CGRect, in bounds: CGRect) -> HUDMaskRect {
        guard !bounds.isEmpty, !viewRect.isNull else { return .init(x: 0, y: 0, width: 0, height: 0) }
        return .init(x: Float((viewRect.minX - bounds.minX) / bounds.width),
                     y: Float((bounds.maxY - viewRect.maxY) / bounds.height),
                     width: Float(viewRect.width / bounds.width), height: Float(viewRect.height / bounds.height))
    }

    nonisolated static func viewRect(from mask: HUDMaskRect, in bounds: CGRect) -> CGRect {
        CGRect(x: bounds.minX + CGFloat(mask.x) * bounds.width,
               y: bounds.maxY - CGFloat(mask.y + mask.height) * bounds.height,
               width: CGFloat(mask.width) * bounds.width, height: CGFloat(mask.height) * bounds.height)
    }

    var language: AppLanguage = .system {
        didSet {
            guard language != oldValue else { return }
            hudGraph.language = language
            applyLocalizedChrome()
        }
    }
    var command: ((DisplayCommand) -> Void)?
    var onRetry: (() -> Void)?
    var moveDivider: ((Float) -> Void)?
    var split = SplitCompareState() {
        didSet {
            for badge in badges { badge.isHidden = !split.isEnabled }
            setControl(.toggleSplitCompare, active: split.isEnabled)
            window?.invalidateCursorRects(for: self)
        }
    }
    var aspectRatio: CGSize? {
        didSet { if aspectRatio != oldValue { updateSurface() } }
    }
    var scaleMode: DisplayScaleMode = .fit {
        didSet { if scaleMode != oldValue { updateSurface() } }
    }
    private let pill = NSVisualEffectView()
    private var buttonCommands: [NSButton: DisplayCommand] = [:]
    private var badges: [NSTextField] = []
    private var hideTask: Task<Void, Never>?
    private var hideDeadline = ContinuousClock.now
    private var tracking: NSTrackingArea?
    private var draggingDivider = false
    private var controlsShown = false
    private var isFullScreen = false
    private var isFullScreenTransitioning = false

    init(size: CGSize, context: Metal4Context, aspectRatio: CGSize? = nil) {
        self.aspectRatio = aspectRatio
        super.init(frame: CGRect(origin: .zero, size: size))
        wantsLayer = true
        layer?.backgroundColor = NSColor.black.cgColor
        layer?.masksToBounds = true
        metal.device = context.device
        metal.pixelFormat = .bgra8Unorm
        metal.framebufferOnly = false
        metal.colorspace = CGColorSpace(name: CGColorSpace.itur_709)
        metal.displaySyncEnabled = true
        layer?.addSublayer(metal)

        plate.material = .hudWindow
        plate.blendingMode = .withinWindow
        plate.state = .active
        plate.wantsLayer = true
        plate.layer?.zPosition = 2
        plate.layer?.cornerRadius = 12
        plate.layer?.masksToBounds = true
        plate.layer?.borderWidth = 0.5
        plate.layer?.borderColor = NSColor.white.withAlphaComponent(0.18).cgColor
        addSubview(plate)

        hud.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .regular)
        hud.textColor = .white
        hud.maximumNumberOfLines = 0
        hudDetails.font = .monospacedDigitSystemFont(ofSize: 10.5, weight: .regular)
        hudDetails.textColor = .white
        hudDetails.maximumNumberOfLines = 0

        let hudStack = NSStackView(views: [hud, hudGraph, hudDetails])
        hudStack.orientation = .vertical
        hudStack.alignment = .leading
        hudStack.spacing = 7
        hudStack.translatesAutoresizingMaskIntoConstraints = false
        hudGraph.translatesAutoresizingMaskIntoConstraints = false
        plate.translatesAutoresizingMaskIntoConstraints = false
        plate.addSubview(hudStack)
        let preferredPlateWidth = plate.widthAnchor.constraint(greaterThanOrEqualToConstant: 388)
        preferredPlateWidth.priority = .defaultLow
        NSLayoutConstraint.activate([
            plate.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -14),
            plate.topAnchor.constraint(equalTo: safeAreaLayoutGuide.topAnchor, constant: 14),
            plate.leadingAnchor.constraint(greaterThanOrEqualTo: leadingAnchor, constant: 14),
            plate.widthAnchor.constraint(lessThanOrEqualTo: widthAnchor, constant: -28),
            preferredPlateWidth,
            hudStack.leadingAnchor.constraint(equalTo: plate.leadingAnchor, constant: 12),
            hudStack.trailingAnchor.constraint(equalTo: plate.trailingAnchor, constant: -12),
            hudStack.topAnchor.constraint(equalTo: plate.topAnchor, constant: 10),
            hudStack.bottomAnchor.constraint(equalTo: plate.bottomAnchor, constant: -10),
            hudGraph.widthAnchor.constraint(equalTo: hudStack.widthAnchor),
            hudGraph.heightAnchor.constraint(equalToConstant: 64),
        ])
        installStatusCard()
        installCalibrationBanner()
        maskOverlay.isHidden = true
        maskOverlay.wantsLayer = true
        maskOverlay.layer?.zPosition = 4
        maskOverlay.frame = bounds
        maskOverlay.commit = { [weak self] updated in
            self?.hudMaskRects = updated
            self?.onHUDMasksChanged?(updated)
        }
        addSubview(maskOverlay)
        installControls()
        applyLocalizedChrome()
    }

    required init?(coder: NSCoder) { nil }
    override var acceptsFirstResponder: Bool { true }
    var showsHUD: Bool {
        get { !plate.isHidden }
        set {
            plate.isHidden = !newValue
            setControl(.toggleHUD, active: newValue)
        }
    }

    override func keyDown(with event: NSEvent) {
        if !handleShortcutKey(event) { super.keyDown(with: event) }
    }

    @discardableResult
    func handleShortcutKey(_ event: NSEvent) -> Bool {
        guard event.modifierFlags.intersection([.control, .option, .command]).isEmpty else { return false }
        if isEditingHUDMasks {
            switch event.keyCode {
            case 53: command?(.toggleHUDMaskEditor); return true
            case 51, 117: maskOverlay.removeSelection(); return true
            default: break
            }
        } else if event.keyCode == 53, isFullScreen || window?.styleMask.contains(.fullScreen) == true {
            if !event.isARepeat { command?(.toggleFullscreen) }
            return true
        }
        guard let key = event.charactersIgnoringModifiers?.lowercased() else { return false }
        let action: DisplayCommand
        switch key {
        case "h": action = .toggleHUD
        case "/": action = .toggleSplitCompare
        case "e": action = .toggleEDR
        case "c": action = .cycleColorSpace
        case "f": action = .toggleFullscreen
        case "r": action = .toggleColorRange
        case "m": action = .toggleHUDProtection
        case "a": action = .toggleAudioMute
        case ",": action = .showSettings
        case "[": action = .moveDividerLeft
        case "]": action = .moveDividerRight
        default: return false
        }
        if !event.isARepeat || action == .moveDividerLeft || action == .moveDividerRight { command?(action) }
        return true
    }

    func configure(color: DisplayColorSettings, requestedEDR: Bool? = nil) {
        let targetFormat = color.pixelFormat
        let targetEDR = color.edr.isEnabled
        let targetSpace = CGColorSpace(name: targetEDR ? CGColorSpace.extendedLinearDisplayP3 : color.colorSpace.cgName)
        if metal.pixelFormat != targetFormat || metal.wantsExtendedDynamicRangeContent != targetEDR ||
           metal.colorspace?.name != targetSpace?.name {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            metal.pixelFormat = targetFormat
            metal.wantsExtendedDynamicRangeContent = targetEDR
            metal.colorspace = targetSpace
            CATransaction.commit()
        }
        setControl(.toggleEDR, active: requestedEDR ?? targetEDR)
    }

    func setCalibrationBanner(visible: Bool) {
        calibrationBanner.isHidden = !visible
    }

    private func installCalibrationBanner() {
        calibrationBanner.material = .hudWindow
        calibrationBanner.blendingMode = .withinWindow
        calibrationBanner.state = .active
        calibrationBanner.wantsLayer = true
        calibrationBanner.layer?.cornerRadius = 10
        calibrationBanner.layer?.masksToBounds = true
        calibrationBanner.layer?.borderWidth = 0.5
        calibrationBanner.layer?.borderColor = NSColor.white.withAlphaComponent(0.18).cgColor
        calibrationBanner.layer?.zPosition = 3
        calibrationBanner.translatesAutoresizingMaskIntoConstraints = false

        calibrationLabel.font = .systemFont(ofSize: 11, weight: .medium)
        calibrationLabel.textColor = .white
        calibrationLabel.alignment = .center
        calibrationLabel.maximumNumberOfLines = 2
        calibrationLabel.translatesAutoresizingMaskIntoConstraints = false

        addSubview(calibrationBanner)
        calibrationBanner.addSubview(calibrationLabel)
        NSLayoutConstraint.activate([
            calibrationBanner.centerXAnchor.constraint(equalTo: centerXAnchor),
            calibrationBanner.topAnchor.constraint(equalTo: safeAreaLayoutGuide.topAnchor, constant: 10),
            calibrationBanner.widthAnchor.constraint(lessThanOrEqualTo: widthAnchor, constant: -40),
            calibrationLabel.leadingAnchor.constraint(equalTo: calibrationBanner.leadingAnchor, constant: 14),
            calibrationLabel.trailingAnchor.constraint(equalTo: calibrationBanner.trailingAnchor, constant: -14),
            calibrationLabel.topAnchor.constraint(equalTo: calibrationBanner.topAnchor, constant: 6),
            calibrationLabel.bottomAnchor.constraint(equalTo: calibrationBanner.bottomAnchor, constant: -6),
        ])
        calibrationBanner.isHidden = true
    }

    func applyLocalizedChrome() {
        maskOverlay.instruction = language.text("拖拽画框保护 HUD · 点击选中按 Delete 删除 · Esc 退出",
                                                "Drag to draw HUD masks · Delete to remove · Esc to exit")
        retryButton.title = language.text("重试连接", "Retry")
        openSettingsButton.title = language.text("打开设置", "Settings")
        calibrationLabel.stringValue = language.text(
            "XDR 校准图卡 · 顶行：左 1.0× SDR 参考白 vs 右 72%–100% 高光菱形（保持 96%/100% 菱形仍可辨）\n中行：0–70% 暗部中灰锚点 · 下行：霓虹原色 + 肤色/中性灰安全区（勿过饱和） · 底行：蓝天渐变",
            "XDR Calibration Chart · Row 1: SDR 1.0× white vs 72%–100% highlight diamonds (keep 96%/100% visible)\nRow 2: 0–70% shadow/midtone anchor · Row 3: neon primaries + skin/neutral anchor · Row 4: sky gradient"
        )
        for (button, cmd) in buttonCommands {
            let text: String?
            switch cmd {
            case .toggleHUD: text = language.text("性能监控 HUD (H)", "Telemetry HUD (H)")
            case .toggleSplitCompare: text = language.text("分屏对比 (/)", "Split compare (/)")
            case .toggleEDR: text = language.text("EDR 自动 HDR (E)", EDRSettings.label + " (E)")
            case .toggleAudioMute: text = language.text("静音切换 (A)", "Toggle audio mute (A)")
            case .toggleHUDMaskEditor: text = language.text("编辑 HUD 保护区域", "Edit HUD masks")
            case .captureSnapshot: text = language.text("保存画面快照", "Save snapshot")
            case .showSettings: text = language.text("设置 (⌘,)", "Settings (⌘,)")
            default: text = nil
            }
            if let text {
                button.toolTip = text
                button.setAccessibilityLabel(text)
            }
        }
    }

    func setControl(_ command: DisplayCommand, active: Bool) {
        guard let button = buttonCommands.first(where: { $0.value == command })?.key else { return }
        button.contentTintColor = active ? .controlAccentColor : .white
        button.setAccessibilityValue(active ? "On" : "Off")
        if command == .toggleAudioMute {
            button.image = NSImage(systemSymbolName: active ? "speaker.slash" : "speaker.wave.2",
                                   accessibilityDescription: active ? "Unmute audio" : "Mute audio")
        }
    }

    private func installControls() {
        let items: [(String, String, DisplayCommand)] = [
            ("gauge.with.dots.needle.67percent", "Telemetry HUD (H)", .toggleHUD),
            ("rectangle.split.2x1", "Split compare (/)", .toggleSplitCompare),
            ("sun.max", EDRSettings.label + " (E)", .toggleEDR),
            ("speaker.wave.2", "Toggle audio mute (A)", .toggleAudioMute),
            ("rectangle.dashed", "Edit HUD masks", .toggleHUDMaskEditor),
            ("camera", "Save snapshot", .captureSnapshot),
            ("gearshape", "Settings (⌘,)", .showSettings),
        ]
        let stack = NSStackView()
        stack.orientation = .horizontal
        stack.spacing = 2
        for item in items {
            let button = NSButton()
            button.title = ""
            button.image = NSImage(systemSymbolName: item.0, accessibilityDescription: item.1)
            button.toolTip = item.1
            button.setAccessibilityLabel(item.1)
            button.bezelStyle = .accessoryBarAction
            button.isBordered = false
            button.contentTintColor = .white
            buttonCommands[button] = item.2
            button.target = self
            button.action = #selector(pressControl(_:))
            button.widthAnchor.constraint(equalToConstant: 32).isActive = true
            stack.addArrangedSubview(button)
        }
        pill.identifier = NSUserInterfaceItemIdentifier("VaelisControlPill")
        pill.material = .hudWindow
        pill.blendingMode = .withinWindow
        pill.state = .active
        pill.wantsLayer = true
        pill.layer?.cornerRadius = 16
        pill.layer?.masksToBounds = true
        pill.layer?.zPosition = 5
        pill.translatesAutoresizingMaskIntoConstraints = false
        stack.translatesAutoresizingMaskIntoConstraints = false
        addSubview(pill)
        pill.addSubview(stack)
        NSLayoutConstraint.activate([
            pill.centerXAnchor.constraint(equalTo: centerXAnchor),
            pill.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -16),
            stack.leadingAnchor.constraint(equalTo: pill.leadingAnchor, constant: 9),
            stack.trailingAnchor.constraint(equalTo: pill.trailingAnchor, constant: -9),
            stack.topAnchor.constraint(equalTo: pill.topAnchor, constant: 6),
            stack.bottomAnchor.constraint(equalTo: pill.bottomAnchor, constant: -6),
        ])
        pill.isHidden = true
        pill.alphaValue = 0
        for title in ["RAW", "VAELIS"] {
            let badge = NSTextField(labelWithString: title)
            badge.font = .monospacedSystemFont(ofSize: 10, weight: .semibold)
            badge.textColor = .white
            badge.alignment = .center
            badge.wantsLayer = true
            badge.layer?.cornerRadius = 4
            badge.layer?.zPosition = 1
            badge.layer?.backgroundColor = NSColor.black.withAlphaComponent(0.62).cgColor
            badge.translatesAutoresizingMaskIntoConstraints = false
            addSubview(badge)
            let side = title == "RAW" ? badge.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12)
                                      : badge.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12)
            NSLayoutConstraint.activate([side, badge.widthAnchor.constraint(equalToConstant: title == "RAW" ? 34 : 54),
                                         badge.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12)])
            badge.isHidden = true
            badges.append(badge)
        }
    }

    func setStatus(title: String?, detail: String?) {
        guard let title, !title.isEmpty else {
            if !statusCard.isHidden { touchControls() }
            statusCard.isHidden = true
            return
        }
        restoreCursor()
        statusTitle.stringValue = title
        statusDetail.stringValue = detail ?? ""
        statusDetail.isHidden = (detail ?? "").isEmpty
        statusCard.isHidden = false
    }

    private func installStatusCard() {
        statusCard.material = .hudWindow
        statusCard.blendingMode = .withinWindow
        statusCard.state = .active
        statusCard.wantsLayer = true
        statusCard.layer?.cornerRadius = 16
        statusCard.layer?.masksToBounds = true
        statusCard.layer?.borderWidth = 0.5
        statusCard.layer?.borderColor = NSColor.white.withAlphaComponent(0.16).cgColor
        statusCard.layer?.zPosition = 3
        statusCard.translatesAutoresizingMaskIntoConstraints = false

        statusIcon.image = NSImage(systemSymbolName: "tv.and.mediabox", accessibilityDescription: "Capture Status")
        statusIcon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 30, weight: .light)
        statusIcon.contentTintColor = NSColor.white.withAlphaComponent(0.82)

        statusTitle.font = .systemFont(ofSize: 16, weight: .semibold)
        statusTitle.textColor = .white
        statusTitle.alignment = .center

        statusDetail.font = .systemFont(ofSize: 12.5, weight: .regular)
        statusDetail.textColor = NSColor.white.withAlphaComponent(0.75)
        statusDetail.alignment = .center
        statusDetail.maximumNumberOfLines = 4

        retryButton.title = "重试连接"
        retryButton.bezelStyle = .rounded
        retryButton.keyEquivalent = "\r"
        retryButton.target = self
        retryButton.action = #selector(pressRetry)

        openSettingsButton.title = "打开设置"
        openSettingsButton.bezelStyle = .rounded
        openSettingsButton.target = self
        openSettingsButton.action = #selector(pressOpenSettings)

        let buttons = NSStackView(views: [retryButton, openSettingsButton])
        buttons.orientation = .horizontal
        buttons.spacing = 10

        let stack = NSStackView(views: [statusIcon, statusTitle, statusDetail, buttons])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 10
        stack.translatesAutoresizingMaskIntoConstraints = false

        addSubview(statusCard)
        statusCard.addSubview(stack)
        NSLayoutConstraint.activate([
            statusCard.centerXAnchor.constraint(equalTo: centerXAnchor),
            statusCard.centerYAnchor.constraint(equalTo: centerYAnchor),
            statusCard.widthAnchor.constraint(lessThanOrEqualToConstant: 420),
            statusCard.widthAnchor.constraint(greaterThanOrEqualToConstant: 300),
            stack.leadingAnchor.constraint(equalTo: statusCard.leadingAnchor, constant: 24),
            stack.trailingAnchor.constraint(equalTo: statusCard.trailingAnchor, constant: -24),
            stack.topAnchor.constraint(equalTo: statusCard.topAnchor, constant: 22),
            stack.bottomAnchor.constraint(equalTo: statusCard.bottomAnchor, constant: -20),
        ])
        statusCard.isHidden = true
    }

    @objc private func pressRetry() { onRetry?() }
    @objc private func pressOpenSettings() { command?(.showSettings) }

    @objc private func pressControl(_ sender: NSButton) {
        guard let action = buttonCommands[sender] else { return }
        command?(action)
        window?.makeFirstResponder(self)
        touchControls()
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let tracking { removeTrackingArea(tracking) }
        let area = NSTrackingArea(rect: .zero, options: [.inVisibleRect, .activeAlways, .mouseMoved, .mouseEnteredAndExited],
                                  owner: self, userInfo: nil)
        addTrackingArea(area)
        tracking = area
    }

    private var contentFrame: CGRect {
        metal.frame.isEmpty ? bounds : metal.frame
    }
    private var dividerX: CGFloat { contentFrame.minX + contentFrame.width * CGFloat(split.dividerPosition) }
    override func resetCursorRects() {
        super.resetCursorRects()
        if split.isEnabled && !isEditingHUDMasks {
            addCursorRect(CGRect(x: dividerX - 8, y: contentFrame.minY, width: 16, height: contentFrame.height), cursor: .resizeLeftRight)
        }
    }
    override var mouseDownCanMoveWindow: Bool { false }

    func cancelInteractiveGestures() {
        draggingDivider = false
        window?.isMovableByWindowBackground = true
    }

    func setFullScreenState(active: Bool, transitioning: Bool) {
        isFullScreen = active
        isFullScreenTransitioning = transitioning
        cancelInteractiveGestures()
        restoreCursor()
        if transitioning {
            hideTask?.cancel()
            hideTask = nil
        }
        // Never leave standard window buttons hidden or disabled across fullscreen transitions.
        restoreStandardWindowButtonsImmediately()
        if !active && !transitioning {
            controlsShown = false
            touchControls()
        }
    }

    func isPointInTitlebarButtonArea(_ locationInWindow: CGPoint) -> Bool {
        guard let window else { return false }
        var union = CGRect.null
        for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            guard let button = window.standardWindowButton(type) else { continue }
            let rect = button.convert(button.bounds, to: nil)
            union = union.union(rect)
        }
        guard !union.isNull else { return false }
        return union.insetBy(dx: -8, dy: -8).contains(locationInWindow)
    }

    func shouldPerformWindowDrag(for event: NSEvent) -> Bool {
        guard !isFullScreen, !isFullScreenTransitioning,
              window?.styleMask.contains(.fullScreen) == false,
              event.type == .leftMouseDown,
              event.clickCount == 1,
              !isPointInTitlebarButtonArea(event.locationInWindow) else { return false }
        return true
    }

    override func mouseDown(with event: NSEvent) {
        touchControls()
        window?.makeFirstResponder(self)
        if split.isEnabled && abs(convert(event.locationInWindow, from: nil).x - dividerX) <= 10 {
            draggingDivider = true
            window?.isMovableByWindowBackground = false
        } else if shouldPerformWindowDrag(for: event) {
            window?.performDrag(with: event)
        }
    }
    override func mouseDragged(with event: NSEvent) {
        let frame = contentFrame
        if draggingDivider && frame.width > 0 {
            moveDivider?(Float((convert(event.locationInWindow, from: nil).x - frame.minX) / frame.width))
        }
        touchControls()
    }
    override func mouseUp(with event: NSEvent) {
        cancelInteractiveGestures()
        touchControls()
    }
    override func mouseExited(with event: NSEvent) { restoreCursor() }
    override func mouseEntered(with event: NSEvent) { touchControls() }
    override func mouseMoved(with event: NSEvent) { touchControls() }

    func touchControls() {
        restoreCursor()
        setControlsShown(true)
        hideDeadline = .now + .seconds(2)
        guard hideTask == nil else { return }
        hideTask = Task { [weak self] in
            while let deadline = self?.hideDeadline, deadline > .now {
                do { try await Task.sleep(until: deadline, clock: .continuous) } catch { return }
            }
            self?.controlsIdle()
            self?.hideTask = nil
        }
    }

    private var hidCursor = false
    @objc private func restoreCursor() {
        guard hidCursor else { return }
        NSCursor.setHiddenUntilMouseMoves(false)
        hidCursor = false
    }

    func controlsIdle() {
        if let window, window.isKeyWindow {
            let mouseInWindow = window.mouseLocationOutsideOfEventStream
            let mouse = convert(mouseInWindow, from: nil)
            if !pill.isHidden && pill.frame.contains(mouse) { return }
            if managesStandardWindowButtons && isPointInTitlebarButtonArea(mouseInWindow) { return }
            if statusCard.isHidden && !draggingDivider && !isEditingHUDMasks && bounds.contains(mouse) {
                NSCursor.setHiddenUntilMouseMoves(true)
                hidCursor = true
            }
        }
        setControlsShown(false)
    }

    override func viewWillMove(toWindow newWindow: NSWindow?) {
        restoreCursor()
        cancelInteractiveGestures()
        let center = NotificationCenter.default
        if let window {
            center.removeObserver(self, name: NSWindow.didResignKeyNotification, object: window)
            center.removeObserver(self, name: NSWindow.didBecomeKeyNotification, object: window)
        }
        if let newWindow {
            center.addObserver(self, selector: #selector(resignedKey(_:)), name: NSWindow.didResignKeyNotification, object: newWindow)
            center.addObserver(self, selector: #selector(becameKey(_:)), name: NSWindow.didBecomeKeyNotification, object: newWindow)
        }
        super.viewWillMove(toWindow: newWindow)
    }

    @objc private func resignedKey(_ notification: Notification) {
        restoreCursor()
        cancelInteractiveGestures()
        // Keep traffic-light buttons visible & enabled whenever the window is unfocused.
        restoreStandardWindowButtonsImmediately()
    }

    @objc private func becameKey(_ notification: Notification) {
        if !isFullScreen && !isFullScreenTransitioning {
            touchControls()
        }
    }

    private var managesStandardWindowButtons: Bool {
        guard !isFullScreen, !isFullScreenTransitioning,
              let window, !window.styleMask.contains(.fullScreen) else { return false }
        return true
    }

    private func restoreStandardWindowButtonsImmediately() {
        guard let window else { return }
        for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            window.standardWindowButton(type)?.alphaValue = 1
        }
    }

    private func setControlsShown(_ visible: Bool) {
        let shouldHideWindowButtons = !visible && managesStandardWindowButtons && (window?.isKeyWindow == true)
        if !shouldHideWindowButtons && (!visible || !managesStandardWindowButtons) {
            restoreStandardWindowButtonsImmediately()
        }
        guard controlsShown != visible else {
            if visible && managesStandardWindowButtons {
                for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
                    if let button = window?.standardWindowButton(type), button.alphaValue == 0 {
                        button.alphaValue = 1
                    }
                }
            }
            return
        }
        controlsShown = visible
        if visible {
            pill.isHidden = false
            // Raise traffic-light buttons above zero synchronously so macOS immediately
            // restores isEnabled before the fade-in animation completes.
            if managesStandardWindowButtons {
                for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
                    if let button = window?.standardWindowButton(type), button.alphaValue == 0 {
                        button.alphaValue = 0.01
                    }
                }
            }
        }
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.18
            pill.animator().alphaValue = visible ? 1 : 0
            if managesStandardWindowButtons {
                let targetAlpha: CGFloat = shouldHideWindowButtons ? 0 : 1
                for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
                    window?.standardWindowButton(type)?.animator().alphaValue = targetAlpha
                }
            }
        } completionHandler: { [weak self] in
            Task { @MainActor in
                guard let self, !self.controlsShown else { return }
                self.pill.isHidden = true
            }
        }
    }

    override func layout() { super.layout(); updateSurface() }
    override func viewDidMoveToWindow() { super.viewDidMoveToWindow(); updateSurface() }
    override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); updateSurface() }

    func updateSurface() {
        guard let scale = window?.backingScaleFactor, !bounds.isEmpty else { return }
        let content = DisplayScreenProfile.fittedContentRect(in: bounds, aspectRatio: aspectRatio, mode: scaleMode)
        let size = DrawableSizing.pixels(bounds: content.size, backingScaleFactor: scale)
        guard metal.frame != content || metal.contentsScale != scale || metal.drawableSize != size ||
              maskOverlay.frame != content else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        metal.frame = content
        metal.contentsScale = scale
        metal.drawableSize = size
        maskOverlay.frame = content
        CATransaction.commit()
        window?.invalidateCursorRects(for: self)
    }
}


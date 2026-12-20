import AppKit
import SwiftUI
import VaelisCapture
import VaelisCore
import VaelisDisplay
import VaelisFlow

@MainActor
struct VaelisSettingsView: View {
    @ObservedObject var app: LiveApp
    @State private var draft: Options
    @State private var profileName = ""
    @State private var presetSelected = false

    init(app: LiveApp) {
        self.app = app
        _draft = State(initialValue: app.options)
    }

    private var lang: AppLanguage { app.options.controls.language }

    private func live<T>(_ key: WritableKeyPath<Options, T>, then: @escaping () -> Void) -> Binding<T> {
        Binding(get: { app.options[keyPath: key] }, set: {
            app.options[keyPath: key] = $0
            then()
            app.save()
        })
    }

    private func flowSize(_ scale: FlowScale) -> String {
        guard let shape = try? scale.shape(width: draft.width, height: draft.height) else { return "—" }
        return "\(shape.contentWidth)×\(shape.contentHeight)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if !app.banner.isEmpty {
                Text(app.banner).foregroundStyle(.primary).padding().textSelection(.enabled)
                Divider()
            }
            TabView {
                capture.tabItem { Label(lang.text("采集", "Capture"), systemImage: "video") }
                video.tabItem { Label(lang.text("画面", "Video"), systemImage: "display") }
                sound.tabItem { Label(lang.text("音频", "Audio"), systemImage: "speaker.wave.2") }
                general.tabItem { Label(lang.text("通用", "General"), systemImage: "gearshape") }
            }
        }
        .onChange(of: app.profileRevision) { _, _ in draft = app.options; presetSelected = false }
        .frame(minWidth: 530, minHeight: 485)
    }

    private var capabilities: CaptureCapabilityFilter {
        let device = draft.mode == "uvc" ? CaptureCapabilityFilter.selectedDevice(draft.device, in: app.cameras) : nil
        return CaptureCapabilityFilter(device: device, draft: draft)
    }

    private func reconcile(_ devices: [UVCCaptureDevice]) {
        CaptureCapabilityFilter.reconcile(&draft, device: CaptureCapabilityFilter.selectedDevice(draft.device, in: devices))
        if draft.backend == .aneHybrid && !draft.is4K { draft.backend = .gpu }
        if draft.backend == .aneHybrid && draft.scale == .quarter { draft.scale = .threeEighths }
        if draft.backend != .aneHybrid && draft.scale == .threeEighths { draft.scale = .third }
        if !selectableScales.contains(draft.scale) { draft.scale = .quarter }
    }

    private var selectableScales: [FlowScale] {
        if draft.backend == .aneHybrid { return [.third, .threeEighths, .half] }
        // Always show the production profiles, plus matching optional exports.
        return [.quarter, .third, .half].filter { scale in
            if scale == .quarter || (draft.is4K && draft.backend.units != nil) { return true }
            var option = draft
            option.scale = scale
            if scale != draft.scale { option.model = nil }
            return FileManager.default.fileExists(atPath: option.modelPath)
        }
    }

    private func scaleLabel(_ scale: FlowScale) -> String {
        let detail: String = switch scale {
        case .quarter: lang.text("超低延迟", "Lowest latency")
        case .third: lang.text("超稳轻载", "Light load")
        case .threeEighths: lang.text("4K60→120 高清推荐", "4K60→120 quality")
        case .half: lang.text("4K30 最高画质", "Highest quality for 4K30")
        }
        let label = scale == .half ? "0.50" : scale.label
        return "\(label)× (\(flowSize(scale)) · \(detail))"
    }

    private func captureBinding<T>(_ key: WritableKeyPath<Options, T>) -> Binding<T> {
        Binding(get: { draft[keyPath: key] }, set: { value in
            draft[keyPath: key] = value
            reconcile(app.cameras)
        })
    }

    private func resolutionPicker(_ capabilities: CaptureCapabilityFilter) -> some View {
        Picker(lang.text("原生采集分辨率", "Native resolution"), selection: captureBinding(\.captureResolution)) {
            ForEach(capabilities.supportedResolutions, id: \.self) { Text($0.label).tag($0) }
        }
    }

    @ViewBuilder
    private func uvcPickers(_ capabilities: CaptureCapabilityFilter) -> some View {
        let transports = capabilities.supportedTransports(width: draft.width, height: draft.height)
        let formats = capabilities.supportedPixelFormats(width: draft.width, height: draft.height, transport: draft.transport)
        let rates = capabilities.supportedRates(width: draft.width, height: draft.height, transport: draft.transport, pixelFormat: draft.format)
        if capabilities.supportedResolutions.isEmpty {
            Text(lang.text("此设备未报告兼容的 420v 或 yuvs 采集格式。", "This device advertises no compatible 420v or yuvs capture formats."))
        } else {
            resolutionPicker(capabilities)
            Picker(lang.text("USB 传输模式", "USB transport"), selection: captureBinding(\.transport)) {
                ForEach(transports, id: \.self) { transport in
                    Text(transport == .raw ? lang.text("Raw 原始无损", "Raw (uncompressed)") : "Motion JPEG / dmb1").tag(transport)
                }
            }
            Picker(lang.text("像素格式", "Pixel format"), selection: captureBinding(\.format)) {
                ForEach(formats, id: \.self) { format in
                    Text(format == .nv12VideoRange420v ? "420v (4:2:0)" : "yuvs (4:2:2)").tag(format)
                }
            }
            Picker(lang.text("采集帧率", "Capture rate"), selection: $draft.fps) {
                ForEach(rates, id: \.self) { Text("\($0, specifier: "%g") Hz").tag($0) }
            }
            if let card = capabilities.device {
                let hz = rates.map { String(format: "%g", $0) }.joined(separator: " / ")
                Text("\(card.name) — \(draft.captureResolution.label), \(draft.transport.label), \(draft.format.rawValue): \(hz) Hz")
                    .font(.caption).foregroundStyle(.secondary)
                if draft.width == 3840, draft.height == 2160, draft.transport == .raw, draft.format == .nv12VideoRange420v,
                   CaptureCapabilityFilter.selectedDevice("GC553G2", in: [card]) != nil {
                    Text(lang.text("该卡 4K Raw 实测约 38 FPS；满帧 4K60 可手动选择 MJPEG。",
                                   "Measured 4K raw throughput is about 38 FPS. Select MJPEG for full 4K60."))
                        .font(.caption).foregroundStyle(.secondary)
                }
            } else {
                Text(lang.text("未检测到采集卡，当前显示通用选项", "Capture card not detected; showing generic options."))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var capture: some View {
        Form {
            Section {
                Picker(lang.text("硬件档位预设", "Hardware preset"), selection: Binding(get: { draft.preset }, set: {
                    draft.selectPreset($0)
                    presetSelected = true
                    reconcile(app.cameras)
                })) {
                    ForEach(HardwareTierPreset.allCases, id: \.self) { Text($0.title(in: lang)).tag($0) }
                }
                Picker(lang.text("视频源", "Source"), selection: captureBinding(\.mode)) {
                    Text(lang.text("USB 采集卡 (UVC)", "USB capture (UVC)")).tag("uvc")
                    Text(lang.text("合成测试画面", "Synthetic test pattern")).tag("synthetic")
                }
                if draft.mode == "uvc" {
                    Picker(lang.text("采集设备", "Device"), selection: captureBinding(\.device)) {
                        Text(lang.text("GC553G2（自动匹配）", "GC553G2 (automatic)")).tag("GC553G2")
                        if draft.device != "GC553G2", !app.cameras.contains(where: { $0.uniqueID == draft.device }) {
                            Text(draft.device).tag(draft.device)
                        }
                        ForEach(app.cameras, id: \.uniqueID) { Text($0.name).tag($0.uniqueID) }
                    }
                    uvcPickers(capabilities)
                    Picker(lang.text("管线色彩精度", "Pipeline precision"), selection: $draft.controls.precision) {
                        ForEach(CapturePrecision.allCases, id: \.self) { Text($0.title(in: lang)).tag($0) }
                    }
                } else {
                    resolutionPicker(capabilities)
                    Picker(lang.text("测试信号节奏", "Synthetic cadence"), selection: $draft.cadence) {
                        Text(lang.text("30 帧封装于 60 Hz", "30 in 60 Hz")).tag(CadenceMode.fps30In60)
                        Text(lang.text("原生 60 帧/秒", "60 unique frames/s")).tag(CadenceMode.fps60Native)
                    }
                }
                Picker(lang.text("插帧引擎", "Frame generation"), selection: Binding(get: { draft.backend }, set: {
                    let scale = draft.scale
                    draft.backend = $0
                    draft.scale = scale
                    reconcile(app.cameras)
                })) {
                    if draft.is4K {
                        Text(lang.text("ANE + Metal 异构（推荐，超低 GPU 占用）", "ANE + Metal Hybrid (recommended, low GPU)")).tag(Backend.aneHybrid)
                    }
                    Text("Core ML GPU").tag(Backend.gpu)
                    Text("Metal 4 ML").tag(Backend.metal4)
                    Text(lang.text("零延迟直通（不插帧）", "Passthrough (no flow or warp)")).tag(Backend.passthrough)
                    if ![.aneHybrid, .gpu, .metal4, .passthrough].contains(draft.backend) { Text(draft.backend.rawValue).tag(draft.backend) }
                }
                Picker(lang.text("插帧倍率", "Interpolation multiplier"), selection: $draft.multiplier) {
                    Text("2× (30→60 / 60→120)").tag(InterpolationMultiplier.x2)
                    Text("3× (40→120 / 30→90)").tag(InterpolationMultiplier.x3)
                    Text("4× (30→120)").tag(InterpolationMultiplier.x4)
                }.disabled(draft.backend == .passthrough)
                Picker(lang.text("光流尺度", "Flow scale"), selection: $draft.scale) {
                    ForEach(selectableScales, id: \.self) { scale in Text(scaleLabel(scale)).tag(scale) }
                }.disabled(draft.backend == .passthrough)
                if draft.scale != .quarter && draft.backend != .passthrough {
                    Text(lang.text("所需模型：", "Required model: ") + draft.modelName)
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            HStack {
                Button(lang.text("刷新设备列表", "Refresh devices")) { app.refreshDevices() }
                Spacer()
                Button(lang.text("应用采集设置", "Apply capture settings")) {
                    var applied = app.options
                    if presetSelected { applied.selectPreset(draft.preset) }
                    presetSelected = false
                    if applied.scale != draft.scale || applied.backend != draft.backend || applied.width != draft.width || applied.height != draft.height {
                        applied.model = nil
                    }
                    applied.device = draft.device
                    applied.mode = draft.mode
                    applied.width = draft.width
                    applied.height = draft.height
                    applied.fps = draft.mode == "synthetic" ? 60 : draft.fps
                    applied.transport = draft.transport
                    applied.controls.precision = draft.controls.precision
                    applied.format = draft.format
                    applied.cadence = draft.cadence
                    applied.scale = draft.scale
                    applied.multiplier = draft.multiplier
                    applied.backend = draft.backend
                    applied.target = draft.target
                    app.options = applied
                    app.banner = ""
                    app.save(captureApplied: true)
                    app.restart()
                }.buttonStyle(.borderedProminent)
                .disabled(draft.mode == "uvc" && capabilities.supportedResolutions.isEmpty)
            }
            Section(lang.text("HEVC Main10 视频（无音轨）", "HEVC Main10 video (video only)")) {
                Button(app.videoActionTitle, action: app.toggleVideoRecording)
                    .disabled(!app.sourceConnected || app.videoFinishing)
                if !app.videoStatus.isEmpty { Text(app.videoStatus).font(.caption).textSelection(.enabled) }
            }
            Section(lang.text("实机原始底片录制", "Raw Clip Recording")) {
                Picker(lang.text("录制时长", "Duration"), selection: $app.clipDuration) {
                    ForEach(RawClipRecorder.durationPresets, id: \.self) { seconds in
                        Text(seconds == 5 ? lang.text("5 秒（推荐）", "5 s (recommended)")
                             : lang.text("\(Int(seconds)) 秒", "\(Int(seconds)) s")).tag(seconds)
                    }
                }.disabled(app.clipActive)
                HStack {
                    Button(app.clipActionTitle, action: app.toggleClipRecording).disabled(!app.canToggleClip)
                    Button(lang.text("打开录制目录", "Open Clips Folder"), action: app.openClipsFolder)
                }
                if app.liveUVC == nil {
                    Text(lang.text("请先连接并启用 UVC 采集。", "Start live UVC capture to record.")).foregroundStyle(.secondary)
                }
                if !app.clipStatus.isEmpty { Text(app.clipStatus).font(.caption.monospacedDigit()).textSelection(.enabled) }
            }
        }.formStyle(.grouped)
        .onAppear { reconcile(app.cameras) }
        .onReceive(app.$cameras) { reconcile($0) }
    }

    private var video: some View {
        Form {
            Section(lang.text("画质还原与细节增强", "Capture restoration & detail")) {
                Picker(lang.text("刷新率同步", "Display pacing"), selection: live(\.controls.color.pacingMode, then: app.applyDisplayControls)) {
                    Text(lang.text("自适应刷新率 VRR（48 Hz 至目标刷新率）", "Adaptive sync (48 Hz to target)")).tag(DisplayPacingMode.adaptiveSync)
                    Text(lang.text("固定刷新率", "Fixed refresh rate")).tag(DisplayPacingMode.fixed)
                }
                Toggle(lang.text("去抖动滤波", "Bayer dither removal"), isOn: live(\.controls.ditherRemoval, then: app.updateDitherRemoval))
                    .disabled(app.options.mode != "uvc")
                Text(lang.text("可减轻 Switch 或 PS5 性能模式下暗部的棋盘格纹。", "Reduces dark checkerboard dithering in Switch or PS5 performance modes."))
                    .font(.caption).foregroundStyle(.secondary)
                Picker(lang.text("MJPEG / 色度还原算法", "Capture restoration"), selection: live(\.controls.restoration, then: app.updateRestoration)) {
                    ForEach(CaptureRestorationMode.allCases, id: \.self) { Text($0.title(in: lang)).tag($0) }
                }.disabled(app.options.mode != "uvc")
                Picker(lang.text("显示缩放", "Display scaler"), selection: live(\.controls.color.scalerMode, then: app.applyDisplayControls)) {
                    Text(lang.text("MetalFX 空间超分", "MetalFX Spatial")).tag(DisplayScalerMode.metalFX)
                    Text(lang.text("Lanczos3-AR 洁净光学缩放（4K→5K 无颗粒推荐）", "Lanczos3-AR Clean Optical (grain-free 4K→5K)")).tag(DisplayScalerMode.lanczos3AR)
                }
                Picker(lang.text("画面比例缩放", "Aspect scaling"), selection: live(\.controls.color.scaleMode, then: app.applyDisplayControls)) {
                    Text(lang.text("适应屏幕（保留黑边，无拉伸）", "Fit (letterbox / pillarbox)")).tag(DisplayScaleMode.fit)
                    Text(lang.text("铺满屏幕（等比裁切，无拉伸）", "Fill (aspect-preserving crop)")).tag(DisplayScaleMode.fill)
                }
                Text(lang.text("在非 16:9 屏幕（如 iPad 4:3、MacBook 16:10 或自定义虚拟屏）全屏或平铺时保持原生比例不变形。",
                               "Preserves exact source proportions on non-16:9 displays (iPad 4:3, MacBook 16:10, virtual screens)."))
                    .font(.caption).foregroundStyle(.secondary)
                HStack {
                    Text(lang.text("纯亮度防振铃锐化", "Luma anti-ringing sharpen"))
                    Slider(value: live(\.controls.color.casStrength, then: app.applyDisplayControls), in: 0...0.6)
                    Text("\(Int((app.options.controls.color.casStrength * 100).rounded()))%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 36, alignment: .trailing)
                }
                Text(lang.text("MetalFX 自带锐化，建议 0%–10%；Lanczos3-AR 建议 15%–25%。",
                               "MetalFX already sharpens: try 0%–10%. With Lanczos3-AR, try 15%–25%."))
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section(lang.text("色彩与 XDR 显示", "Input and XDR display")) {
                Picker(lang.text("输入色彩范围", "Decode range"), selection: live(\.range, then: app.restart)) {
                    Text(lang.text("Limited 电视范围 (16–235)", "Limited (16–235)")).tag(ColorRangeMode.videoRange)
                    Text(lang.text("Full 全范围 (0–255)", "Full (0–255)")).tag(ColorRangeMode.fullRange)
                }.disabled(app.options.mode != "uvc")
                Text(app.rangeHint).font(.caption).foregroundStyle(.secondary)
                Picker(lang.text("输出色域", "Output color space"), selection: live(\.controls.color.colorSpace, then: app.applyDisplayControls)) {
                    ForEach(DisplayColorSpace.allCases, id: \.self) { Text($0.label).tag($0) }
                }.disabled(app.options.controls.color.edr.isEnabled && !app.isEDRFallbackToSDR)
                Toggle(lang.text("EDR 自动 HDR 高光扩展 (XDR)", EDRSettings.label), isOn: live(\.controls.color.edr.isEnabled, then: app.applyDisplayControls))
                Picker(lang.text("EDR 跨屏策略", "EDR multi-display policy"), selection: live(\.controls.color.edr.policy, then: app.applyDisplayControls)) {
                    Text(lang.text("自动按屏匹配（非 XDR/随行屏自动回落 SDR）", "Auto per screen (fallback to SDR on non-EDR displays)")).tag(EDRDisplayPolicy.auto)
                    Text(lang.text("强制 SDR（屏蔽虚拟屏异常 HDR）", "Force SDR (bypass virtual display HDR)")).tag(EDRDisplayPolicy.forceSDR)
                    Text(lang.text("强制 EDR（即使屏幕上报 SDR）", "Force EDR (override display capability)")).tag(EDRDisplayPolicy.forceEDR)
                }.disabled(!app.options.controls.color.edr.isEnabled)
                HStack {
                    Text(lang.text("XDR 高光增益", "Highlight boost"))
                    Slider(value: live(\.controls.color.edr.highlightBoost, then: app.applyDisplayControls), in: 1...4.0)
                    Text(String(format: "%.1f×", app.options.controls.color.edr.highlightBoost))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 36, alignment: .trailing)
                }.disabled(!app.options.controls.color.edr.isEnabled || app.options.controls.color.edr.policy == .forceSDR)
                HStack {
                    Text(lang.text("P3 广色域延展", "P3 gamut vibrance"))
                    Slider(value: live(\.controls.color.edr.gamutVibrance, then: app.applyDisplayControls), in: 0...0.5)
                    Text("\(Int((app.options.controls.color.edr.gamutVibrance * 100).rounded()))%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .frame(width: 36, alignment: .trailing)
                }.disabled(!app.options.controls.color.edr.isEnabled || app.options.controls.color.edr.policy == .forceSDR)
                Toggle(lang.text("手动封顶 EDR 余量（适配 OpenDisplay 等虚拟 HDR 屏）",
                                 "Manual EDR headroom cap (for virtual HDR displays)"),
                       isOn: Binding(
                        get: { app.options.controls.color.edr.maxHeadroomOverride != nil },
                        set: { enabled in
                            app.options.controls.color.edr.maxHeadroomOverride = enabled ? max(1.6, min(2.5, app.screenActiveHeadroom)) : nil
                            app.applyDisplayControls()
                            app.save()
                        }
                       ))
                    .disabled(!app.options.controls.color.edr.isEnabled || app.options.controls.color.edr.policy == .forceSDR)
                if let override = app.options.controls.color.edr.maxHeadroomOverride {
                    HStack {
                        Text(lang.text("余量上限覆盖", "Headroom cap"))
                        Slider(value: Binding(
                            get: { override },
                            set: {
                                app.options.controls.color.edr.maxHeadroomOverride = $0
                                app.applyDisplayControls()
                                app.save()
                            }
                        ), in: 1.2...4.0)
                        Text(String(format: "%.1f×", override))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 36, alignment: .trailing)
                    }.disabled(!app.options.controls.color.edr.isEnabled || app.options.controls.color.edr.policy == .forceSDR)
                }
                Text(lang.text("仅作用于 EDR 拐点以上的高光。默认 0% 保留原色；想让高光更鲜艳，可试 12%。",
                               "Only affects highlights above the EDR knee. Use 0% (default) for accuracy or try 12% for richer highlights."))
                    .font(.caption)
                    .foregroundStyle(.secondary)

                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Label(
                            lang.text(
                                String(format: "%@ · %d Hz · 当前可用余量 %.2f×（面板上限 %.1f×）",
                                       app.displayName, app.screenMaxFPS, app.screenActiveHeadroom, app.screenPotentialHeadroom),
                                String(format: "%@ · %d Hz · Active headroom %.2f× (max %.1f×)",
                                       app.displayName, app.screenMaxFPS, app.screenActiveHeadroom, app.screenPotentialHeadroom)
                            ),
                            systemImage: "sun.max.trianglebadge.exclamationmark"
                        )
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        Spacer()
                        Button(app.showsCalibrationPattern
                               ? lang.text("退出校准图卡", "Exit Chart")
                               : lang.text("打开 XDR 校准图卡", "Show XDR Chart")) {
                            if !app.showsCalibrationPattern && !app.options.controls.color.edr.isEnabled {
                                app.options.controls.color.edr.isEnabled = true
                                app.applyDisplayControls()
                                app.save()
                            }
                            app.showsCalibrationPattern.toggle()
                        }
                        .controlSize(.small)
                    }
                    if app.isEDRFallbackToSDR {
                        Text(lang.text("当前屏幕（\(app.displayName)）不支持原生 EDR 或已设为强制 SDR，已自动切回纯净 SDR 输出以避免灰屏与色偏；移回 XDR 屏幕后自动恢复。",
                                       "Current display (\(app.displayName)) does not expose native EDR or is forced to SDR. Output fell back cleanly to SDR and will resume automatically on an XDR display."))
                            .font(.caption2)
                            .foregroundStyle(.orange)
                    } else if app.screenActiveHeadroom < 1.3 {
                        Text(lang.text("当前系统亮度接近满格，EDR 可用余量较低；将显示器亮度调至 50%–75% 可释放更高高光空间。",
                                       "Display brightness is near max, leaving little EDR headroom. Lowering brightness to 50%–75% unlocks more highlight range."))
                            .font(.caption2)
                            .foregroundStyle(.orange)
                    } else if app.options.controls.color.edr.isEnabled,
                              app.options.controls.color.edr.highlightBoost > app.screenActiveHeadroom + 0.05 {
                        Text(lang.text(
                            String(format: "设定增益 %.1f× 高于当前屏幕余量 %.2f×，实际输出会自动限幅在 %.2f×（不会偏色）。",
                                   app.options.controls.color.edr.highlightBoost, app.screenActiveHeadroom, app.screenActiveHeadroom),
                            String(format: "Boost %.1f× exceeds active headroom %.2f×; output clamps cleanly at %.2f×.",
                                   app.options.controls.color.edr.highlightBoost, app.screenActiveHeadroom, app.screenActiveHeadroom)
                        ))
                        .font(.caption2)
                        .foregroundStyle(.orange)
                    }
                    HStack(spacing: 6) {
                        ForEach(XDRCalibrationRecommendation.presets(activeHeadroom: app.screenActiveHeadroom), id: \.presetNameEn) { rec in
                            Button {
                                app.applyXDRPreset(rec)
                            } label: {
                                Text("\(lang.text(rec.presetNameZh, rec.presetNameEn)) (\(String(format: "%.1f×", rec.highlightBoost)) / \(Int((rec.gamutVibrance * 100).rounded()))%)")
                                    .font(.caption2)
                            }
                            .controlSize(.small)
                        }
                    }
                    if app.showsCalibrationPattern {
                        Text(lang.text("校准方法：① 调高光增益，让右侧高亮块明显亮于最左 SDR 1.0× 白块，同时 96%/100% 菱形仍可辨认；② 调 P3 延展，让第三行霓虹鲜活但肤色自然不发橘、中性灰不偏色。",
                                       "How to calibrate: (1) Raise Highlight Boost until top boxes clearly outshine the left 1.0× SDR white while 96%/100% diamonds stay visible; (2) Tune P3 Vibrance so neon pops while skin tones stay natural."))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 2)

                Toggle(lang.text("分屏对比：原画 | Vaelis 增强", "Split compare: original | processed"), isOn: live(\.controls.split.isEnabled, then: app.applyDisplayControls))
            }
            Section(lang.text("HUD 与静态区域保护", "Overlay protection")) {
                Picker(lang.text("HUD 遮罩预设", "Mask layout"), selection: live(\.controls.protection, then: app.updateProtection)) {
                    Text(lang.text("关闭", "Off")).tag(HUDProtectionPreset.none)
                    Text(lang.text("动作 RPG（小地图/血条）", "Action RPG")).tag(HUDProtectionPreset.actionRPG)
                    Text(lang.text("开放世界（四角界面）", "Open world")).tag(HUDProtectionPreset.openWorld)
                    Text(lang.text("射击游戏（准星/弹药）", "Shooter")).tag(HUDProtectionPreset.shooter)
                    Text(lang.text("自定义保护框", "Custom masks")).tag(HUDProtectionPreset.custom)
                }
                HStack {
                    Button(app.isEditingMasks ? lang.text("完成编辑", "Finish Editing") : lang.text("在画面中编辑 HUD 保护框", "Edit HUD Masks on Screen")) {
                        app.display?.perform(.toggleHUDMaskEditor)
                    }
                    Text(lang.text("自定义框：", "Custom masks: ") + String(app.options.controls.customHUDRects.count)).font(.caption)
                    if !app.options.controls.customHUDRects.isEmpty {
                        Button(lang.text("清空自定义框", "Clear Custom Masks")) { app.changeMasks([]) }
                    }
                }
                Toggle(lang.text("自动保护静态文字与 UI 细节", "Protect static details"), isOn: live(\.controls.staticGuard, then: app.updateProtection))
                Toggle(lang.text("快速甩镜抗果冻退避（AFMF 风格）", "Fast-motion anti-jello fallback (AFMF-style)"),
                       isOn: live(\.controls.fastMotionFallback, then: app.updateFastMotionFallback))
                Text(lang.text("快速转动镜头导致光流不可靠时，短暂显示原帧，避免画面扭曲。",
                               "Briefly shows original frames when a whip-pan makes optical flow unreliable, avoiding warped frames."))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }.formStyle(.grouped)
    }

    private func route(_ input: Bool) -> some View {
        let key: WritableKeyPath<Options, String?> = input ? \.audioInput : \.audioOutput
        let available = app.endpoints.filter { input ? $0.inputChannelCount > 0 : $0.outputChannelCount > 0 }
        return Picker(input ? lang.text("音频输入", "Input") : lang.text("音频输出", "Output"), selection: live(key, then: app.configureAudio)) {
            Text(input ? lang.text("自动选择采集卡音频", "Automatic console input") : lang.text("跟随系统默认输出", "System output")).tag(nil as String?)
            if let selected = app.options[keyPath: key], !available.contains(where: { $0.uid == selected }) {
                Text(selected).tag(Optional(selected))
            }
            ForEach(available, id: \.uid) { Text($0.name).tag(Optional($0.uid)) }
        }
    }

    private var sound: some View {
        Form {
            Section(lang.text("音频直通与路由", "Audio routing")) {
                Toggle(lang.text("启用主机音频直通", "Enable console audio"), isOn: Binding(get: { app.options.audioEnabled }, set: {
                    app.options.enableAudio = $0; app.configureAudio(); app.save()
                }))
                Toggle(lang.text("静音", "Mute"), isOn: live(\.controls.muted, then: app.applyDisplayControls))
                route(true)
                route(false)
                Picker(lang.text("声道混音", "Downmix"), selection: live(\.downmix, then: app.updateAudioStatus)) {
                    Text(lang.text("自动（声道 1–2 主立体声）", "Automatic (Ch 1–2 HDMI stereo)")).tag(DownmixSelection.auto)
                    Text(lang.text("仅声道 1–2", "Channels 1–2")).tag(DownmixSelection.ch12)
                    Text(lang.text("仅声道 3–4", "Channels 3–4")).tag(DownmixSelection.ch34)
                    Text(lang.text("4 声道混音为立体声（含 3.5 mm 语音）", "4 channels → stereo (mix AUX 3–4)")).tag(DownmixSelection.fourToTwo)
                    Text(lang.text("单声道合并", "Mono")).tag(DownmixSelection.mono)
                }
            }
            Section(lang.text("音画同步", "Synchronization")) {
                Toggle(lang.text("跟随视频插帧延迟自动对齐", "Align to video cadence"), isOn: live(\.controls.syncAudio, then: app.syncTiming))
                TextField(lang.text("手动延迟微调 (ms)", "Manual trim (ms)"), value: live(\.audioTrim, then: app.syncTiming), format: .number)
                Text(app.audioStatus).foregroundStyle(.secondary).textSelection(.enabled)
            }
        }.formStyle(.grouped)
    }

    private var general: some View {
        Form {
            Section(lang.text("游戏配置档", "Game profiles")) {
                ForEach(app.profiles) { profile in
                    HStack {
                        Text(profile.name)
                        Spacer()
                        Button(lang.text("应用", "Apply")) { app.applyProfile(profile) }
                        Button(lang.text("删除", "Delete")) { app.deleteProfile(profile) }
                    }
                }
                HStack {
                    TextField(lang.text("配置档名称", "Profile name"), text: $profileName)
                    Button(lang.text("保存当前为配置档", "Save Current as Profile")) {
                        app.saveProfile(profileName); profileName = ""
                    }.disabled(profileName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            Section(lang.text("语言 / Language", "Language / 语言")) {
                Picker(lang.text("界面语言", "Interface language"), selection: live(\.controls.language, then: app.applyLanguage)) {
                    ForEach(AppLanguage.allCases, id: \.self) { option in
                        Text(option.displayName(in: lang)).tag(option)
                    }
                }
                Text(lang.text("切换后立即更新设置面板、菜单栏与右上角性能 HUD，无需重启。",
                               "Updates Settings, menu bar, and HUD immediately without restarting."))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Section(lang.text("性能监控与后台遥测", "Telemetry & logging")) {
                Toggle(lang.text("显示右上角性能监控 HUD", "Show telemetry HUD"), isOn: live(\.hud, then: app.applyDisplayControls))
                Toggle(lang.text("自动后台记录性能遥测日志 (JSONL)", "Record background telemetry log (JSONL)"), isOn: live(\.controls.recordTelemetryLog, then: app.applyDisplayControls))
                HStack {
                    Text("~/Library/Logs/Vaelis/latest.jsonl")
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                    Spacer()
                    Button(lang.text("打开日志目录", "Open Logs Folder")) { app.openTelemetryLogsFolder() }
                }
            }
        }.formStyle(.grouped)
    }
}

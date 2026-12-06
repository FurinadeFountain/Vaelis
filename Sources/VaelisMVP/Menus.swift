import AppKit
import VaelisCore
import VaelisDisplay

extension LiveApp: NSMenuItemValidation {
    func installMenus() {
        let lang = options.controls.language
        let bar = NSMenu()
        func menu(_ title: String) -> NSMenu {
            let item = bar.addItem(withTitle: title, action: nil, keyEquivalent: "")
            let submenu = NSMenu(title: title)
            item.submenu = submenu
            return submenu
        }
        let main = menu("Vaelis")
        let prefs = main.addItem(withTitle: lang.text("设置…", "Settings…"), action: #selector(settingsAction), keyEquivalent: ",")
        prefs.target = self
        main.addItem(.separator())
        main.addItem(withTitle: lang.text("退出 Vaelis", "Quit Vaelis"), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let capture = menu(lang.text("采集", "Capture"))
        capture.addItem(withTitle: lang.text("采集设置…", "Capture Settings…"), action: #selector(settingsAction), keyEquivalent: "").target = self

        let profileMenu = NSMenu(title: lang.text("配置档", "Profiles"))
        capture.addItem(withTitle: profileMenu.title, action: nil, keyEquivalent: "").submenu = profileMenu
        for profile in profiles {
            let item = profileMenu.addItem(withTitle: profile.name, action: #selector(profileAction(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = profile.id
        }
        if profiles.isEmpty {
            profileMenu.addItem(withTitle: lang.text("暂无配置档", "No saved profiles"), action: nil, keyEquivalent: "")
        }
        let movie = capture.addItem(withTitle: videoActionTitle, action: #selector(toggleVideoRecording), keyEquivalent: "v")
        movie.target = self
        movie.keyEquivalentModifierMask = [.command, .shift]
        let record = capture.addItem(withTitle: clipActionTitle, action: #selector(toggleClipRecording), keyEquivalent: "r")
        record.keyEquivalentModifierMask = [.command, .shift]
        record.target = self
        capture.addItem(withTitle: lang.text("打开录制目录", "Open Clips Folder"), action: #selector(openClipsFolder), keyEquivalent: "").target = self

        let video = menu(lang.text("画面", "Video"))
        video.addItem(withTitle: lang.text("保存 5K 截图", "Save 5K Snapshot"), action: #selector(snapshotAction), keyEquivalent: "s").target = self
        let masks = video.addItem(withTitle: lang.text("编辑 HUD 保护框", "Edit HUD Masks"), action: #selector(maskAction), keyEquivalent: "h")
        masks.keyEquivalentModifierMask = [.command, .shift]
        masks.target = self
        let audio = menu(lang.text("音频", "Audio"))
        let items: [(NSMenu, String, String)] = [
            (video, lang.text("性能监控 HUD", "Telemetry HUD"), "h"),
            (video, lang.text("分屏对比", "Split Compare"), "/"),
            (video, lang.text("EDR 自动 HDR", EDRSettings.label), "e"),
            (video, lang.text("切换输出色域", "Cycle Color Space"), "c"),
            (video, lang.text("切换 Limited / Full 范围", "Toggle Input Range"), "r"),
            (video, lang.text("HUD 静态保护", "HUD Protection"), "m"),
            (audio, lang.text("静音切换", "Mute"), "a"),
        ]
        for (target, title, key) in items {
            let item = target.addItem(withTitle: title, action: #selector(commandAction(_:)), keyEquivalent: "")
            item.representedObject = key
            item.target = self
        }
        video.addItem(.separator())
        let logsItem = video.addItem(withTitle: lang.text("打开遥测日志文件夹", "Open Telemetry Logs Folder"), action: #selector(openLogsAction), keyEquivalent: "")
        logsItem.target = self

        let window = menu(lang.text("窗口", "Window"))
        window.addItem(withTitle: lang.text("最小化", "Minimize"), action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        window.addItem(withTitle: lang.text("切换全屏", "Toggle Full Screen"), action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f").keyEquivalentModifierMask = [.command, .control]

        NSApplication.shared.mainMenu = bar
        NSApplication.shared.windowsMenu = window
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        if item.action == #selector(toggleVideoRecording) {
            item.title = videoActionTitle
            return sourceConnected && !videoFinishing
        }
        if item.action == #selector(snapshotAction) || item.action == #selector(maskAction) { return sourceConnected }
        if item.action == #selector(toggleClipRecording) {
            item.title = clipActionTitle
            return canToggleClip
        }
        return true
    }

    @objc private func maskAction() { display?.perform(.toggleHUDMaskEditor) }
    @objc private func snapshotAction() { display?.perform(.captureSnapshot) }
    @objc private func profileAction(_ item: NSMenuItem) {
        if let id = item.representedObject as? UUID, let profile = profiles.first(where: { $0.id == id }) { applyProfile(profile) }
    }

    @objc private func settingsAction() { showSettings() }
    @objc private func openLogsAction() { openTelemetryLogsFolder() }
    @objc private func commandAction(_ item: NSMenuItem) {
        let commands: [String: DisplayCommand] = ["h": .toggleHUD, "/": .toggleSplitCompare, "e": .toggleEDR,
            "c": .cycleColorSpace, "r": .toggleColorRange, "m": .toggleHUDProtection, "a": .toggleAudioMute]
        if let key = item.representedObject as? String, let command = commands[key] { display?.perform(command) }
    }
}

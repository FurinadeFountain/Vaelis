import AppKit

public enum DisplayCommand: Sendable, Equatable {
    case toggleHUD, toggleSplitCompare, toggleEDR, cycleColorSpace, toggleFullscreen
    case toggleColorRange, toggleHUDProtection, toggleAudioMute, showSettings
    case toggleHUDMaskEditor, captureSnapshot
    case moveDividerLeft, moveDividerRight, setDivider(Float)
}

@MainActor
final class ViewportWindow: NSWindow {
    var command: ((DisplayCommand) -> Void)?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection([.control, .option, .shift, .command])
        if flags == .command, event.charactersIgnoringModifiers == ",", let command {
            command(.showSettings)
            return true
        }
        return super.performKeyEquivalent(with: event)
    }
}

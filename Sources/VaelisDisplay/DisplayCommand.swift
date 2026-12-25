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
    weak var keyFallbackTarget: MetalViewport?

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection([.control, .option, .shift, .command])
        if flags == .command, event.charactersIgnoringModifiers == ",", let command {
            command(.showSettings)
            return true
        }
        return super.performKeyEquivalent(with: event)
    }

    override func keyDown(with event: NSEvent) {
        if let target = keyFallbackTarget, target.handleShortcutKey(event) {
            makeFirstResponder(target)
            return
        }
        super.keyDown(with: event)
    }
}

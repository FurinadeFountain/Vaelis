import Foundation
import VaelisCapture
import VaelisCore

struct GameProfile: Codable, Identifiable, Equatable, Sendable {
    static let key = "Vaelis.GameProfiles.v1"
    let id: UUID
    let name: String
    let preset: HardwareTierPreset
    let width, height: Int
    let fps: Double
    let transport: UVCTransport
    let format: PixelFormatKind
    let range: ColorRangeMode
    let backend: String
    let scale: FlowScale
    let multiplier: InterpolationMultiplier
    let target: Int?
    let controls: DesktopControls
    let audioTrim: Double
    let downmix: DownmixSelection
    let mode, device: String
    let cadence: CadenceMode
    let model, audioInput, audioOutput: String?
    let enableAudio: Bool?
    let hud, protectionEnabled: Bool

    init(name: String, options o: Options) {
        id = UUID(); self.name = name
        preset = o.preset; width = o.width; height = o.height; fps = o.fps
        transport = o.transport; format = o.format; range = o.range
        backend = o.backend.rawValue; scale = o.scale; multiplier = o.multiplier; target = o.target
        controls = o.controls; audioTrim = o.audioTrim; downmix = o.downmix
        mode = o.mode; device = o.device; cadence = o.cadence; model = o.model
        enableAudio = o.enableAudio; audioInput = o.audioInput; audioOutput = o.audioOutput
        hud = o.hud; protectionEnabled = o.protectionEnabled
    }

    func applying(to current: Options) throws -> Options {
        guard let engine = Backend(rawValue: backend) else { throw UsageError("Unknown profile backend: " + backend) }
        var o = current
        o.preset = preset; o.width = width; o.height = height; o.fps = fps
        o.transport = transport; o.format = format; o.range = range
        o.backend = engine; o.scale = scale; o.multiplier = multiplier; o.target = target
        o.controls = controls; o.audioTrim = audioTrim; o.downmix = downmix
        o.mode = mode; o.device = device; o.cadence = cadence; o.model = model
        o.enableAudio = enableAudio; o.audioInput = audioInput; o.audioOutput = audioOutput
        o.hud = hud; o.protectionEnabled = protectionEnabled
        return o
    }
}

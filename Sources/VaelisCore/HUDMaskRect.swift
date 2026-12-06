/// Top-left origin, in fractions of the native input dimensions. Rectangles
/// extending beyond the screen are clipped; reversed or invalid sizes are empty.
public struct HUDMaskRect: Sendable, Equatable, Codable {
    public let x, y, width, height: Float

    public init(x: Float, y: Float, width: Float, height: Float) {
        func clip(_ start: Float, _ length: Float) -> (Float, Float) {
            guard start.isFinite, length.isFinite else { return (0, 0) }
            let lo = min(1, max(0, start))
            let hi = min(1, start + max(0, length))
            return (lo, max(0, hi - lo))
        }
        (self.x, self.width) = clip(x, width)
        (self.y, self.height) = clip(y, height)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(x: c.decode(Float.self, forKey: .x), y: c.decode(Float.self, forKey: .y),
                      width: c.decode(Float.self, forKey: .width), height: c.decode(Float.self, forKey: .height))
    }
}

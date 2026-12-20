// Byte layouts match CapturedFrame.captureShaderLayout. Packed 422 is never
// implicitly converted to RGB: GBGR422 reads as (Cr, Y, Cb, 1).
let captureShaders = """
#include <metal_stdlib>
using namespace metal;
typedef texture2d<float, access::sample> input_texture;

inline float normYCode(float raw, bool full) {
    float c = rint(raw * 255.0f);
    return full ? (c / 255.0f) : ((c - 16.0f) / 219.0f);
}

inline float2 normUVCode(float2 raw, bool full) {
    float2 c = rint(raw * 255.0f) - 128.0f;
    return c / (full ? 255.0f : 224.0f);
}

inline float3 ycbcrToRGB709(float y, float2 uv) {
    float r = y + 1.5748f * uv.y;
    float b = y + 1.8556f * uv.x;
    float g = y - (0.0722f * 1.8556f * uv.x + 0.2126f * 1.5748f * uv.y) / 0.7152f;
    return saturate(float3(r, g, b));
}

inline float readLuma420(input_texture src, int2 q, int2 limit, bool full) {
    uint2 clamped = uint2(clamp(q, int2(0), limit));
    return normYCode(src.read(clamped).r, full);
}

inline float2 readChroma420(input_texture chroma, int2 q, int2 cLimit, bool full) {
    uint2 clamped = uint2(clamp(q, int2(0), cLimit));
    return normUVCode(chroma.read(clamped).rg, full);
}

// A 16x16 tile intersects three 8px seams per direction. Measure each
// boundary jump once per line; four adjacent pixels reuse its signed value.
inline float lumaSeam(input_texture src, int2 q, int2 axis, int2 limit, bool full) {
    float p1 = readLuma420(src, q - 2 * axis, limit, full);
    float p0 = readLuma420(src, q - axis, limit, full);
    float q0 = readLuma420(src, q, limit, full);
    float q1 = readLuma420(src, q + axis, limit, full);
    float delta = q0 - p0;
    float magnitude = abs(delta);
    float interior = max(abs(p1 - p0), abs(q1 - q0));
    if (interior >= 0.9f * magnitude) return 0;
    // Reject fine stripes that happen to cross a DCT boundary. A real block
    // step persists into both blocks, not just the adjacent pair of texels.
    float p2 = readLuma420(src, q - 3 * axis, limit, full);
    float q2 = readLuma420(src, q + 2 * axis, limit, full);
    float p4 = readLuma420(src, q - 5 * axis, limit, full);
    float q4 = readLuma420(src, q + 4 * axis, limit, full);
    float variation = max(max(abs(p2 - p0), abs(q2 - q0)), max(abs(p4 - p0), abs(q4 - q0)));
    if (variation >= 0.9f * magnitude) return 0;
    // Apply the full seam weights through a five-code legal-range block step.
    return delta * (1 - smoothstep(5.0f/219.0f, 0.050f, magnitude));
}

inline float seamCorrection(threadgroup float *seams, uint along, uint across) {
    constexpr float weights[8] = {-0.42f,-0.18f,0,0,0,0,0.18f,0.42f};
    return seams[((along + 4u) / 8u) * 16u + across] * weights[along & 7u];
}

inline float2 deblock420ChromaAxis(input_texture chroma, int2 cp, int2 dir, int coord, int maxCoord,
                                   int2 cLimit, bool full, float2 uvC) {
    constexpr float kChromaBlockThresh = 0.055f;
    int mod8 = coord & 7;
    if (mod8 == 0 && coord > 0) {
        float2 p0 = readChroma420(chroma, cp - dir, cLimit, full);
        float2 p1 = readChroma420(chroma, cp - dir * 2, cLimit, full);
        float2 q1 = readChroma420(chroma, cp + dir, cLimit, full);
        float2 d = uvC - p0;
        float ad = length(d);
        if (ad > 1e-4f && ad < kChromaBlockThresh && length(p0 - p1) < ad * 0.95f && length(uvC - q1) < ad * 0.95f) {
            float att = 1.0f - smoothstep(0.018f, kChromaBlockThresh, ad);
            return -d * (0.45f * att);
        }
    } else if (mod8 == 7 && coord < maxCoord) {
        float2 p1 = readChroma420(chroma, cp - dir, cLimit, full);
        float2 q0 = readChroma420(chroma, cp + dir, cLimit, full);
        float2 q1 = readChroma420(chroma, cp + dir * 2, cLimit, full);
        float2 d = q0 - uvC;
        float ad = length(d);
        if (ad > 1e-4f && ad < kChromaBlockThresh && length(uvC - p1) < ad * 0.95f && length(q0 - q1) < ad * 0.95f) {
            float att = 1.0f - smoothstep(0.018f, kChromaBlockThresh, ad);
            return d * (0.45f * att);
        }
    }
    return float2(0.0f);
}

/// Adaptive 8x8 chroma-plane DCT deblocking (16x16 in 4K luma space).
/// Eliminates visible 16x16 blue-sky chroma block steps produced by MJPEG/dmb1.
inline float2 deblock420Chroma(input_texture chroma, int2 cp, int2 cLimit, bool full, float2 uvC) {
    return uvC
        + deblock420ChromaAxis(chroma, cp, int2(1, 0), cp.x, cLimit.x, cLimit, full, uvC)
        + deblock420ChromaAxis(chroma, cp, int2(0, 1), cp.y, cLimit.y, cLimit, full, uvC);
}

/// Luma-guided joint-bilateral 4:2:0 chroma upsampling. Aligns chroma transitions
/// to full-resolution 4K luma edges so red/blue text and neon edges stay sharp.
inline float2 jointBilateralChroma420(input_texture src, input_texture chroma,
                                      int2 p, int2 limit, int2 cLimit, bool full, float yC) {
    float2 cPos = float2(p) * 0.5f - float2(0.25f);
    int2 c0 = int2(floor(cPos));
    float2 f = cPos - float2(c0);

    constexpr float kInvTwoSigma2 = 138.8889f; // sigma = 0.06 luma
    float2 reference = readChroma420(chroma, c0, cLimit, full);
    float2 accum = float2(0.0f);
    float wSum = 0.0f;

    #pragma clang loop unroll(full)
    for (int oy = 0; oy <= 1; ++oy) {
        float wy = (oy == 0) ? (1.0f - f.y) : f.y;
        #pragma clang loop unroll(full)
        for (int ox = 0; ox <= 1; ++ox) {
            float wx = (ox == 0) ? (1.0f - f.x) : f.x;
            int2 cCoord = clamp(c0 + int2(ox, oy), int2(0), cLimit);
            int2 lBase = cCoord * 2;
            float yRef = 0.5f * (readLuma420(src, lBase, limit, full) +
                                 readLuma420(src, lBase + int2(1, 1), limit, full));
            float dy = yC - yRef;
            float w = wx * wy * (exp(-dy * dy * kInvTwoSigma2) + 1e-4f);
            float2 uvSample = readChroma420(chroma, cCoord, cLimit, full);
            accum += (uvSample - reference) * w;
            wSum += w;
        }
    }
    return reference + accum / max(wSum, 1e-6f);
}

// A 16x16 luma tile needs only 10x10 chroma texels including its halo.
// Store the guide with each deblocked sample, rather than reconstructing both
// for every one of four taps at each of the 256 output pixels.
inline float2 guidedTileChroma(threadgroup float3 *tile, uint2 local, float y) {
    uint2 base = (local + 1u) / 2u;
    uint i = base.y * 10u + base.x;
    float2 f = select(float2(0.75f), float2(0.25f), (local & 1u) != 0u);
    float3 a = tile[i], b = tile[i+1], c = tile[i+10], d = tile[i+11];
    float4 dy = float4(a.x,b.x,c.x,d.x) - y;
    float4 weights = float4((1-f.x)*(1-f.y), f.x*(1-f.y), (1-f.x)*f.y, f.x*f.y)
                   * (fast::exp(-138.8889f * dy * dy) + 1e-4f);
    return a.yz + (weights.y*(b.yz-a.yz) + weights.z*(c.yz-a.yz) + weights.w*(d.yz-a.yz))
                / dot(weights, float4(1));
}

// Nearest 4:2:0 samples in 8-bit UNORM space: the local gate admits a
// two-code quantization step (2/255), but rejects a three-code detail edge.
inline float3 codesAt(input_texture src, input_texture chroma, int2 q, int2 limit) {
    uint2 p = uint2(clamp(q, int2(0), limit));
    return float3(src.read(p).r, chroma.read(p / 2u).rg);
}

inline float ign(float2 p) {
    return fract(52.9829189f * fract(dot(p, float2(0.06711056f, 0.00583715f))));
}

inline float3 deband420Fast(input_texture src, input_texture chroma, int2 p, int2 limit,
                            bool full, float3 restored, float2 seam, bool hasBayer) {
    float3 center = codesAt(src, chroma, p, limit);
    constexpr sampler nearest(coord::pixel, address::clamp_to_edge, filter::nearest);
    float2 yp = float2(p) + 0.5f;
    float2 cp = float2(p / 2) + 0.5f;
    constexpr int2 directions[] = {int2(1,0), int2(-1,0), int2(0,1), int2(0,-1)};
    float3 detailX = 0, detailY = 0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        float2 offset = float2(directions[i]);
        float3 neighbor(src.sample(nearest, yp + offset).r, chroma.sample(nearest, cp + offset).rg);
        if (i < 2) detailX = max(detailX, abs(neighbor - center));
        else detailY = max(detailY, abs(neighbor - center));
    }
    if (any(max(detailX, detailY) >= 0.008f)) return restored;

    float2 pixel = float2(p);
    float angle = mix(M_PI_F/8, 3*M_PI_F/8, ign(pixel));
    float radius = mix(14.0f, 34.0f, ign(pixel.yx)) * (src.get_height() / 2160.0f);
    int2 u = max(int2(1), int2(rint(radius * float2(fast::cos(angle), fast::sin(angle)))));
    int2 v = int2(-u.y, u.x);
    float3 a = codesAt(src, chroma, p + u, limit) - center;
    float3 b = codesAt(src, chroma, p - u, limit) - center;
    float3 c = codesAt(src, chroma, p + v, limit) - center;
    float3 d = codesAt(src, chroma, p - v, limit) - center;
    float3 span = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
    float3 midpointError = 0.5f * max(abs(a + b), abs(c + d));
    if (any(span >= 0.018f) || any(midpointError >= 0.008f) || all(span == 0)) return restored;

    // Decode only the residual: the range offsets cancel in neighbor - center.
    float3 scale = full ? float3(255) : float3(219,224,224);
    float3 delta = (0.25f * (a + b + c + d)) * (255.0f / scale);
    float3 prediction = restored + delta;

    // Count a shared step only once or its polarity reverses. The taps are
    // a(+,+), b(-,-), c(-,+), d(+,-). Project their half-jumps toward the
    // nearest seam on each axis so an orthogonal ramp retains its full delta.
    float ab = a.x - b.x, cd = c.x - d.x;
    float2 halfJump = float2(ab - cd, ab + cd) * (0.25f * 255.0f / scale.x);
    float2 toward = select(-halfJump, halfJump, (p & 7) >= 4);
    float2 sharedY = clamp(seam, min(toward, 0.0f), max(toward, 0.0f));
    prediction.x -= sharedY.x + sharedY.y;

    // Only merge chroma corrections on matching flat plateaus, not on detail.
    bool2 acrossX = (a.yz == d.yz) & (b.yz == c.yz) & (detailX.yz > 0);
    bool2 acrossY = (a.yz == c.yz) & (b.yz == d.yz) & (detailY.yz > 0);
    float2 guided = restored.yz - normUVCode(center.yz, full);
    float2 sharedUV = clamp(guided, min(delta.yz, 0.0f), max(delta.yz, 0.0f));
    prediction.yz -= select(float2(0), sharedUV, (acrossX | acrossY) & (a.yz != b.yz));
    prediction = select(restored, prediction, span > 0);
    // Bayer already estimates the luma correction from the same raw center.
    if (hasBayer) prediction.x = restored.x;
    else prediction.x += 0.0004f * (ign(pixel + float2(19,71)) - ign(pixel.yx + float2(83,27)));
    return prediction;
}

float3 packedYCbCr(input_texture t, uint2 p, uint layout) {
    if (layout == 2) {
        uint2 even = uint2(p.x & ~1u, p.y);
        return float3(t.read(p).r, t.read(even).g, t.read(even + uint2(1,0)).g);
    }
    if (layout == 3) {
        float4 pair = t.read(uint2(p.x / 2, p.y));
        return float3((p.x & 1) ? pair.b : pair.r, pair.g, pair.a);
    }
    return t.read(p).gbr;
}

// Return a luma correction, so existing chroma guidance always sees the original luma.
inline float ditherLuma(input_texture src, int2 p, uint layout, bool full) {
    uint2 q = uint2(p);
    float raw = layout == 0 ? src.read(q).r : packedYCbCr(src, q, layout).x;
    return normYCode(raw, full);
}

inline float removeBayerDither(input_texture src, int2 p, int2 size, uint layout, bool full, float center) {
    if (any(p < 1) || any(p >= size - 1)) return 0;
    constexpr int2 offsets[4] = {int2(1,0), int2(0,1), int2(-1,0), int2(0,-1)};
    float4 cardinal, diagonal;
    for (uint i = 0; i < 4; ++i) {
        cardinal[i] = ditherLuma(src, p + offsets[i], layout, full);
        diagonal[i] = ditherLuma(src, p + offsets[i] + offsets[(i+1) & 3], layout, full);
    }
    float cardMin = min(min(cardinal.x, cardinal.y), min(cardinal.z, cardinal.w));
    float cardMax = max(max(cardinal.x, cardinal.y), max(cardinal.z, cardinal.w));
    float diagMin = min(min(diagonal.x, diagonal.y), min(diagonal.z, diagonal.w));
    float diagMax = max(max(diagonal.x, diagonal.y), max(diagonal.z, diagonal.w));
    float lo = min(center, min(cardMin, diagMin));
    float hi = max(center, max(cardMax, diagMax));
    if (hi - lo >= 0.045f) return 0;
    // Both parity groups must lie strictly on opposite sides of a gap.
    float separation = max(min(center, diagMin) - cardMax,
                           cardMin - max(center, diagMax));
    if (separation <= 0) return 0;
    float confidence = smoothstep(0.0f, 0.5f * (hi-lo), separation);
    return confidence * 0.5f * (dot(cardinal, float4(0.25f)) - center);
}

kernel void captureConvert(input_texture src [[texture(0)]], input_texture chroma [[texture(1)]],
                           texture2d<float, access::write> dst [[texture(2)]],
                           constant uint4 &params [[buffer(0)]], uint2 p [[thread_position_in_grid]],
                           uint2 local [[thread_position_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],
                           uint2 groupSize [[threads_per_threadgroup]]) {
    threadgroup float3 tile[100];
    threadgroup float seams[96];
    if (params.x == 1) {
        dst.write(src.read(p), p);
        return;
    }
    bool full = params.y != 0;
    uint restore = params.z;
    bool fp16 = (params.w & 1u) != 0;
    bool deDither = (params.w & 2u) != 0;

    if (params.x == 0) {
        int2 limit = int2(int(src.get_width()) - 1, int(src.get_height()) - 1);
        int2 cLimit = int2(int(chroma.get_width()) - 1, int(chroma.get_height()) - 1);
        int2 ip = int2(p);
        float rawY = normYCode(src.read(p).r, full);
        float bayerDelta = deDither ? removeBayerDither(src, ip, limit + 1, 0, full, rawY) : 0;
        float y = rawY;
        float2 uv;
        if (restore == 0) {
            uv = normUVCode(chroma.read(p / 2).rg, full);
        } else if (restore == 1) {
            uv = jointBilateralChroma420(src, chroma, ip, limit, cLimit, full, y);
        } else {
            int2 origin = ip - int2(local);
            uint n = groupSize.x * groupSize.y;
            for (uint i = tid; i < 100u; i += n) {
                int2 cp = clamp(origin / 2 + int2(i % 10u, i / 10u) - 1, int2(0), cLimit);
                float guide = 0.5f * (readLuma420(src, cp*2, limit, full) +
                                      readLuma420(src, cp*2+1, limit, full));
                float2 sample = readChroma420(chroma, cp, cLimit, full);
                tile[i] = float3(guide, deblock420Chroma(chroma, cp, cLimit, full, sample));
            }
            for (uint i = tid; i < 96u; i += n) {
                bool vertical = i < 48u;
                int2 offset = int2(((i % 48u)/16u)*8u, i % 16u);
                int2 q = origin + (vertical ? offset : offset.yx);
                seams[i] = lumaSeam(src, q, vertical ? int2(1,0) : int2(0,1), limit, full);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float2 seam(seamCorrection(seams, local.x, local.y), seamCorrection(seams + 48, local.y, local.x));
            y += seam.x + seam.y;
            uv = guidedTileChroma(tile, local, y);
            float3 restored = deband420Fast(src, chroma, ip, limit, full, float3(y, uv), seam, bayerDelta != 0);
            y = restored.x;
            uv = restored.yz;
        }
        y += bayerDelta;
        float4 rgba(ycbcrToRGB709(y, uv), 1.0f);
        dst.write(fp16 ? float4(half4(rgba)) : rgba, p);
        return;
    }

    // 4:2:2 packed paths (yuvs)
    float3 codes = packedYCbCr(src, p, params.x);
    float y = normYCode(codes.x, full);
    float2 uv = normUVCode(codes.yz, full);
    if (restore >= 1 && (p.x & 1u) != 0 && p.x + 1u < dst.get_width()) {
        // Luma-guided horizontal 4:2:2 chroma blend on odd columns
        float3 left = packedYCbCr(src, uint2(p.x - 1u, p.y), params.x);
        float3 right = packedYCbCr(src, uint2(p.x + 1u, p.y), params.x);
        float yL = normYCode(left.x, full);
        float yR = normYCode(right.x, full);
        float wL = exp(-(y - yL) * (y - yL) * 138.8889f) + 1e-4f;
        float wR = exp(-(y - yR) * (y - yR) * 138.8889f) + 1e-4f;
        uv = (normUVCode(left.yz, full) * wL + normUVCode(right.yz, full) * wR) / (wL + wR);
    }
    if (deDither) y += removeBayerDither(src, int2(p), int2(dst.get_width(), dst.get_height()), params.x, full, y);
    float4 rgba(ycbcrToRGB709(y, uv), 1.0f);
    dst.write(fp16 ? float4(half4(rgba)) : rgba, p);
}

float normalizedLuma(input_texture t, uint2 p, uint layout, bool full) {
    if (layout == 1) return saturate(dot(t.read(p).rgb, float3(0.2126f, 0.7152f, 0.0722f)));
    float y;
    if (layout == 3) {
        float4 pair = t.read(uint2(p.x / 2, p.y));
        y = (p.x & 1) ? pair.b : pair.r;
    } else {
        float4 value = t.read(p);
        y = layout == 4 ? value.g : value.r;
    }
    return full ? y : saturate((y * 255.0f - 16.0f) / 219.0f);
}

kernel void captureDifference(input_texture a [[texture(0)]], input_texture b [[texture(1)]],
                              constant uint4 &params [[buffer(0)]], device atomic_float *mean [[buffer(1)]],
                              uint id [[thread_position_in_grid]], uint stride [[threads_per_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    // One stable, staggered sample per block at high resolution; compare the
    // same coordinates in both frames. Small test/capture formats remain dense.
    uint step = max(1u, max(params.z, params.w) / 480u);
    uint columns = (params.z + step - 1) / step;
    uint count = columns * ((params.w + step - 1) / step);
    float4 sum = 0;
    for (uint i = id; i < count; i += stride) {
        uint2 cell(i % columns, i / columns);
        // Walk the flattened offset tile, not two correlated residues. Both
        // strides permute every offset for steps 2, 4, 5, 6, 8 and 10.
        uint idx = (cell.x * 13u + cell.y * 43u) % (step * step);
        uint2 offset(idx % step, idx / step);
        uint2 p = min(cell * step + offset, params.zw - 1u);
        float delta = normalizedLuma(a, p, params.x, params.y) - normalizedLuma(b, p, params.x, params.y);
        float magnitude = abs(delta);
        sum += float4(magnitude, delta, max(0.0f, magnitude - 2.0f / 219.0f), magnitude >= 0.20f ? 1 : 0);
    }
    float4 subtotal = abs(simd_sum(sum)) / float(count);
    if (lane == 0) {
        atomic_fetch_add_explicit(mean, subtotal.x, memory_order_relaxed);
        atomic_fetch_add_explicit(mean+1, subtotal.y, memory_order_relaxed);
        atomic_fetch_add_explicit(mean+2, subtotal.z, memory_order_relaxed);
        atomic_fetch_add_explicit(mean+3, subtotal.w, memory_order_relaxed);
    }
}

kernel void capturePattern(texture2d<float, access::write> dst [[texture(0)]], constant uint &phase [[buffer(0)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint2 size(dst.get_width(), dst.get_height());
    uint x = p.x, y = p.y;
    uint shift = phase * 3u;
    bool fine = ((x + y + shift) % 13u < 2u);
    bool coarse = ((x + size.y - y + shift) % 61u < 3u);
    float3 color = fine ? float3(0.66, 0.79, 0.92) : float3(0.06, 0.09, 0.14);
    if (coarse) color = float3(0.3, 0.54, 0.73);
    uint box = (x + shift) % max(8u, size.x / 3);
    if (box < size.x / 12 && y > size.y / 3 && y < size.y * 2 / 3)
        color = float3(0.91, 0.36, 0.07);
    // Static HUD islands have a fully opaque backing, including their edges.
    int2 d = int2(p) - int2(size / 2);
    if ((abs(d.x) < 10 && abs(d.y) < 2) || (abs(d.y) < 10 && abs(d.x) < 2)) color = float3(1);
    if (x < size.x / 9 && y < size.y / 8) {
        bool road = (x + 2u*y) % 29u < 2u || (x + y) % 37u < 2u;
        color = road ? float3(0.75, 0.92, 0.80) : float3(0.10, 0.25, 0.17);
    }
    if (x > size.x * 4 / 5 && y < size.y / 12)
        color = y % 9u < 2u && x % 17u < 13u ? float3(0.97) : float3(0.055);
    dst.write(float4(color, 1.0f), p);
}
"""
